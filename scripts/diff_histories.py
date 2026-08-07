#!/usr/bin/env python3
"""Field-by-field diff of two binary PINOCCHIO merger-history files.

validate_run.py --level exact compares histories by SHA256, so a single
differing byte reports the whole file as DIFF without saying what changed.
This tool answers the follow-up question: WHICH field of WHICH branches
differs, and are those branches physically meaningful?

That question matters because two of the fields behind the record are written
from uninitialised memory.  group_data.mass_at_merger and .merged_with are
assigned only inside merge_groups() (build_groups.c), and groups[] is carved
out of the fragmentation arena without being zeroed, so a halo that never
merges carries whatever the arena happened to hold at those addresses.

The two are not equally serious.  mam ("mass of the main halo it merges with,
at merger") is meaningless for a halo that never merged and nothing else
reads it, so it only costs byte-exact reproducibility -- which is why this
tool treats a mam-only difference on a never-merged branch as an artefact.
merged_with drives the mw field, i.e. the merger-tree structure, and a stale
value above FILAMENT would index groups[] arbitrarily; a difference there is
NOT an artefact and is reported as structural.  Both are deterministic for a
given binary but carry no guarantee across builds, so two runs that agree on
every halo can still disagree on the file hash.

The file is a sequence of Fortran-style records (4-byte length marker,
payload, identical closing marker), so it can be walked without knowing the
tree structure in advance.  Records whose payload is a multiple of the record
size are branch blocks; the rest are the header.

The other trap is the opposite one: the three redshift fields are PRODFLOAT,
single precision in a default build, and they inherit the floating-point noise
of whatever computed the collapse times. A GPU build, another compiler or a
different MPI decomposition can move the last bit without changing any
physics, so these are compared by ULP distance rather than for equality.
Note that the file stores z = t - 1, so a single last-bit wobble on the stored
collapse time shows up as two ULPs on z; the count reported here is taken on
t = z + 1, which is the quantity the code actually computed.

Usage:
    python3 diff_histories.py REF.histories.out CAND.histories.out [-v] [--ulp N]

    --ulp N   tolerance on the redshift fields, in ULPs of the stored collapse
              time (default 4). Structural fields are always compared exactly.

Exit status:
    0  no structural difference: the files agree, or differ only in the
       uninitialised mam field and/or in the last bits of the redshifts
    1  an identity, tree-structure or mass field differs, or a redshift
       differs by more than the tolerance
    2  the files could not be parsed or have different record counts
"""

import struct
import sys

# histories_data: unsigned long long name; int nick, ll, mw, mass, mam;
# PRODFLOAT zme, zpe, zap.  With PRODFLOAT=float the struct is 40 bytes with
# no padding (8 + 5*4 + 3*4, alignment 8).  Under DOUBLE_PRECISION_PRODUCTS
# it is 56 bytes and DOES carry 4 padding bytes after mam -- also
# uninitialised, and also invisible to this unpacking.
LAYOUTS = {
    40: ("<Q5i3f", "float"),
    56: ("<Q5i4x3d", "double"),
}

FIELDS = ("name", "nick", "ll", "mw", "mass", "mam", "zme", "zpe", "zap")

# Integer fields carry identity, tree structure and particle counts: any
# difference in them is a real difference between the two runs.
INT_FIELDS = ("name", "nick", "ll", "mw", "mass", "mam")

# The three redshifts are PRODFLOAT, i.e. single precision in a default build.
# They are derived from collapse times, so they inherit the floating-point
# noise of whatever produced them: a GPU build, another compiler, or a
# different MPI decomposition can move the last bit or two without any
# physical difference. Comparing them for equality is therefore too strict --
# they are compared by ULP distance instead.
FLOAT_FIELDS = ("zme", "zpe", "zap")
DEFAULT_ULP = 4

# mam is only ever assigned when the halo merges; on every other branch it is
# uninitialised arena memory.  A branch that never merged has mw == -1.
UNINITIALISED_WHEN_NOT_MERGED = "mam"


def ulp_distance(a, b):
    """Distance in single-precision ULPs between two floats.

    The file stores z = FTOZ(t) = t - 1 (write_halos.c), so the quantity the
    code actually computed is z + 1. Subtracting 1 from a value in [1,2) is
    exact, so adding it back recovers the stored collapse time bit for bit,
    and the ULP count is reported on that -- otherwise a single last-bit
    wobble on t reads as 2 ULPs on z and looks twice as bad as it is.
    """

    def key(x):
        if x > 0.0:
            x += 1.0
        (i,) = struct.unpack("<i", struct.pack("<f", x))
        # map to a monotone ordering so the subtraction is meaningful across 0
        return i if i >= 0 else -(i & 0x7FFFFFFF) - 0x80000000

    return abs(key(a) - key(b))


def read_records(path):
    """Yield (payload_offset, payload) for each Fortran record in the file."""
    with open(path, "rb") as f:
        blob = f.read()
    pos, out = 0, []
    while pos + 4 <= len(blob):
        (n,) = struct.unpack_from("<i", blob, pos)
        if n < 0 or pos + 8 + n > len(blob):
            raise ValueError(f"{path}: bad record marker {n} at offset {pos}")
        (close,) = struct.unpack_from("<i", blob, pos + 4 + n)
        if close != n:
            raise ValueError(
                f"{path}: unmatched record markers {n} != {close} at offset {pos}"
            )
        out.append((pos + 4, blob[pos + 4 : pos + 4 + n]))
        pos += 8 + n
    return out


def branches(path):
    """Return the list of unpacked branch records, in file order."""
    recs = read_records(path)
    size = None
    for _, payload in recs:
        if len(payload) == 4:
            (cand,) = struct.unpack("<i", payload)
            if cand in LAYOUTS:
                size = cand
                break
    if size is None:
        raise ValueError(f"{path}: no record-size header found (not a histories file?)")

    fmt, prec = LAYOUTS[size]
    out = []
    for _, payload in recs:
        if payload and len(payload) % size == 0 and len(payload) != 4:
            for off in range(0, len(payload), size):
                out.append(dict(zip(FIELDS, struct.unpack_from(fmt, payload, off))))
    return out, prec


def main():
    argv = sys.argv[1:]
    verbose = "-v" in argv
    ulp_tol = DEFAULT_ULP
    if "--ulp" in argv:
        i = argv.index("--ulp")
        try:
            ulp_tol = int(argv[i + 1])
        except (IndexError, ValueError):
            print("ERROR: --ulp needs an integer argument")
            return 2
        del argv[i : i + 2]
    args = [a for a in argv if not a.startswith("-")]
    if len(args) != 2:
        print(__doc__)
        return 2

    try:
        ref, prec_r = branches(args[0])
        cand, prec_c = branches(args[1])
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2

    print(f"reference : {args[0]}  ({len(ref)} branches, PRODFLOAT={prec_r})")
    print(f"candidate : {args[1]}  ({len(cand)} branches, PRODFLOAT={prec_c})")

    if prec_r != prec_c:
        print("ERROR: the two files were written with different PRODFLOAT precision")
        return 2
    if len(ref) != len(cand):
        print(f"ERROR: different branch counts ({len(ref)} vs {len(cand)})")
        return 2

    per_field = {f: 0 for f in FIELDS}
    max_ulp = {f: 0 for f in FLOAT_FIELDS}
    n_mam_artefact = 0   # mam only, on a branch that never merged
    n_fp_noise = 0       # float fields only, all within tolerance
    structural = []      # branches with a difference that is neither of those

    for i, (a, b) in enumerate(zip(ref, cand)):
        diff = [f for f in FIELDS if a[f] != b[f]]
        if not diff:
            continue
        for f in diff:
            per_field[f] += 1

        ints = [f for f in diff if f in INT_FIELDS]
        floats = [f for f in diff if f in FLOAT_FIELDS]
        for f in floats:
            max_ulp[f] = max(max_ulp[f], ulp_distance(a[f], b[f]))

        is_mam_artefact = ints == ["mam"] and a["mw"] == -1 and b["mw"] == -1
        if is_mam_artefact:
            n_mam_artefact += 1
            ints = []
        beyond = [f for f in floats if ulp_distance(a[f], b[f]) > ulp_tol]

        if not ints and not beyond:
            if floats:
                n_fp_noise += 1
            continue
        structural.append((i, ints, beyond, a, b))

    total_diff = n_mam_artefact + n_fp_noise + len(structural)
    print(f"\nbranches differing : {total_diff} / {len(ref)}")
    if not total_diff:
        print("\nVERDICT: files agree field by field.")
        return 0

    print("\nper-field breakdown:")
    for f in FIELDS:
        if not per_field[f]:
            continue
        if f == "mam":
            tag = "  <-- uninitialised unless the halo merged"
        elif f in FLOAT_FIELDS:
            tag = f"  <-- single precision, max {max_ulp[f]} ULP"
        else:
            tag = ""
        print(f"  {f:6s} {per_field[f]:8d}{tag}")

    print("\nclassification:")
    print(f"  {n_mam_artefact:8d}  only mam, on never-merged branches (uninitialised)")
    print(f"  {n_fp_noise:8d}  only redshifts, within {ulp_tol} ULP (FP noise)")
    print(f"  {len(structural):8d}  structural or beyond tolerance")

    if structural:
        print("\nfirst genuinely differing branches:")
        for i, ints, beyond, a, b in structural[:10]:
            print(f"  branch {i}: {ints + beyond}")
            for f in ints + beyond:
                extra = ""
                if f in FLOAT_FIELDS:
                    extra = f"   ({ulp_distance(a[f], b[f])} ULP)"
                print(f"      {f:6s} ref={a[f]!r:>20}  cand={b[f]!r:>20}{extra}")
            if verbose:
                print(f"      ref  = {a}")
                print(f"      cand = {b}")
        print(
            f"\nVERDICT: {len(structural)} branches differ in a way that is not "
            f"explained\nby the uninitialised mam field or by last-bit float "
            f"noise. Investigate."
        )
        return 1

    print(
        "\nVERDICT: no structural difference. The two runs describe identical\n"
        "merger trees; what differs is uninitialised memory and/or the last\n"
        "bits of single-precision redshifts. A byte-exact comparison of\n"
        "histories cannot see this distinction; use --level physical."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
