#!/usr/bin/env python3
"""Field-by-field diff of two binary PINOCCHIO merger-history files.

validate_run.py --level exact compares histories by SHA256, so a single
differing byte reports the whole file as DIFF without saying what changed.
This tool answers the follow-up question: WHICH field of WHICH branches
differs, and are those branches physically meaningful?

That question matters because one field of the record is written from
uninitialised memory.  histories_data.mam ("mass of the main halo it merges
with, at merger") is assigned only inside merge_groups() (build_groups.c),
and groups[] is carved out of the fragmentation arena without being zeroed.
A halo that never merges therefore carries whatever the arena happened to
hold at that address, and write_histories() dumps it verbatim.  Those bytes
are deterministic for a given binary but carry no physics, so two builds that
agree on every halo can still disagree on the file hash.

The file is a sequence of Fortran-style records (4-byte length marker,
payload, identical closing marker), so it can be walked without knowing the
tree structure in advance.  Records whose payload is a multiple of the record
size are branch blocks; the rest are the header.

Usage:
    python3 diff_histories.py REF.histories.out CAND.histories.out [-v]

Exit status:
    0  files agree, or they differ ONLY in mam on never-merged branches
       (i.e. only in the uninitialised field: no physical difference)
    1  a physically meaningful field differs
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

# mam is only ever assigned when the halo merges; on every other branch it is
# uninitialised arena memory.  A branch that never merged has mw == -1.
UNINITIALISED_WHEN_NOT_MERGED = "mam"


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
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    verbose = "-v" in sys.argv[1:]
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
    mam_not_merged = 0
    examples = []
    for i, (a, b) in enumerate(zip(ref, cand)):
        diff = [f for f in FIELDS if a[f] != b[f]]
        if not diff:
            continue
        for f in diff:
            per_field[f] += 1
        if diff == [UNINITIALISED_WHEN_NOT_MERGED] and a["mw"] == -1 and b["mw"] == -1:
            mam_not_merged += 1
        elif len(examples) < 10:
            examples.append((i, diff, a, b))

    total_diff = sum(1 for a, b in zip(ref, cand) if a != b)
    print(f"\nbranches differing : {total_diff} / {len(ref)}")
    if not total_diff:
        print("\nVERDICT: files agree field by field.")
        return 0

    print("\nper-field breakdown:")
    for f in FIELDS:
        if per_field[f]:
            tag = "  <-- uninitialised unless the halo merged" if f == "mam" else ""
            print(f"  {f:6s} {per_field[f]:8d}{tag}")

    print(
        f"\nof which: {mam_not_merged} differ ONLY in mam on never-merged "
        f"branches (mw == -1)"
    )

    physical = total_diff - mam_not_merged
    if examples:
        print("\nfirst physically meaningful differences:")
        for i, diff, a, b in examples:
            print(f"  branch {i}: fields {diff}")
            for f in diff:
                print(f"      {f:6s} ref={a[f]!r:>16}  cand={b[f]!r:>16}")
            if verbose:
                print(f"      ref  = {a}")
                print(f"      cand = {b}")

    if physical == 0:
        print(
            "\nVERDICT: the ONLY difference is mam on branches that never merged.\n"
            "That field is uninitialised arena memory, not physics: the two runs\n"
            "describe identical merger trees.  A byte-exact comparison of\n"
            "histories cannot distinguish this case; use --level physical."
        )
        return 0

    print(f"\nVERDICT: {physical} branches differ in a meaningful field. Investigate.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
