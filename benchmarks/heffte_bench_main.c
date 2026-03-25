/*
 * heffte_bench_main.c - Main driver for HeFFTe r2c/c2r benchmark
 *
 * Pure C code.  Tests a 512^3 grid with different HeFFTe order/r2c_direction
 * combinations to measure performance impact.
 *
 * Usage:  mpirun -np N ./heffte_bench [grid_size]
 *         grid_size defaults to 512
 *
 * Each configuration does:
 *   1. r2c forward transform
 *   2. c2r backward transform
 *   3. check round-trip error (should be ~1e-12 after normalization)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#include "heffte_bench.h"


/* --------------------------------------------------------
   compute_decomposition: divide N points among P ranks
   Simple block distribution (same as PFFT default)
   -------------------------------------------------------- */

void compute_decomposition(int nglobal, int nprocs, int rank,
                           int *local_size, int *local_start)
{
    int base  = nglobal / nprocs;
    int extra = nglobal % nprocs;

    *local_size  = base + (rank < extra ? 1 : 0);
    *local_start = rank * base + (rank < extra ? rank : extra);
}


/* --------------------------------------------------------
   fill_random: fill array with deterministic pseudo-random
   values in [-1, 1] using simple LCG
   -------------------------------------------------------- */

void fill_random(double *data, size_t n, unsigned int seed)
{
    /* Simple LCG - same sequence regardless of MPI decomposition */
    unsigned long long state = (unsigned long long)seed;
    size_t i;
    for (i = 0; i < n; i++) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        data[i] = 2.0 * ((double)(state >> 33) / (double)(1ULL << 31)) - 1.0;
    }
}


/* --------------------------------------------------------
   check_roundtrip: compute max |original - result/norm|
   -------------------------------------------------------- */

double check_roundtrip(const double *original, const double *result,
                       size_t n, double norm)
{
    double max_err = 0.0;
    size_t i;
    for (i = 0; i < n; i++) {
        double err = fabs(original[i] - result[i] * norm);
        if (err > max_err)
            max_err = err;
    }
    return max_err;
}


/* --------------------------------------------------------
   setup_grid: compute decomposition for a given configuration
   -------------------------------------------------------- */

static void setup_grid(grid_info_t *grid, int N, int r2c_dir,
                       int px, int py, int rx, int ry)
{
    int i;

    grid->Nglobal[0] = N;
    grid->Nglobal[1] = N;
    grid->Nglobal[2] = N;

    /* Real-space: distribute x among px, y among py, z is local */
    compute_decomposition(N, px, rx, &grid->local[0], &grid->start[0]);
    compute_decomposition(N, py, ry, &grid->local[1], &grid->start[1]);
    grid->local[2] = N;
    grid->start[2] = 0;

    /* K-space: same x,y distribution, halved dimension depends on r2c_dir */
    for (i = 0; i < 3; i++) {
        grid->local_k[i] = grid->local[i];
        grid->start_k[i] = grid->start[i];
    }
    grid->local_k[r2c_dir] = N / 2 + 1;
    grid->start_k[r2c_dir] = 0;

    grid->real_size = (size_t)grid->local[0] * grid->local[1] * grid->local[2];
    grid->complex_size = 2 * (size_t)grid->local_k[0] * grid->local_k[1] * grid->local_k[2];
}


/* --------------------------------------------------------
   find_2d_decomposition: find px * py = nprocs, px <= py
   -------------------------------------------------------- */

static void find_2d_decomposition(int nprocs, int *px, int *py)
{
    int p;
    *px = 1;
    *py = nprocs;
    for (p = (int)sqrt((double)nprocs); p >= 1; p--) {
        if (nprocs % p == 0) {
            *px = p;
            *py = nprocs / p;
            break;
        }
    }
}


/* --------------------------------------------------------
   run_one_bench: run a single configuration
   -------------------------------------------------------- */

static bench_result_t run_one_bench(int N, const int order[3],
                                    int r2c_dir, int rank, int nprocs,
                                    MPI_Comm comm)
{
    bench_result_t res;
    int px, py, rx, ry;
    grid_info_t grid;
    double *real_in, *real_out, *complex_buf;
    double norm;
    double local_err, global_err;
    int i;

    for (i = 0; i < 3; i++)
        res.order[i] = order[i];
    res.r2c_direction = r2c_dir;

    find_2d_decomposition(nprocs, &px, &py);
    rx = rank % px;
    ry = rank / px;

    setup_grid(&grid, N, r2c_dir, px, py, rx, ry);

    /* Allocate buffers dynamically */
    real_in     = (double *)calloc(grid.real_size,    sizeof(double));
    real_out    = (double *)calloc(grid.real_size,    sizeof(double));
    complex_buf = (double *)calloc(grid.complex_size, sizeof(double));

    if (!real_in || !real_out || !complex_buf) {
        fprintf(stderr, "Rank %d: allocation failed (real=%zu, complex=%zu)\n",
                rank, grid.real_size, grid.complex_size);
        MPI_Abort(comm, 1);
    }

    /* Fill with deterministic random data based on global position */
    fill_random(real_in, grid.real_size,
                42 + (unsigned int)grid.start[0] * 1000000
                   + (unsigned int)grid.start[1] * 1000);

    /* Run r2c -> c2r roundtrip */
    heffte_roundtrip(order, r2c_dir, &grid,
                     real_in, real_out, complex_buf,
                     comm, &res.time_forward, &res.time_backward);

    /* Check roundtrip accuracy */
    norm = 1.0 / ((double)N * N * N);
    local_err = check_roundtrip(real_in, real_out, grid.real_size, norm);

    MPI_Reduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    res.max_error = global_err;

    /* Reduce timings: take max across ranks */
    MPI_Reduce(rank == 0 ? MPI_IN_PLACE : &res.time_forward,
               &res.time_forward, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(rank == 0 ? MPI_IN_PLACE : &res.time_backward,
               &res.time_backward, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    free(real_in);
    free(real_out);
    free(complex_buf);

    return res;
}


/* --------------------------------------------------------
   main
   -------------------------------------------------------- */

int main(int argc, char **argv)
{
    int rank, nprocs, N, nreps, rep;
    int px, py;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    N = 512;
    if (argc > 1)
        N = atoi(argv[1]);

    nreps = 3;
    if (argc > 2)
        nreps = atoi(argv[2]);

    find_2d_decomposition(nprocs, &px, &py);

    if (rank == 0) {
        printf("==============================================\n");
        printf("  HeFFTe r2c/c2r benchmark\n");
        printf("  Grid:  %d x %d x %d\n", N, N, N);
        printf("  Procs: %d  (decomp: %d x %d)\n", nprocs, px, py);
        printf("  Reps:  %d\n", nreps);
        printf("==============================================\n\n");
    }

    /* Configurations to test */
    struct {
        int order[3];
        int r2c_dir;
        const char *label;
    } configs[] = {
        /* Row-major (PFFT-like): z fastest, halve z */
        {{2, 1, 0}, 2, "row-major order={2,1,0} r2c_dir=2 (PFFT-like)"},

        /* Column-major (HeFFTe default): x fastest, halve x */
        {{0, 1, 2}, 0, "col-major order={0,1,2} r2c_dir=0 (HeFFTe default)"},

        /* Column-major default, but halve z */
        {{0, 1, 2}, 2, "col-major order={0,1,2} r2c_dir=2 (mixed)"},

        /* Row-major, but halve x */
        {{2, 1, 0}, 0, "row-major order={2,1,0} r2c_dir=0 (mixed)"},
    };
    int nconfigs = sizeof(configs) / sizeof(configs[0]);

    int c;
    for (c = 0; c < nconfigs; c++) {

        if (rank == 0)
            printf("--- Config: %s ---\n", configs[c].label);

        double best_fwd = 1e30, best_bwd = 1e30;
        double last_err = 0.0;

        for (rep = 0; rep < nreps; rep++) {
            bench_result_t res = run_one_bench(N, configs[c].order,
                                               configs[c].r2c_dir,
                                               rank, nprocs, MPI_COMM_WORLD);
            if (rank == 0) {
                printf("  rep %d: fwd=%.4f s  bwd=%.4f s  err=%.2e\n",
                       rep, res.time_forward, res.time_backward, res.max_error);

                if (res.time_forward  < best_fwd) best_fwd = res.time_forward;
                if (res.time_backward < best_bwd) best_bwd = res.time_backward;
                last_err = res.max_error;
            }
        }

        if (rank == 0) {
            printf("  BEST:  fwd=%.4f s  bwd=%.4f s  roundtrip_err=%.2e\n\n",
                   best_fwd, best_bwd, last_err);
        }
    }

    if (rank == 0)
        printf("Done.\n");

    MPI_Finalize();
    return 0;
}
