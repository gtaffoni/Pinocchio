/*
 * heffte_bench.h - Common header for the HeFFTe r2c benchmark
 *
 * Pure C header: declares all data and functions.
 * The HeFFTe C++ calls are isolated in heffte_bench_fft.cpp.
 */

#ifndef HEFFTE_BENCH_H
#define HEFFTE_BENCH_H

#include <mpi.h>
#include <stddef.h>

/* Grid configuration */
typedef struct {
  int    Nglobal[3];        /* global grid dimensions */
  int    local[3];          /* local real-space dimensions */
  int    start[3];          /* local real-space start indices */
  int    local_k[3];        /* local k-space dimensions */
  int    start_k[3];        /* local k-space start indices */
  size_t real_size;         /* total local real elements */
  size_t complex_size;      /* total local complex doubles (2*ncomplex) */
} grid_info_t;

/* Benchmark results for one configuration */
typedef struct {
  int    order[3];          /* HeFFTe box order */
  int    r2c_direction;     /* which dim is halved */
  double time_forward;      /* r2c time (seconds) */
  double time_backward;     /* c2r time (seconds) */
  double max_error;         /* max |original - reconstructed| */
} bench_result_t;

/* --- Functions implemented in C (heffte_bench_main.c) --- */

void compute_decomposition(int nglobal, int nprocs, int rank,
                           int *local_size, int *local_start);

void fill_random(double *data, size_t n, unsigned int seed);

double check_roundtrip(const double *original, const double *result,
                       size_t n, double norm);

/* --- Functions implemented in C++ (heffte_bench_fft.cpp) --- */

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Run a forward r2c + backward c2r round-trip.
 *
 * order[3]:      HeFFTe box3d order, e.g. {2,1,0} for row-major
 * r2c_direction: which dimension to halve (0, 1, or 2)
 * grid:          grid decomposition info (already computed)
 * real_in:       input real data  (grid->real_size doubles)
 * real_out:      output buffer    (grid->real_size doubles, overwritten)
 * complex_buf:   scratch complex  (grid->complex_size doubles)
 * comm:          MPI communicator
 * t_fwd, t_bwd:  output: forward/backward wall times
 */
int heffte_roundtrip(const int order[3], int r2c_direction,
                     const grid_info_t *grid,
                     const double *real_in, double *real_out,
                     double *complex_buf,
                     MPI_Comm comm,
                     double *t_fwd, double *t_bwd);

#ifdef __cplusplus
}
#endif

#endif /* HEFFTE_BENCH_H */
