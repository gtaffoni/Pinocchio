/*
 * heffte_bench_fft.cpp - HeFFTe FFT wrapper (C++ only for HeFFTe API)
 *
 * All HeFFTe-specific code is isolated here.
 * Exposes a single extern "C" function: heffte_roundtrip()
 */

#include <heffte.h>
#include <complex>
#include <cstring>

extern "C" {
#include "heffte_bench.h"
}


extern "C"
int heffte_roundtrip(const int order[3], int r2c_direction,
                     const grid_info_t *grid,
                     const double *real_in, double *real_out,
                     double *complex_buf,
                     MPI_Comm comm,
                     double *t_fwd, double *t_bwd)
{
    std::array<int,3> ord = {order[0], order[1], order[2]};

    /* Real-space box for this rank */
    heffte::box3d<> inbox(
        {grid->start[0], grid->start[1], grid->start[2]},
        {grid->start[0] + grid->local[0] - 1,
         grid->start[1] + grid->local[1] - 1,
         grid->start[2] + grid->local[2] - 1},
        ord);

    /* K-space box for this rank */
    heffte::box3d<> outbox(
        {grid->start_k[0], grid->start_k[1], grid->start_k[2]},
        {grid->start_k[0] + grid->local_k[0] - 1,
         grid->start_k[1] + grid->local_k[1] - 1,
         grid->start_k[2] + grid->local_k[2] - 1},
        ord);

    /* Create plan */
    heffte::fft3d_r2c<heffte::backend::fftw> fft(inbox, outbox, r2c_direction, comm);

    /* Copy input to output buffer (forward will read from real_out) */
    std::memcpy(real_out, real_in, grid->real_size * sizeof(double));

    auto *cbuf = reinterpret_cast<std::complex<double>*>(complex_buf);

    MPI_Barrier(comm);

    /* Forward: r2c */
    double t0 = MPI_Wtime();
    fft.forward(real_out, cbuf);
    double t1 = MPI_Wtime();
    *t_fwd = t1 - t0;

    /* Backward: c2r */
    double t2 = MPI_Wtime();
    fft.backward(cbuf, real_out);
    double t3 = MPI_Wtime();
    *t_bwd = t3 - t2;

    return 0;
}
