/*****************************************************************
 *                        PINOCCHIO  V5.1                        *
 *  (PINpointing Orbit-Crossing Collapsed HIerarchical Objects)  *
 *****************************************************************

 HeFFTe backend for distributed 3D FFTs.
 This file replaces fmax-pfft.c when compiled with -DUSE_HEFFTE.

 Key design decisions:
 - order={2,1,0} (row-major, z fastest) to match PFFT memory layout
 - r2c_direction=2 (halve z dimension) to match PFFT convention
 - HeFFTe plan objects stored as static pointers (not exposed to C header)
 - All exported functions use extern "C" linkage

 Copyright (C) 2025
*/

#include <heffte.h>
#include <complex>
#include <memory>
#include <algorithm>

extern "C" {
#include "pinocchio.h"
}

/* max number of grids (matches Ngrids usage in pinocchio) */
#define MAX_GRIDS 4
#define GRID MyGrids[ThisGrid]

/* --------------------------------------------------------
   Static storage for HeFFTe plan objects
   These are C++ objects, never exposed to the C interface
   -------------------------------------------------------- */

static heffte::fft3d_r2c<heffte::backend::fftw> *heffte_plans[MAX_GRIDS] = {nullptr};


/* --------------------------------------------------------
   Forward declarations of internal helpers
   -------------------------------------------------------- */

static void compute_local_decomposition(int nx, int ny, int nz,
					int px, int py,
					int rank_x, int rank_y,
					int *x_start, int *x_local,
					int *y_start, int *y_local);

double greens_function(double *, double, int, int);


/* --------------------------------------------------------
   set_one_grid: compute local grid sizes and k-space extents
   Replicates PFFT's pfft_local_size_dft_r2c_3d behavior
   -------------------------------------------------------- */

extern "C"
int set_one_grid(int ThisGrid)
{
  GRID.norm = 1.0 / (double)GRID.Ntotal;
  GRID.CellSize = (double)GRID.BoxSize / GRID.GSglobal[_x_];

  int nx = (int)GRID.GSglobal[_x_];
  int ny = (int)GRID.GSglobal[_y_];
  int nz = (int)GRID.GSglobal[_z_];

  /* Get rank coordinates in the Cartesian communicator */
  int px = internal.tasks_subdivision_3D[0];
  int py = (internal.tasks_subdivision_dim >= 2) ? internal.tasks_subdivision_3D[1] : 1;

  int cart_rank;
  MPI_Comm_rank(FFT_Comm, &cart_rank);

  int coords[3] = {0, 0, 0};
  MPI_Cart_coords(FFT_Comm, cart_rank, internal.tasks_subdivision_dim, coords);
  int rx = coords[0];
  int ry = (internal.tasks_subdivision_dim >= 2) ? coords[1] : 0;

  /* Compute local extents for real space */
  int x_start_local, x_local, y_start_local, y_local;
  compute_local_decomposition(nx, ny, nz, px, py, rx, ry,
			      &x_start_local, &x_local,
			      &y_start_local, &y_local);

  GRID.GSlocal[_x_] = x_local;
  GRID.GSlocal[_y_] = y_local;
  GRID.GSlocal[_z_] = nz;
  GRID.GSstart[_x_] = x_start_local;
  GRID.GSstart[_y_] = y_start_local;
  GRID.GSstart[_z_] = 0;

  /* K-space: same x,y distribution, z halved to nz/2+1 */
  GRID.GSlocal_k[_x_] = x_local;
  GRID.GSlocal_k[_y_] = y_local;
  GRID.GSlocal_k[_z_] = nz / 2 + 1;
  GRID.GSstart_k[_x_] = x_start_local;
  GRID.GSstart_k[_y_] = y_start_local;
  GRID.GSstart_k[_z_] = 0;

  ptrdiff_t alloc_local = (ptrdiff_t)x_local * y_local * (nz / 2 + 1);
  GRID.total_local_size_fft = (unsigned int)(2 * alloc_local);
  GRID.total_local_size = (unsigned int)((ptrdiff_t)x_local * y_local * nz);

  MyGrids[0].off = 0;

  dprintf(VDBG, ThisTask, "[set grid %02d] task %d %ld "
	  "i: %ld %ld %ld - i start: %ld %ld %ld - "
	  "o: %ld %ld %ld - o start: %ld %ld %ld\n",
	  ThisGrid, ThisTask, (long)alloc_local,
	  GRID.GSlocal[_x_], GRID.GSlocal[_y_], GRID.GSlocal[_z_],
	  GRID.GSstart[_x_], GRID.GSstart[_y_], GRID.GSstart[_z_],
	  GRID.GSlocal_k[_x_], GRID.GSlocal_k[_y_], GRID.GSlocal_k[_z_],
	  GRID.GSstart_k[_x_], GRID.GSstart_k[_y_], GRID.GSstart_k[_z_]);

  return 0;
}


/* --------------------------------------------------------
   compute_local_decomposition: divide grid among px*py ranks
   Same block-cyclic distribution as PFFT
   -------------------------------------------------------- */

static void compute_local_decomposition(int nx, int ny, int nz,
					int px, int py,
					int rank_x, int rank_y,
					int *x_start, int *x_local,
					int *y_start, int *y_local)
{
  (void)nz; /* unused here */

  /* X dimension: divide nx among px ranks */
  int x_per_rank = nx / px;
  int x_remainder = nx % px;
  *x_local = x_per_rank + (rank_x < x_remainder ? 1 : 0);
  *x_start = rank_x * x_per_rank + std::min(rank_x, x_remainder);

  /* Y dimension: divide ny among py ranks */
  int y_per_rank = ny / py;
  int y_remainder = ny % py;
  *y_local = y_per_rank + (rank_y < y_remainder ? 1 : 0);
  *y_start = rank_y * y_per_rank + std::min(rank_y, y_remainder);
}


/* --------------------------------------------------------
   compute_fft_plans: create HeFFTe r2c plan objects
   -------------------------------------------------------- */

extern "C"
int compute_fft_plans()
{
  dprintf(VMSG, 0, "[%s] Computing fft plans (HeFFTe)\n", fdate());

  for (int ThisGrid = 0; ThisGrid < Ngrids; ThisGrid++)
    {
      /* Real-space box for this rank, with order={2,1,0} (row-major, z fastest) */
      heffte::box3d<> inbox(
	{(int)GRID.GSstart[_x_], (int)GRID.GSstart[_y_], (int)GRID.GSstart[_z_]},
	{(int)(GRID.GSstart[_x_] + GRID.GSlocal[_x_] - 1),
	 (int)(GRID.GSstart[_y_] + GRID.GSlocal[_y_] - 1),
	 (int)(GRID.GSstart[_z_] + GRID.GSlocal[_z_] - 1)},
	{2, 1, 0});

      /* K-space box: z halved to [0, Nz/2] */
      heffte::box3d<> outbox(
	{(int)GRID.GSstart_k[_x_], (int)GRID.GSstart_k[_y_], (int)GRID.GSstart_k[_z_]},
	{(int)(GRID.GSstart_k[_x_] + GRID.GSlocal_k[_x_] - 1),
	 (int)(GRID.GSstart_k[_y_] + GRID.GSlocal_k[_y_] - 1),
	 (int)(GRID.GSstart_k[_z_] + GRID.GSlocal_k[_z_] - 1)},
	{2, 1, 0});

      /* r2c_direction = 2: halve dimension 2 (z), matching PFFT convention */
      try {
	heffte_plans[ThisGrid] = new heffte::fft3d_r2c<heffte::backend::fftw>(
	    inbox, outbox, 2, FFT_Comm);
      } catch (const std::exception &e) {
	fprintf(stderr, "HeFFTe plan creation failed for grid %d: %s\n", ThisGrid, e.what());
	return 1;
      }
    }

  dprintf(VMSG, 0, "[%s] fft plans done (HeFFTe)\n", fdate());
  return 0;
}


/* --------------------------------------------------------
   forward_transform: r2c FFT
   -------------------------------------------------------- */

extern "C"
double forward_transform(int ThisGrid)
{
  double time = MPI_Wtime();

  heffte_plans[ThisGrid]->forward(
      rvector_fft[ThisGrid],
      reinterpret_cast<std::complex<double>*>(cvector_fft[ThisGrid]));

  return MPI_Wtime() - time;
}


/* --------------------------------------------------------
   reverse_transform: c2r FFT + normalization
   -------------------------------------------------------- */

extern "C"
double reverse_transform(int ThisGrid)
{
  double time = MPI_Wtime();

  heffte_plans[ThisGrid]->backward(
      reinterpret_cast<std::complex<double>*>(cvector_fft[ThisGrid]),
      rvector_fft[ThisGrid]);

  /* Normalization: HeFFTe does NOT normalize by default, same as PFFT */
  for (unsigned int i = 0; i < GRID.total_local_size_fft; i++)
    rvector_fft[ThisGrid][i] *= GRID.norm;

  return MPI_Wtime() - time;
}


/* --------------------------------------------------------
   finalize_fft: cleanup
   -------------------------------------------------------- */

extern "C"
int finalize_fft()
{
#ifndef RECOMPUTE_DISPLACEMENTS
  for (int i = 0; i < Ngrids; i++)
    {
      delete heffte_plans[i];
      heffte_plans[i] = nullptr;
    }

  MPI_Comm_free(&FFT_Comm);
#endif

  return 0;
}


/* --------------------------------------------------------
   compute_derivative: k-space operations + c2r
   Identical logic to fmax-pfft.c (non-transposed case)
   -------------------------------------------------------- */

extern "C"
int compute_derivative(int ThisGrid, int first_derivative, int second_derivative)
{
  int    swap, local[3], start[3], C[3], N[3], Nhalf[3];
  double knorm[3];

  /* Non-transposed order: x, y, z (user never uses transposed) */
  if(!params.use_transposed_fft)
    for(int i = 0; i < 3; i++)
      C[i] = i;
  else
    {
      if(internal.tasks_subdivision_dim > 1)
	C[0] = _y_, C[1] = _z_, C[2] = _x_;
      else
	C[0] = _y_, C[1] = _x_, C[2] = _z_;
    }

  for(int i = 0; i < 3; i++)
    {
      N[i]     = (int)GRID.GSglobal[C[i]];
      Nhalf[i] = N[i] / 2;
      knorm[i] = 2.*PI / (double)GRID.GSglobal[C[i]];
      local[i] = (int)GRID.GSlocal_k[C[i]];
      start[i] = (int)GRID.GSstart_k[C[i]];
    }

  swap = ((first_derivative==0 && second_derivative > 0) ||
	  (first_derivative > 0 && second_derivative==0));

  double growth_rate = 1.0;

  int idx;
  for (idx = 0; idx < local[_x_]; idx++)
    {
      int ii[3];

      ii[_x_] = idx + start[_x_];
      if (ii[_x_] > Nhalf[_x_])
	ii[_x_] -= N[_x_];

      double k_x  = knorm[_x_] * ii[_x_];
      double k2_0 = k_x * k_x;

      int idy;
      for (idy = 0; idy < local[_y_]; idy++)
	{
	  ii[_y_] = idy + start[_y_];
	  if (ii[_y_] > Nhalf[_y_])
	    ii[_y_] -= N[_y_];

	  double k_y  = knorm[_y_] * ii[_y_];
	  double k2_1 = k2_0 + k_y * k_y;

	  int idz;
	  for (idz = 0; idz < local[_z_]; idz++)
	    {
	      ii[_z_] = idz + start[_z_];
	      if (ii[_z_] > Nhalf[_z_])
		ii[_z_] -= N[_z_];

	      double k_z = knorm[_z_] * ii[_z_];
	      double k_squared = k2_1 + k_z * k_z;
	      double k_module = sqrt(k_squared);

	      switch (ScaleDep.order)
		{
		case 0:  growth_rate = 1.0; break;
		case 1:  growth_rate = GrowingMode(ScaleDep.redshift, k_module); break;
		case 2:  growth_rate = GrowingMode_2LPT(ScaleDep.redshift, k_module); break;
		case 3:  growth_rate = GrowingMode_3LPT_1(ScaleDep.redshift, k_module); break;
		case 4:  growth_rate = GrowingMode_3LPT_2(ScaleDep.redshift, k_module); break;
		default: growth_rate = 1.0; break;
		}

	      int index = 2 * ((idx * local[_y_] + idy) * local[_z_] + idz);

	      if (k_squared != 0.)
		{
		  double smoothing = exp(-0.5 * k_squared * Rsmooth * Rsmooth);

		  double diff_comp[4];
		  diff_comp[0] = 1.0;
		  diff_comp[1] = k_x;
		  diff_comp[2] = k_y;
		  diff_comp[3] = k_z;

		  double green = greens_function(diff_comp, k_squared, first_derivative, second_derivative);

		  (cvector_fft[ThisGrid][index/2])[0] *= green * smoothing * growth_rate;
		  (cvector_fft[ThisGrid][index/2])[1] *= green * smoothing * growth_rate;
		}

	      if (swap)
		{
		  double tmp                          = (cvector_fft[ThisGrid][index/2])[1];
		  (cvector_fft[ThisGrid][index/2])[1] = (cvector_fft[ThisGrid][index/2])[0];
		  (cvector_fft[ThisGrid][index/2])[0] = -tmp;
		}
	    }
	}
    }

  if (!ThisTask)
    dprintf(VMSG, 0, "[%s] compute_derivative: starting fft\n", fdate());

  {
    double time = reverse_transform(ThisGrid);

    if (!ThisTask)
      dprintf(VMSG, 0, "[%s] compute_derivative: done fft, cpu time = %f\n", fdate(), time);

    cputime.fft += time;
  }

  fflush(stdout);

  return 0;
}


/* --------------------------------------------------------
   greens_function
   -------------------------------------------------------- */

double greens_function(double *diff_comp, double k_squared, int first_derivative, int second_derivative)
{
  if (first_derivative == -1 && second_derivative == -1)
    return 1.0;

  if (first_derivative == 0 && second_derivative == 0)
    return -diff_comp[first_derivative] * diff_comp[second_derivative] / k_squared;
  else
    return diff_comp[first_derivative] * diff_comp[second_derivative] / k_squared;
}


/* --------------------------------------------------------
   write_in_cvector / write_from_cvector
   -------------------------------------------------------- */

extern "C"
void write_in_cvector(int ThisGrid, double * restrict vector)
{
  dvec * restrict target = (dvec*)cvector_fft[ThisGrid];
  dvec * restrict source = (dvec*)vector;
  int mysize = GRID.total_local_size_fft / DVEC_SIZE;

#if !defined(_OPENMP)
#pragma GCC ivdep
#endif
#ifdef _OPENMP
#pragma omp for schedule(simd:static)
#endif
  for (int i = 0; i < mysize; i++)
    *(target + i) = *(source + i);

  for (int i = mysize * DVEC_SIZE; i < (int)GRID.total_local_size_fft; i++)
    *((double*)cvector_fft[ThisGrid] + i) = *(vector + i);
}


extern "C"
void write_from_cvector(int ThisGrid, double * restrict vector)
{
  dvec * restrict source = (dvec*)cvector_fft[ThisGrid];
  dvec * restrict target = (dvec*)vector;
  int mysize = GRID.total_local_size_fft / DVEC_SIZE;

#if !defined(_OPENMP)
#pragma GCC ivdep
#endif
#ifdef _OPENMP
#pragma omp for schedule(simd:static)
#endif
  for (int i = 0; i < mysize; i++)
    *(target + i) = *(source + i);

  for (int i = mysize * DVEC_SIZE; i < (int)GRID.total_local_size_fft; i++)
    *(vector + i) = *((double*)cvector_fft[ThisGrid] + i);
}


/* --------------------------------------------------------
   write_in_rvector / write_from_rvector
   -------------------------------------------------------- */

extern "C"
void write_in_rvector(int ThisGrid, double * restrict vector)
{
  dvec * restrict target = (dvec*)rvector_fft[ThisGrid];
  dvec * restrict source = (dvec*)vector;
  int mysize = GRID.total_local_size / DVEC_SIZE;

#if !defined(_OPENMP)
#pragma GCC ivdep
#endif
#ifdef _OPENMP
#pragma omp for schedule(simd:static)
#endif
  for (int i = 0; i < mysize; i++)
    *(target + i) = *(source + i);

  for (int i = mysize * DVEC_SIZE; i < (int)GRID.total_local_size; i++)
    *((double*)rvector_fft[ThisGrid] + i) = *(vector + i);
}


extern "C"
void write_from_rvector(int ThisGrid, double * restrict vector)
{
  dvec * restrict source = (dvec*)rvector_fft[ThisGrid];
  dvec * restrict target = (dvec*)vector;
  int mysize = GRID.total_local_size / DVEC_SIZE;

#if !defined(_OPENMP)
#pragma GCC ivdep
#endif
#ifdef _OPENMP
#pragma omp for schedule(simd:static)
#endif
  for (int i = 0; i < mysize; i++)
    *(target + i) = *(source + i);

  for (int i = mysize * DVEC_SIZE; i < (int)GRID.total_local_size; i++)
    *(vector + i) = *((double*)rvector_fft[ThisGrid] + i);
}


/* --------------------------------------------------------
   write_from_rvector_to_products
   -------------------------------------------------------- */

extern "C"
void write_from_rvector_to_products(int ThisGrid, int ia, int order)
{
  switch (order)
    {
    case 1:
#ifdef _OPENMP
#pragma omp parallel
      {
#pragma omp for nowait
#endif
	for (int index = 0; index < (int)MyGrids[ThisGrid].total_local_size; index++)
	  products[index].Vel[ia] = *((double*)rvector_fft[ThisGrid] + index);
#ifdef _OPENMP
      }
#endif
      break;

#ifdef TWO_LPT
    case 2:
#ifdef _OPENMP
#pragma omp parallel
      {
#pragma omp for nowait
#endif
	for (int index = 0; index < (int)MyGrids[ThisGrid].total_local_size; index++)
	  products[index].Vel_2LPT[ia] = *((double*)rvector_fft[ThisGrid] + index);
#ifdef _OPENMP
      }
#endif
      break;

#ifdef THREE_LPT
    case 3:
#ifdef _OPENMP
#pragma omp parallel
      {
#pragma omp for nowait
#endif
	for (int index = 0; index < (int)MyGrids[ThisGrid].total_local_size; index++)
	  products[index].Vel_3LPT_1[ia] = *((double*)rvector_fft[ThisGrid] + index);
#ifdef _OPENMP
      }
#endif
      break;

    case 4:
#ifdef _OPENMP
#pragma omp parallel
      {
#pragma omp for nowait
#endif
	for (int index = 0; index < (int)MyGrids[ThisGrid].total_local_size; index++)
	  products[index].Vel_3LPT_2[ia] = *((double*)rvector_fft[ThisGrid] + index);
#ifdef _OPENMP
      }
#endif
      break;
#endif
#endif

    default:
      break;
    }
}


/* --------------------------------------------------------
   dump_cvector: debug dump of complex k-space vector
   -------------------------------------------------------- */

extern "C"
void dump_cvector(double * restrict vector, int T, int Nmesh,
		  ptrdiff_t * restrict local_n, ptrdiff_t * restrict local_start,
		  char *filename, int ThisGrid)
{
  int ii, i, j, k, addr, addr_;
  int Nmesh_2 = Nmesh / 2;
  FILE *file;
  char myfilename[300];

  sprintf(myfilename, "partial_%d", ThisTask);

  for (ii = 0; ii < NTasks; ii++)
    {
      if ((ThisTask == ii) && (local_start[_z_] < Nmesh_2 - 1))
	{
	  file = fopen(myfilename, "w");

	  if (T == 1)
	    {
	      for (j = 0; j < local_n[_y_]; j++)
		for (i = 0; i < local_n[_x_]; i++)
		  for (k = 0; k < (local_n[_z_]) && (k + local_start[_z_] <= Nmesh_2); k++)
		    {
		      if (internal.dump_kdensity == 1)
			addr_ = ((i + local_start[_x_]) * Nmesh + j + local_start[_y_]) * (Nmesh_2 + 1) + k + local_start[_z_];
		      else
			addr_ = ((j + local_start[_y_]) * Nmesh + i + local_start[_x_]) * (Nmesh_2 + 1) + k + local_start[_z_];
		      addr = 2 * ((j * local_n[_x_] + i) * local_n[_z_] + k);
		      fprintf(file, "%d - %g %g\n", addr_, vector[addr], vector[addr + 1]);
		    }
	    }
	  else if (T > 1)
	    {
	      for (j = 0; j < local_n[_y_]; j++)
		for (k = 0; k < (local_n[_z_]) && (k + local_start[_z_] <= Nmesh_2); k++)
		  for (i = 0; i < local_n[_x_]; i++)
		    {
		      if (internal.dump_kdensity == 1)
			addr_ = ((i + local_start[_x_]) * Nmesh + j + local_start[_y_]) * (Nmesh_2 + 1) + k + local_start[_z_];
		      else
			addr_ = ((j + local_start[_y_]) * Nmesh + k + local_start[_z_]) * (Nmesh_2 + 1) + i + local_start[_x_];
		      addr = 2 * ((j * local_n[_z_] + k) * local_n[_x_] + i);
		      fprintf(file, "%d - %g %g\n", addr_, vector[addr], vector[addr + 1]);
		    }
	    }
	  else
	    {
	      for (i = 0; i < local_n[_x_]; i++)
		for (j = 0; j < local_n[_y_]; j++)
		  for (k = 0; k < (local_n[_z_]) && (k + local_start[_z_] <= Nmesh_2); k++)
		    {
		      if (internal.dump_kdensity == 2)
			addr_ = ((j + local_start[_y_]) * Nmesh + i + local_start[_x_]) * (Nmesh_2 + 1) + k + local_start[_z_];
		      else
			addr_ = ((i + local_start[_x_]) * Nmesh + j + local_start[_y_]) * (Nmesh_2 + 1) + k + local_start[_z_];
		      addr = 2 * ((i * local_n[_y_] + j) * local_n[_z_] + k);
		      fprintf(file, "%d - %g %g\n", addr_, vector[addr], vector[addr + 1]);
		    }
	    }

	  fflush(file);
	  fclose(file);
	}

      MPI_Barrier(MPI_COMM_WORLD);
    }

  if (ThisTask == 0)
    {
      int err;
      sprintf(myfilename, "cat partial_* | sort -k1 -n > %s", filename);
      err = system(myfilename);
      err = system("rm -f partial_*");
      if (err != 0)
	dprintf(VXX, 0, "something got wrong while writing cvector dump file\n");
    }
}


/* --------------------------------------------------------
   dump_rvector: debug dump of real-space vector
   -------------------------------------------------------- */

extern "C"
void dump_rvector(double * restrict vector, int Nmesh,
		  ptrdiff_t * restrict local_n, ptrdiff_t * restrict local_start,
		  char *filename, int ThisGrid)
{
  int ii, i, j, k, addr, addr_;
  FILE *file;
  char myfilename[300];

  sprintf(myfilename, "partial_%d", ThisTask);

  for (ii = 0; ii < NTasks; ii++)
    {
      if (ThisTask == ii)
	{
	  file = fopen(myfilename, "w");

	  for (i = 0; i < local_n[_x_]; i++)
	    for (j = 0; j < local_n[_y_]; j++)
	      for (k = 0; k < local_n[_z_]; k++)
		{
		  addr_ = ((i + local_start[_x_]) * Nmesh + j + local_start[_y_]) * Nmesh + k + local_start[_z_];
		  addr  = ((i * local_n[_y_] + j) * local_n[_z_] + k);

		  fprintf(file, "%d  %d %d %d  %g\n", addr_,
			  (int)(i + local_start[_x_]), (int)(j + local_start[_y_]), (int)(k + local_start[_z_]),
			  vector[addr]);
		}

	  fflush(file);
	  fclose(file);
	}

      MPI_Barrier(MPI_COMM_WORLD);
    }

  if (ThisTask == 0)
    {
      int err;
      sprintf(myfilename, "cat partial_* | sort -k1 -n > %s", filename);
      err = system(myfilename);
      err = system("rm -f partial_*");
      if (err != 0)
	dprintf(VXX, 0, "something got wrong while writing cvector dump file\n");
    }
}
