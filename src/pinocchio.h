/*****************************************************************
 *                        PINOCCHIO  V5.1                        *
 *  (PINpointing Orbit-Crossing Collapsed HIerarchical Objects)  *
 *****************************************************************

 This code was written by
 Pierluigi Monaco, Tom Theuns, Giuliano Taffoni, Marius Lepinzan,
 Chiara Moretti, Luca Tornatore, David Goz, Tiago Castro
 Copyright (C) 2025

 github: https://github.com/pigimonaco/Pinocchio
 web page: http://adlibitum.oats.inaf.it/monaco/pinocchio.html

 This program is free software; you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation; either version 2 of the License, or
 (at your option) any later version.
 This program is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.
 You should have received a copy of the GNU General Public License
 along with this program; if not, write to the Free Software
 Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
*/


#pragma once

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <limits.h>
#include <mpi.h>
#include <string.h>
#include <time.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_roots.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_odeiv2.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_spline2d.h>
//#include <pfft.h> //Decide whether to keep it or to get rid of it
#include <assert.h>
#include <sys/types.h>
#include <unistd.h>

/* Include HeFFTe */
//############################
#include <heffte.h>
//############################

#ifdef _OPENMP
   #include <omp.h>
#else
   #define omp_get_thread_num()  0
   #define omp_get_num_threads() 1
   #define omp_in_parallel()     0
   /* without OpenMP there are no threads, so MPI_Wtime is as good a clock and
      calling it is unquestionably legal */
   #define omp_get_wtime()       MPI_Wtime()
#endif // _OPENMP
#ifdef USE_GPERFTOOLS
#include <gperftools/profiler.h>
#endif

/* If you want to activate multi-threading for HeFFTe */
#if defined(_OPENMP) && !defined(GPU_OMP_FULL)
#include <fftw3.h>
#endif


/* Choose your backend, modify it if you're using non-NVIDIA GPUs */
#if defined GPU_OMP_FULL
#define BACKEND Heffte_BACKEND_CUFFT
#else
#define BACKEND Heffte_BACKEND_FFTW
#endif

#ifdef GPU_OMP
#define ALIGN_GPU     256

#if defined(GPU_OMP) && defined(GPU_OMP_FULL)
#error "GPU_OMP and GPU_OMP_FULL are mutually exclusive"
#endif

/* for code portability (NVIDIA / AMD) is better do not */
/* hard code the block size                             */
/* #define GPU_OMP_BLOCK 32
// sanity check
#if GPU_OMP_BLOCK > 1024
#error "GPU_OMP_BLOCK cannot be larger than 1024"
#endif */

#endif // GPU_OMP 
#if defined(CUSTOM_INTERPOLATION) || defined(GPU_OMP) || defined(GPU_OMP_FULL)
#include "cubic_spline_interpolation.h"
#endif // defined(CUSTOM_INTERPOLATION) || defined(GPU_OMP) || defined(FULL_GPU_OMP)

// header for PMT library
#include "energy/energy_pmt.h"

/* this library is used to vectorize the computation of collapse times */
/* #if !(defined(__aarch64__) || defined(__arm__)) */
/* #include <immintrin.h> */
/* #endif */

/* Defines */
#define NYQUIST 1.
#define PI      3.14159265358979323846 
#define LBLENGTH 400
#define SBLENGTH 512
#define GBYTE 1073741824.0
#define MBYTE 1048576.0
#define alloc_verbose 0
#define MAXOUTPUTS 100
#define SPEEDOFLIGHT ((double)299792.458) /* km/s */
#define GRAVITY ((double)4.30200e-9)      /*  (M_sun^-1 (km/s)^2 Mpc)  */
#define NBINS 210     /* number of time bins in cosmological quantities */
#define FRAGFIELDS 6    /* frag_pos, indices, indicesY, sorted_pos, group_ID, linking_list */

#define NSIGMA ((double)6.0)
#define STEP_VAR ((double)0.3)  //0.2)   /* this sets the spacing for smoothing radii */

#define NV 6
#define FILAMENT 1
#define SHIFT 0.5

#define ORDER_FOR_GROUPS 2
#define ORDER_FOR_CATALOG 3

#define ALIGN 32   /* for memory alignment */
#define UINTLEN 32 /* 8*sizeof(unsigned int) */

// #define ADD_RMAX_TO_SNAPSHOT

/* these templates define how to pass from coordinates to indices */
#define INDEX_TO_COORD(I, X, Y, Z, L) ({(Z) = (I) % (L)[_z_]; int _KK_ = (I) / (L)[_z_]; (Y) = _KK_ % (L)[_y_]; (X) = _KK_ / (L)[_y_]; })
#define COORD_TO_INDEX(X, Y, Z, L) ((Z) + (L)[_z_] * ((Y) + (L)[_y_] * (X)))

/* coordinates */
#define _x_ 0
#define _y_ 1
#define _z_ 2

#define DECOMPOSITION_LIMIT_FACTOR_2D 1 /* smallest allowed side lenght of rectangular pencils in */
                                        /* 2D decomposition of FFT */

/* debug levels */
#define dprintf(LEVEL, TASK, ...)                                    \
  do                                                                 \
  {                                                                  \
    if (((LEVEL) <= internal.verbose_level) && (ThisTask == (TASK))) \
      fprintf(stdout, __VA_ARGS__);                                  \
  } while (1 == 0)
#define VDBG 4   // verbose level for debug
#define VDIAG 2  // verbose level for diagnostics
#define VMSG 1   // verbose level for flow messages
#define VXX 0    // essential messages
#define VERR VXX // non letal errors
#define VXERR -1 // letal errors

#define SWAP_INT(A, B) (A) ^= (B), (B) ^= (A), (A) ^= (B);

/* checks of compiler flags */
#if defined(THREE_LPT) && !defined(TWO_LPT)
#define TWO_LPT
#endif

#if !defined(ELL_SNG) && !defined(ELL_CLASSIC)
#define ELL_CLASSIC
#endif

#if (defined(READ_PK_TABLE) || defined(MOD_GRAV_FR)) && !defined(SCALE_DEPENDENT)
#define SCALE_DEPENDENT
#endif

#if defined(READ_PK_TABLE) && defined(MOD_GRAV_FR)
#error REAK_PK_TABLE and MOD_GRAV_FR cannot be chosen together
#endif

#if defined(MOD_GRAV_FR) && !defined(FR0)
#error Please set a value to FR0 when you choose MOD_GRAV_FR
#endif

#if defined(MOD_GRAV_FR) && defined(FR0)
#warning "You have correctly compiled the code for the modified gravity scenario. However, please keep in mind that the modified gravity run (MOD_GRAV_FR) is still under development, and this mode should be used with extreme caution as it may not be fully stable. If you are unsure about its usage, please contact the developers for guidance."
#endif

/* Feature gating and sanity checks for Past Light Cone mass maps */
#if defined(MASS_MAPS_FILTER_UNCOLLAPSED) && !defined(SNAPSHOT)
#error "MASS_MAPS_FILTER_UNCOLLAPSED requires SNAPSHOT to provide per-particle collapse redshift (ZACC). Enable SNAPSHOT or disable MASS_MAPS_FILTER_UNCOLLAPSED."
#endif

/* vectorialization */
#define DVEC_SIZE 4

typedef double dvec __attribute__((vector_size(DVEC_SIZE * sizeof(double))));
typedef long int ivec __attribute__((vector_size(DVEC_SIZE * sizeof(long int))));

typedef union
{
  dvec V;
  double v[DVEC_SIZE];
} dvec_u;

typedef union
{
  ivec V;
  int v[DVEC_SIZE];
} ivec_u;

/* variables and type definitions */
extern int ThisTask, NTasks;

/* FRAG_OMP sub-box decomposition: see variables.c.  Shared across the
   threads of a rank; only the per-sub-box descriptor (subbox) is private. */
extern int NFragThreads;
extern int frag_nbox[3];
extern double frag_sizeG;
extern unsigned int frag_Nalloc;
/* fills the calling thread's subbox descriptor for global sub-box isub */
void setup_subbox_geometry(int isub);
/* pfft-related variables */
/* extern int pfft_flags_c2r, pfft_flags_r2c; */
extern MPI_Comm FFT_Comm;

#if defined(GPU_OMP)

/* memory in the CubicSpline */
struct gpu_memory_spline
{
  size_t offset;
  size_t x;
  size_t y;
  size_t d2y_data;
  size_t coeff_a;
  size_t coeff_b;
  size_t coeff_c;
  size_t coeff_d;
  size_t count;
};

struct gpu_memory_products
{
  size_t offset;
  size_t Rmax;
  size_t Fmax;
  size_t count;
};

struct gpu_memory_second_derivatives
{
  size_t offset;
  size_t tensor[6];
  size_t count;
};
  
typedef struct
{
                                                                  /* one-to-one correspondence between MPI processes        */
                                                                  /* and GPUs is assumed                                    */
  size_t memory;                                                  /* total GPU required memory                              */
  char *gpu_main_memory;                                          /* pointer to the total memory allocated on the GPU       */
  struct gpu_memory_spline memory_spline;                         /* memory in bytes required by the GPU spline             */
  struct gpu_memory_products memory_products;                     /* memory in bytes required by the GPU products           */
  struct gpu_memory_second_derivatives memory_second_derivatives; /* memory in bytes required by the GPU second derivatives */
} gpuOMP;

extern int hostID; /* host's (MPI process) ID                 */
extern int devID;  /* device's ID assigned to the MPI process */

#endif // GPU_OMP 

typedef struct
{
  int tasks_subdivision_dim;            /* 1, 2 or 3 to divide in slabs, pencils and volumes */
  int tasks_subdivision_3D[4];          /* ??? */
  int constrain_task_decomposition[3];  /* constraints on the number of subdivisions for each dimension */
  int verbose_level;                    /* for dprintf */
  int mimic_original_seedtable;         /* logical, set to 1 to reproduce exactly GenIC */
  //int dump_vectors;                     /* logical, dump vectors to files */
  int dump_seedplane;                   /* logical, dump seedplane to files */
  int dump_kdensity;                    /* logical, dump Fourier-space density to files */
  int large_plane;                      /* select the new generation of ICs */
  int nthreads_omp;                     /* number of OMP threads */
  int nthreads_fft;                     /* number of FFT threads */
#ifdef GPU_OMP
  gpuOMP device;                        /* structure to handle the GPU */
#endif // GPU_OMP
} internal_data;
extern internal_data internal;

typedef unsigned int uint;
//typedef unsigned long long int UL;  // mi pare non ci sia


#ifdef DOUBLE_PRECISION_PRODUCTS
#define MPI_PRODFLOAT MPI_DOUBLE
typedef double PRODFLOAT;
#define EPSILON DBL_EPSILON
#else
#define MPI_PRODFLOAT MPI_FLOAT
typedef float PRODFLOAT;
#define EPSILON FLT_EPSILON
#endif

typedef struct  // RIALLINEARE?
{
  int Rmax;
  PRODFLOAT Fmax,Vel[3];
#ifdef TWO_LPT
  PRODFLOAT Vel_2LPT[3];
#ifdef THREE_LPT
  PRODFLOAT Vel_3LPT_1[3],Vel_3LPT_2[3];
#endif
#endif

#ifdef SNAPSHOT
  PRODFLOAT zacc;
  int group_ID;
#endif

#ifdef RECOMPUTE_DISPLACEMENTS
  PRODFLOAT Vel_prev[3];
#ifdef TWO_LPT
  PRODFLOAT Vel_2LPT_prev[3];
#ifdef THREE_LPT
  PRODFLOAT Vel_3LPT_1_prev[3],Vel_3LPT_2_prev[3];
#endif
#endif
#endif

} product_data __attribute__((aligned (ALIGN)));  // VERIFICARE

#if defined(GPU_OMP)

typedef struct
{
  int       *Rmax;
  PRODFLOAT *Fmax;
} gpu_product_data;

extern gpu_product_data gpu_products, host_products;
#pragma omp declare target(gpu_products)

#elif defined(GPU_OMP_FULL)

typedef struct
{
  int        *Rmax;
  PRODFLOAT  *Fmax;
} gpu_product_data;

extern gpu_product_data gpu_products;
extern int hostID; /* host's (MPI process) ID                 */
extern int devID;  /* device's ID assigned to the MPI process */

#endif // GPU_OMP_FULL

extern char *main_memory, *wheretoplace_mycat;

extern product_data *products, *frag;
#ifdef FRAG_OMP
/* products stays shared: it is the rank-level output of fmax, read-only
   during fragmentation.  frag is per-thread: it holds the thread's own
   sub-box plus its own boundary layer. */
#pragma omp threadprivate(frag)
#endif

extern unsigned int *cubes_ordering;

extern unsigned int **seedtable;

extern double **kdensity;
extern double **density;
extern double ***first_derivatives;
extern double *second_derivatives;

#if defined(GPU_OMP) 
typedef struct
{
  double *tensor[6];
} gpu_second_derivatives_data;

extern gpu_second_derivatives_data gpu_second_derivatives;
#pragma omp declare target(gpu_second_derivatives)
#endif

#if defined(GPU_OMP_FULL)
// #pragma omp declare target(second_derivatives)
extern int kspace_device_path;
#endif
extern double **VEL_for_displ;

#if defined(TABULATED_CT)
extern int    Ncomputations, start, length;
extern double *CT_table;
extern double bin_x;
extern double *delta_vector;
extern        gsl_interp_accel *accel;
extern FILE   *CTtableFilePointer;
#if defined(GPU_OMP_FULL)
#pragma omp declare target(CT_table, bin_x)
#endif // GPU_OMP_FULL
#endif // TABULATED_CT

#if defined(TABULATED_CT) && !defined(CUSTOM_INTERPOLATION) && !defined(GPU_OMP_FULL)
extern gsl_spline ***CT_Spline;
#endif

#ifdef TWO_LPT
extern double *kvector_2LPT;
extern double *source_2LPT;
#ifdef THREE_LPT
extern double *kvector_3LPT_1, *kvector_3LPT_2;
extern double *source_3LPT_1, *source_3LPT_2;
#endif
#endif

extern double Rsmooth;
typedef struct
{
  int Nsmooth;
  double *Radius, *Variance, *TrueVariance;
#ifdef SCALE_DEPENDENT
  double *Rad_GM, *k_GM_dens, *k_GM_displ, *k_GM_vel;
#endif
} smoothing_data;
extern smoothing_data Smoothing;
#if defined(GPU_OMP_FULL)
#pragma omp declare target(Smoothing)
#endif // GPU_OMP_FULL

extern int Ngrids;
typedef struct
{
  unsigned int       total_local_size, total_local_size_fft;
  unsigned int       off, ParticlesPerTask;
  ptrdiff_t          GSglobal[3];
  ptrdiff_t          GSlocal[3];
  ptrdiff_t          GSstart[3];
  ptrdiff_t          GSlocal_k[3];
  ptrdiff_t          GSstart_k[3];
  double             lower_k_cutoff, upper_k_cutoff, norm, BoxSize, CellSize;
  heffte_plan          plan;
  unsigned long long Ntotal;
} grid_data;
extern grid_data *MyGrids;

/* DEFINE MY COMPLEX STRUCTURE FOR DOUBLE COMPLEX ARRAYS */
struct my_double_complex
{
  double real;
  double imag;
}__attribute__((__packed__));

extern long int cvector_size;
extern struct my_double_complex **cvector_fft; /* Now cvector_fft is a struct my_double_complex, not pfft_complex anymore */
extern double **rvector_fft;

/* Structure containing informations about heffte options */
extern heffte_plan_options options_fft;

/* define inbox and outbox to be initialized in set_one_grid(ThisGrid) function */
extern int inbox_low[3], inbox_high[3], outbox_low[3], outbox_high[3];

#ifdef READ_PK_TABLE
typedef struct
{
  int Nkbins, NCAMB;
  char MatterFile[SBLENGTH], RedshiftsFile[LBLENGTH];
  double *Logk, *LogPkref, D2ref, *Scalef, *RefGM;
} camb_data;
#endif

typedef struct
{
  double Omega0, OmegaLambda, Hubble100, Sigma8, OmegaBaryon, DEw0, DEwa,
      PrimordialIndex, InterPartDist, BoxSize, BoxSize_htrue, BoxSize_h100, ParticleMass,
      StartingzForPLC, LastzForPLC, InputSpectrum_UnitLength_in_cm, WDM_PartMass_in_kev,
      BoundaryLayerFactor, Largest, MaxMemPerParticle, k_for_GM, PredPeakFactor, PLCAperture,
      PLCCenter[3], PLCAxis[3];
  char RunFlag[SBLENGTH], DumpDir[SBLENGTH], TabulatedEoSfile[LBLENGTH], ParameterFile[LBLENGTH],
      OutputList[LBLENGTH], FileWithInputSpectrum[LBLENGTH], CTtableFile[LBLENGTH];
  int GridSize[3], DumpProducts, ReadProductsFromDumps,
      CatalogInAscii, DoNotWriteCatalogs, DoNotWriteHistories, WriteTimelessSnapshot,
      OutputInH100, RandomSeed, MaxMem, NumFiles,
      BoxInH100, simpleLambda, AnalyticMassFunction, MinHaloMass, PLCProvideConeData, ExitIfExtraParticles,
      use_transposed_fft, FixedIC, PairedIC, use_gpu_direct,
      FragThreads, /* FRAG_OMP: sub-boxes per MPI rank (1 = pure-MPI behaviour) */
      NumMassPlanes,         /* number of mass planes for MASS_MAPS feature (0 disables) */
      MassMapNSIDE;          /* HEALPix NSIDE for MASS_MAPS (0 disables) */
  double MassMapMasterMaxGB; /* Max GB of memory rank 0 may use for one HEALPix plane (counts array) */
#ifdef READ_HUBBLE_TABLE
  char HubbleTableFile[LBLENGTH];
#endif
#ifdef READ_PK_TABLE
  camb_data camb;
#endif
} param_data;
extern param_data params;

typedef struct
{
  int n;
  double F[MAXOUTPUTS], z[MAXOUTPUTS], zlast, Flast;
} output_data;
extern output_data outputs;

typedef struct
{
  unsigned int Npart, Ngood, Nstored, PredNpeaks, maplength;
  unsigned int Nalloc, Nneeded;
  /* Results of count_peaks() for THIS sub-box.  They used to be locals of
     fragment(), which is fine while a rank owns one sub-box; under FRAG_OMP
     they must survive the switch to another sub-box and back, so they live
     here and are saved/restored for free by bind/save_subbox_arena() via
     A->sb.  NgoodPeaks is the number of PEAKS in the well-resolved region,
     not to be confused with Ngood above, which is the number of PARTICLES
     in it and is a purely geometric quantity set at initialization. */
  int Npeaks, NgoodPeaks;
  int nbox[3];
  int mybox[3];
  int Lgrid[3];
  int Lgwbl[3];
  int start[3];
  int stabl[3];
  int safe[3];
  int pbc[3];
  double SafetyBorder, overhead;
} subbox_data;
extern subbox_data subbox;

/* ====================================================================
   FRAG_OMP — sub-box decomposition across OpenMP threads
   ====================================================================

   The MPI fragmentation already solves the problem of splitting the
   causal loop across independent domains, and it solves it WITHOUT any
   reconciliation: each rank fragments its own sub-box plus a boundary
   layer, and keeps only the halos whose peak falls in its resolved
   region.  Every halo is therefore produced by exactly one rank, which
   already holds every particle it needs.  No stitching, no violation of
   the z_c ordering.

   FRAG_OMP gives OpenMP threads the same job.  R ranks x T threads uses
   ONE decomposition into R*T sub-boxes (not a hierarchical split), with
   rank r owning sub-boxes [r*T, r*T+T).  The equivalence is therefore
   exactly testable: R ranks x T threads must produce byte-identical
   catalogs to (R*T) ranks x 1 thread.

   THE INVARIANT, which is the whole reason this differs from the two
   tiling attempts that failed (archive/omp_parallel_groups and
   archive/fastfrag-subvolume):

       private state  +  redundant boundary layer  +  NO reconciliation

   Sharing groups[] between threads, even under a lock, turns this back
   into the 8-colour design and breaks the physics.  Do not do it.

   Implementation note: the fragmentation state below is made
   threadprivate rather than threaded through a context pointer.  There
   are ~700 references to it across 8 files; a context parameter would
   mean rewriting all of them, which is what left FastFrag with a
   duplicated copy of the accretion/merge criteria.  With threadprivate,
   build_groups.c needs no source change at all: each thread simply sees
   its own sub-box.

   Careful: inside a parallel region thread 0 IS the master, so it shares
   the master's copy.  Rank-level values of these variables are therefore
   clobbered by thread 0 and must be saved/restored around the region if
   still needed.
   ==================================================================== */
#ifdef FRAG_OMP
#pragma omp threadprivate(subbox)
#endif

#ifdef MASS_MAPS
/* ------------------------------------------------------------ */
/* Mass sheet definitions derived from output redshift list     */
/* Each consecutive pair (z_hi > z_lo) defines one sheet.       */
/* ------------------------------------------------------------ */
typedef struct
{
  double z_hi, z_lo;     /* redshift bounds (z_hi > z_lo) */
  double chi_hi, chi_lo; /* comoving distances (same order) */
  double inv_dchi;       /* 1/(chi_hi - chi_lo) */
  double delta_z;        /* z_hi - z_lo */
  double delta_chi;      /* chi_hi - chi_lo */
  double da_hi, da_lo;   /* angular diameter distances at boundaries */
  double chi3_diff;      /* chi_hi^3 - chi_lo^3 */
} MassSheet;

extern MassSheet *MassSheets;
extern int NMassSheets;            /* = outputs.n - 1 when MASS_MAPS active */
extern double *MassMapBoundaryZ;   /* length NMassSheets+1 (== outputs.n) */
extern double *MassMapBoundaryChi; /* length NMassSheets+1 */
extern double *MassMapBoundaryDA;  /* length NMassSheets+1 */
int mass_maps_init_sheets(void);   /* allocate & fill MassSheets; returns 0 on success */
void mass_maps_free_sheets(void);
int mass_maps_write_sheet_table(void);

/* MASS_MAPS / PLC auxiliary utilities */
int mass_maps_particle_sign_change(int rep_id,
                                   const double q[3],                      /* Lagrangian or reference position */
                                   const double disp_prev[3],              /* previous total displacement */
                                   const double disp_curr[3],              /* current total displacement */
                                   double z_prev,                          /* previous redshift */
                                   double z_curr,                          /* current redshift */
                                   double *alpha_out,                      /* crossing interpolation fraction (0..1) */
                                   double entry_pos[3],                    /* interpolated entry Eulerian position */
                                   double *chi_cross_out);                 /* interpolated comoving distance at crossing */
int mass_maps_point_inside_lightcone(const double pos[3], long *ipix_out); /* if inside and NSIDE>0 sets *ipix_out, else -1 */
/* Segment-level orchestrator (called after build_groups). */
void mass_maps_process_segment(int segment_index, double z_segment, int is_first_segment);
#endif /* MASS_MAPS */

typedef struct
{
  double init, total, dens, fft, coll, invcoll, ell, vel, lpt, fmax, distr, sort, group, frag, io,
      deriv, mem_transf, partial, set_subboxes, set_plc, memory_allocation, fft_initialization, fft_compute
#ifdef PLC
      ,
      plc,       /* time actually spent inside the three PLC regions          */
      plc_span,  /* wall-clock span of the PLC-active part of the groups loop */
      /* disjoint breakdown of plc (see build_groups.c) */
      plc_sync,  /* MPI rendez-vous of the periodic PLC check (load imbalance)*/
      plc_io,    /* the three write_PLC() calls: catalog gather + disc writes */
      plc_check, /* per-particle light-cone crossing test (geometry)          */
      plc_final  /* final scan over all groups, net of its writes             */
#endif
      ;
} cputime_data;
extern cputime_data cputime;

#if defined(GPU_OMP) || defined(GPU_OMP_FULL)

typedef struct
{
  double collapse_times; 
} gpu_functions;

typedef struct
{
  /* timing of the accelerated routine */
  gpu_functions computation;
  /* timing of the memory transfer to/from the accelerated routine */
  gpu_functions memory_transfer;
} gputime_data;
extern gputime_data gputime;
#endif // GPU_OMP || GPU_OMP_FULL

extern int WindowFunctionType;

typedef struct
{
  int Mass;
  PRODFLOAT Pos[3], Vel[3];
#ifdef TWO_LPT
  PRODFLOAT Vel_2LPT[3];
#ifdef THREE_LPT
  PRODFLOAT Vel_3LPT_1[3], Vel_3LPT_2[3];
#endif
#endif
#ifdef RECOMPUTE_DISPLACEMENTS
  PRODFLOAT Vel_prev[3];
#ifdef TWO_LPT
  PRODFLOAT Vel_2LPT_prev[3];
#ifdef THREE_LPT
  PRODFLOAT Vel_3LPT_1_prev[3], Vel_3LPT_2_prev[3];
#endif
#endif
#endif
  int ll, halo_app, mass_at_merger, merged_with, point, bottom, good;
  PRODFLOAT t_appear, t_peak, t_merge;
  unsigned long long int name;
  int trackT, trackC;
#ifdef PLC
  PRODFLOAT Flast;
#endif
} group_data;
extern group_data *groups;
#ifdef FRAG_OMP
#pragma omp threadprivate(groups)
#endif

#ifdef PLC
typedef struct
{
  int i, j, k;
  PRODFLOAT F1, F2;
} replication_data;

typedef struct
{
  int Nreplications, Nmax, Nstored, Nstored_last, Nhalotot;
  double Nexpected;
  double Fstart, Fstop, center[3];
  double xvers[3], yvers[3], zvers[3];
  replication_data *repls;
  int nzbins;
  double delta_z, *nz;
} plc_data;
extern plc_data plc;

typedef struct
{
  int Mass;
  unsigned long long int name;
  PRODFLOAT z, x[3], v[3]; //,rhor,theta,phi;
} plcgroup_data;
extern plcgroup_data *plcgroups;
#ifdef FRAG_OMP
/* Each thread accumulates its own light-cone halos: plcgroups is a private
   buffer and plc.Nstored a private counter, exactly as they are per-rank
   under MPI.  plc also carries rank-level read-only data (Fstart, Fstop,
   repls, ...) that set_plc() fills on the master only, so every thread's
   copy must be seeded from the master before the parallel region.  The
   periodic flush at build_groups.c:512 is an MPI collective and must stay
   on the master: see the hoisting note there. */
#pragma omp threadprivate(plc, plcgroups)
#endif
#endif

extern char date_string[25];

extern int *frag_pos, *indices, *indicesY, *sorted_pos, *group_ID, *linking_list;
#ifdef FRAG_OMP
/* each thread's pointers address its own slice of the fragmentation arena */
#pragma omp threadprivate(frag_pos, indices, indicesY, sorted_pos, group_ID, linking_list)
#endif

/* Dense inverse map of sorted_pos: pos_index[grid_position] = rank in sorted_pos,
   or -1 if that grid position holds no stored particle. Sized at the full subbox
   grid volume (subbox.Npart = Lgwbl[x]*Lgwbl[y]*Lgwbl[z]). Replaces the bsearch
   in find_location() with an O(1) lookup. Carved in the fragmentation arena. */
extern int *pos_index;

extern unsigned int *frag_map, *frag_map_update;
extern int map_to_be_used;
#ifdef FRAG_OMP
#pragma omp threadprivate(pos_index, frag_map, frag_map_update, map_to_be_used)
#pragma omp threadprivate(wheretoplace_mycat)
#endif

/* NOTE: the two types below are NOT under FRAG_OMP.  build_groups.c uses
   bg_state_data in both builds -- with a single file-scope instance when the
   flag is off -- so that the body of the function is literally the same code
   in the two configurations. */
#define NCOUNTERS 15

/* cached per-particle growth weights, indexed by frag[] index (0..Nstored-1).
   Declared here rather than in build_groups.c because the cache is part of the
   per-sub-box state below. */
typedef struct
{
  PRODFLOAT w;
#ifdef TWO_LPT
  PRODFLOAT w2;
#ifdef THREE_LPT
  PRODFLOAT w31, w32;
#endif
#endif
} frag_weight_t;

/* Why build_groups() handed control back.  It is NOT the return value: the
   return stays 0 = ok / 1 = failure, which every caller already tests.  The
   reason is a BITMASK because on the production path two of these are true at
   once: the walk reaches the end of the segment exactly where an output falls
   due (ScaleDep.nseg == outputs.n, see cosmo.c), so OUTPUT|SEGMENT is the
   normal return of every segment but the last, and OUTPUT|DONE of the last.
     OUTPUT  : one or more outputs have become due.  The range that still has
               to be written is [iout_written, iout) in the CALLER's counting;
               it may be empty, and that is legal -- see fragment.c.
     SEGMENT : the walk reached the redshift that closes this segment.  The
               sub-box must not be walked again until the next segment.
     DONE    : the walk is exhausted (the last stored particle has been
               processed).  The sub-box's halos are FINAL and keep
               contributing to every later output; it is never walked again.
               This is the NORMAL end of every run, not an error: the sender
               side of update_distmap() (distribute.c) keeps only particles
               with Fmax >= outputs.Flast, so in the last segment the pause
               condition cannot fire and the walk always runs to the end. */
#define BG_PAUSE_OUTPUT  (1 << 0)
#define BG_PAUSE_SEGMENT (1 << 1)
#define BG_PAUSE_DONE    (1 << 2)

/* State that build_groups() used to keep in `static` locals.  It is NOT global
   state: it is the progress of ONE sub-box through the causal loop (the loop
   cursor, the output index, the PLC schedule, the event counters) plus the
   cache of precomputed growth weights.
   Making it threadprivate would be WRONG: the sub-boxes are first walked
   sequentially on a single thread, which under threadprivate would still share
   one copy and let sub-box 1 resume with sub-box 0's cursor.  It has to travel
   with the arena instead. */
typedef struct
{
  int iout, nstep, nstep_p;
  int last_z;
  /* `started` replaces the first_call argument build_groups() used to take.
     The caller cannot compute it any more: with one segment (nseg == 1, i.e.
     RECOMPUTE_DISPLACEMENTS off) build_groups is re-entered SEVERAL times
     inside the same segment, once per output, so `mysegment == 0` is true on
     re-entries that are not the first.  It has to be the sub-box's own
     memory of having been entered. */
  int started;
  int pause_reason;   /* bitmask of BG_PAUSE_*, see above */
  unsigned long long counters[NCOUNTERS], all_counters[NCOUNTERS];
#ifdef PLC
  int    plc_started, last_check_done;
  double NextF_PLC, DeltaF_PLC;
  double plc_span_start;
#endif
  /* growth-weight cache.  It must be keyed on the SUB-BOX, not only on the
     segment: two sub-boxes share the segment index, so a segment-only key
     would let the second one reuse the first one's weights under its own frag
     indices.  The F == frag[ind].Fmax guard in set_point does not catch that
     (it compares against the current frag), so the result would be silently
     wrong displacements -- plausible, and false. */
  frag_weight_t *weights;
  int   weights_cap, weights_n, weights_valid, weights_seg;
} bg_state_data;

#ifdef FRAG_OMP
/* One carved arena per sub-box owned by this rank.  The array lives in shared
   memory and is filled once, by the master, in
   reallocate_memory_for_fragmentation(); each thread then points its own
   threadprivate pointers at its entry with bind_subbox_arena().  Keeping the
   descriptors shared and the pointers private is what lets build_groups.c
   stay untouched. */
typedef struct
{
  product_data  *frag;
  group_data    *groups;
  void          *wheretoplace_mycat;
#ifdef PLC
  plcgroup_data *plcgroups;
  plc_data       plc;      /* per-sub-box light-cone state (Nstored, ...) */
#endif
  int           *group_ID, *linking_list, *frag_pos;
  int           *indices, *indicesY, *sorted_pos, *pos_index;
  unsigned int  *frag_map, *frag_map_update;
  /* The sub-box descriptor travels with the arena.  It carries state that
     evolves during the run (Nstored, Nneeded, ...), so when the sub-boxes are
     walked SEQUENTIALLY on one thread each rebinding would otherwise discard
     the previous sub-box's progress.  In the threaded version each thread
     keeps its own copy and this is just the seed. */
  subbox_data    sb;
  int            ngroups;
  int            valid;    /* 0 until the descriptor has been seeded */
  bg_state_data  bg;       /* this sub-box's progress through build_groups */
} frag_arena_data;
extern frag_arena_data *frag_arenas;
/* index of the local sub-box this thread is currently bound to */
extern int frag_current_sub;
#pragma omp threadprivate(frag_current_sub)
/* bind: make sub-box t the one this thread works on.  save: write the
   thread's current state back into slot t.  The serial walk pairs them;
   in the parallel region each thread binds once. */
void bind_subbox_arena(int t);
void save_subbox_arena(int t);
#endif

/* ====================================================================
   FRAG_OMP -- iteration over the sub-boxes owned by this rank
   ====================================================================

   Every phase of the redistribution/sorting part of fragment() is a loop
   over the rank's sub-boxes, in GLOBAL sub-box order (ThisTask*T + t), with
   the collective communication kept OUTSIDE the loop: all ranks redistribute
   for sub-box t, then they report, then they sort.  That is deliberately the
   same ordering the pure-MPI code has across ranks, which is what makes
   (R ranks x T sub-boxes) comparable to (R*T ranks x 1 sub-box).

   distribute_alltoall() needs NO changes to serve a sub-box instead of a
   rank: it publishes the receiver geometry with MPI_Allgather(my_subbox)
   (distribute.c:418) and the senders intersect their fft-space box against
   what they received.  Binding the right arena before the call is therefore
   sufficient -- the routing is learned at runtime, never derived from the
   rank index.

   With NFragThreads==1 these macros collapse to a single iteration with no
   binding at all, so the non-FRAG_OMP build executes exactly the original
   sequence of operations.

   They live in the header, not in fragment.c, because build_groups.c needs
   them too since step 2: build_groups_finalize() sums the event counters over
   the arenas before reducing them across ranks.  The output functions will
   need them in step 3, for the same reason.

   What must NOT be wrapped this way: shift_all_displacements() and
   scale_products_displacements() mutate products[], which is fft-space state
   shared by all the sub-boxes of the rank; running them once per sub-box
   would apply the shift T times.  They stay once per rank per segment,
   outside the sub-box loop. */
#ifdef FRAG_OMP
#define FRAG_NSUB    (NFragThreads)
#define FRAG_ISUB    (frag_current_sub)
#define FRAG_BIND(t) bind_subbox_arena(t)
#define FRAG_SAVE(t) save_subbox_arena(t)
#else
#define FRAG_NSUB    1
#define FRAG_ISUB    0
#define FRAG_BIND(t) ((void)(t))
#define FRAG_SAVE(t) ((void)(t))
#endif

/* STEP 6b -- the condition under which the two walks over the sub-boxes (the
   quick pass and the causal loop, both in fragment()) run one thread per
   sub-box.  It is a single macro so the two loops can never disagree.

   FRAG_INSTRUMENT forces them back to serial: the instrumentation keeps
   rank-wide counters, records and z-slices in plain globals (fragi_ctr,
   fragi_recs, fragi_z, ...), which T threads would corrupt, and the point of
   an instrumented run is numbers one can trust.  Making them per-thread is a
   job of its own and buys nothing for production. */
#if defined(FRAG_OMP) && !defined(FRAG_INSTRUMENT)
#define FRAG_WALK_PARALLEL (NFragThreads > 1)
#else
#define FRAG_WALK_PARALLEL 0
#endif

/* fragmentation parameters */
extern double f_m, f_rm, espo, f_a, f_ra, f_200, sigmaD0;

#define NWINT 1000
extern gsl_integration_workspace *workspace;
extern gsl_rng *random_generator;
#define TOLERANCE ((double)1.e-4)

typedef struct
{
  unsigned long long int name;
  int nick, ll, mw, mass, mam;
  PRODFLOAT zme, zpe, zap;
} histories_data;

#define DELTAM 0.05

typedef struct
{
  int NBIN;
  double mmin, mmax, vol, hfactor, hfactor4;
  int *ninbin, *ninbin_local;
  double *massinbin, *massinbin_local;
} mf_data;
extern mf_data mf;

/* splines for interpolations */
extern gsl_spline **SPLINE;
extern gsl_interp_accel **ACCEL;
#if defined(SCALE_DEPENDENT) && defined(ELL_CLASSIC)
extern gsl_spline **SPLINE_INVGROW;
extern gsl_interp_accel **ACCEL_INVGROW;
#endif

#ifdef MOD_GRAV_FR
extern double H_over_c;
#endif

typedef struct
{
  size_t prods, fields, fields_to_keep, fft, first_allocated, fmax_total,
      frag_prods, frag_arrays, groups, frag_allocated, frag_total, all_allocated, all;
} memory_data;
extern memory_data memory;

extern int ngroups;
#ifdef FRAG_OMP
#pragma omp threadprivate(ngroups)
#endif

typedef struct
{
  int M, i;
  PRODFLOAT R, q[3], v[3], D, Dv, w;
  double z, myk;
#ifdef TWO_LPT
  PRODFLOAT D2, D2v, v2[3], w2;
#ifdef THREE_LPT
  PRODFLOAT D31, D31v, v31[3], D32, D32v, v32[3], w31, w32;
#endif
#endif
#ifdef RECOMPUTE_DISPLACEMENTS
  PRODFLOAT v_prev[3];
#ifdef TWO_LPT
  PRODFLOAT v2_prev[3];
#ifdef THREE_LPT
  PRODFLOAT v31_prev[3], v32_prev[3];
#endif
#endif
#endif
} pos_data;

typedef struct
{
  unsigned long long int name;
  PRODFLOAT M, x[3], v[3];
  PRODFLOAT q[3];
#ifndef LIGHT_OUTPUT
  int n;
  int pad;
#endif
} catalog_data;

typedef struct
{
  unsigned long long int name;
#ifndef LIGHT_OUTPUT
  PRODFLOAT red, x, y, z, vx, vy, vz, Mass, theta, phi, v_los, obsz;
#else
  PRODFLOAT red, Mass, theta, phi, obsz;
#endif
} plc_write_data;

typedef struct
{
  int nseg, myseg, no_interp, order;
  double z[MAXOUTPUTS], D[MAXOUTPUTS], D2[MAXOUTPUTS], D31[MAXOUTPUTS], D32[MAXOUTPUTS];
  double redshift; /* this is the redshift used in compute_derivative */
} ScaleDep_data;
extern ScaleDep_data ScaleDep;

/* prototypes for functions defined in collapse_times.c */
int compute_collapse_times(int);
#if defined(GPU_OMP) || defined(GPU_OMP_FULL)
int compute_collapse_times_gpu(int);
#endif // GPU_OMP || GPU_OMP_FULL

#ifdef TABULATED_CT
int    initialize_collapse_times(int, int);
int    reset_collapse_times(int);
double interpolate_collapse_time (const int, const double, const double, const double);
#if defined(GPU_OMP_FULL)
#pragma omp declare target(interpolate_collapse_time)
#endif
int    check_CTtable_header();
void   write_CTtable_header();
#endif

/* prototypes for functions defined in fmax-fftw.c */
int set_one_grid(int);
int compute_fft_plans();
double forward_transform(int);
double reverse_transform(int);
int finalize_fft();
int compute_derivative(int, int, int);
void write_in_cvector(int, double *);
void write_from_cvector(int, double *);
void write_in_rvector(int, double *);
void write_from_rvector(int, double *);
void write_from_rvector_to_products(int, int, int);

// PROBABILMENTE DA TOGLIERE DOPO IL DEBUG
void dump_cvector(double *, int, int, ptrdiff_t *, ptrdiff_t *, char *, int);
void dump_rvector(double *, int, ptrdiff_t *, ptrdiff_t *, char *, int);

/* prototypes for functions defined in allocations.c */
int organize_main_memory(void);
int allocate_main_memory(void);
int deallocate_fft_vectors(int);
int reallocate_memory_for_fragmentation(void);
//int rearrange_memory(int);

/* prototypes for functions defined in GenIC.c */
int GenIC(int);
int GenIC_large(int);  // NE BASTA UNA?
//double VarianceOnGrid(int, double); //, double);

/* prototypes for functions defined in initialization.c */
#if defined(GPU_OMP) || defined(GPU_OMP_FULL) 
int initialization_gpu_omp();
#endif
int initialization();
int find_start(int, int, int);
int find_length(int, int, int);
int set_parameters(void);
int set_grids(void);
int set_subboxes(void);
int set_smoothing(void);
void greetings(void);
int check_parameters_and_directives(void);

/* prototypes in write_snapshot.c */
#ifdef SNAPSHOT
int write_density(int);
int write_LPT_snapshot(void);
int write_timeless_snapshot(void);
#endif

/* prototypes for functions defined in cosmo.c */
int checked_spline_init(gsl_spline *, const double[], const double[], size_t, const char *);
int checked_spline2d_init(gsl_spline2d *, const double[], const double[], const double[], size_t, size_t, const char *);
int initialize_cosmology();
int initialize_MassVariance();
double OmegaMatter(double);
double OmegaLambda(double);
double Hubble(double);
/* STEP 6b: a thread that will evaluate splines concurrently with others asks
   for its own GSL accelerator set with cosmo_accel_thread_begin() and gives
   it back with cosmo_accel_thread_end().  A thread that does neither keeps
   using the shared ACCEL[], exactly as before.  See the block comment at the
   top of cosmo.c for why this is needed at all. */
int  cosmo_accel_thread_begin(void);
void cosmo_accel_thread_end(void);
double Ez(double);
double Hubble_Gyr(double);
double fomega(double, double);
double fomega_2LPT(double, double);
double fomega_3LPT_2(double, double);
double fomega_3LPT_1(double, double);
double CosmicTime(double);
double InverseCosmicTime(double);
double GrowingMode(double, double);
double GrowingMode_2LPT(double, double);
double GrowingMode_3LPT_1(double, double);
double GrowingMode_3LPT_2(double, double);
double InverseGrowingMode(double, int);
#if defined(GPU_OMP) || defined(GPU_OMP_FULL)
#pragma omp declare target (InverseGrowingMode)
#endif // GPU_OMP || FULL_GPU_OMP
double ComovingDistance(double);
double DiameterDistance(double);
double InverseComovingDistance(double);
double PowerSpectrum(double);
double MassVariance(double);
double dMassVariance_dr(double);
double DisplVariance(double);
double Radius(double);
double SizeForMass(double);
double MassForSize(double);
double dOmega_dVariance(double, double);
double AnalyticMassFunction(double, double);
double WindowFunction(double);
double my_spline_eval(gsl_spline *, double, gsl_interp_accel *);
double my_spline_eval_deriv(gsl_spline *, double, gsl_interp_accel *);
int jac(double, const double[], double *, double[], void *);

/* prototypes for functions defined in ReadParamFile.c */
int read_parameter_file();

/* prototypes for functions defined in fmax.c */
int compute_fmax(void);
int compute_displacements(int, int, double);
int compute_first_derivatives(double, int, int, double *);
/* Fast path for scale-independent growth: rescale per-particle displacement
  fields from z_prev to z_curr instead of recomputing FFT derivatives. */
int scale_products_displacements(double z_prev, double z_curr);
char *fdate(void);
int dump_products(void);
int read_dumps(void);

#ifdef TWO_LPT
/* prototypes for functions defined in LPT.c */
int compute_LPT_displacements(int, double);
#endif

/* prototypes for functions defined in distribute.c */
int distribute(void);
int distribute_alltoall(void);

/* ====================================================================
   FRAG_OMP step 6a -- the redistribution split in two halves
   ====================================================================

   distribute_alltoall() is two very different things in one function:

     distribute_local()   keep_data(): the products this rank already holds
                          in its own slice of fft space are copied into the
                          sub-box.  It touches NO MPI at all, and it is where
                          the time goes as soon as T>1 -- at 320^3 on 8
                          sub-boxes, 9.6 s summed over the 21 calls of
                          (R=8,T=1) against 57.4 s over the 84 calls of
                          (R=2,T=4), because a rank with fewer peers owns a
                          larger slice of fft space and scans it once per
                          sub-box.  Being MPI-free, it can run on all the
                          sub-boxes of the rank at the same time.

     distribute_remote()  everything that communicates: the Allgather of the
                          geometries, the need-bitmaps, the Fmax filter and
                          the hypercube exchange.  It stays strictly serial
                          and in global sub-box order, so the sequence of
                          collectives is the one R*T ranks would produce, and
                          MPI_THREAD_FUNNELED is respected: only the thread
                          that drives the loop ever calls MPI.

   dist_carry is the hand-off, one per sub-box.  It carries my_subbox[]
   because intersection() REWRITES the start coordinates of the sub-box it is
   given: a belt that crosses the lower edge of the box has a negative start,
   and intersection() wraps it by +GSglobal.  The original code published
   those rewritten values with MPI_Allgather, because keep_data() had already
   passed my_subbox through intersection() by then.  Rebuilding my_subbox from
   subbox.stabl in the second half would publish the un-wrapped values and
   change the routing, so the wrapped ones travel in the carry instead.

   distribute_alltoall() remains as the two halves back to back, which is what
   the single-sub-box path and the non-FRAG_OMP build keep calling. */
typedef struct
{
  unsigned long long offset; /* frag_offset as the local half left it      */
  int my_subbox[6];          /* normalised by intersection(): see above    */
  double t_keep;             /* its own time, for the phase report         */
  double t_keep3[3];         /* the three passes: build, filter, copy      */
} dist_carry;
int distribute_local(dist_carry *);
int distribute_remote(dist_carry *);
int distribute_back(void);
int my_distribute_back(void);
int distribute_back_alltoall(void);
#ifndef CLASSIC_FRAGMENTATION
/* The Fmax bitmap of the local FFT slab, built once per run of fragment()
   and read-only afterwards: it replaces the per-cell test
   products[i].Fmax >= outputs.Flast inside update_distmap(), which was
   reading a 64-byte cache line to use 4 bytes of it.  See distribute.c. */
int fmaxmap_build(void);
void fmaxmap_free(void);
#endif

/* prototypes for functions defined in fragment.c */
int fragment_driver(void);
int get_mapup_bit(unsigned int);
int get_map_bit(unsigned int);
int get_map_bit_coord(int, int, int);
void set_mapup_bit(int, int, int);
int estimate_file_size(void);
double compute_Nhalos_in_PLC(double, double);

/* prototypes for functions defined in build_groups.c */
int build_groups(int, double);
/* The tail of build_groups() -- the event counters, their cross-rank reduce,
   the final statistics and the teardown -- is a separate function since step
   2, because it must run AFTER the last output has been written, and the
   write is now in the caller.  Called once per rank; it loops over the
   arenas itself. */
int build_groups_finalize(void);
/* The progress of sub-box `isub` through the causal loop.  The caller reads
   pause_reason and iout from it to drive the write.  Without FRAG_OMP there
   is a single instance and the argument is ignored. */
bg_state_data *bg_state_of(int isub);
int quick_build_groups(int);
int update_map(unsigned int *);

// RIMETTERE LA LETTURA DEL WHITE NOISE
// #ifdef WHITENOISE
// int read_white_noise(void);
// #endif

/* fragmentation prototypes */
void condition_for_accretion(int, int, int, int, int, PRODFLOAT, int, double *, double *); // LEVARE primo argomento
void condition_for_merging(PRODFLOAT, int, int, int *);
void set_obj(int, PRODFLOAT, pos_data *);
void set_obj_vel(int, PRODFLOAT, pos_data *);
void set_point(int, int, int, int, PRODFLOAT, pos_data *);
void set_group(int, pos_data *);
PRODFLOAT q2x(int, pos_data *, int, double, int);
PRODFLOAT vel(int, pos_data *);
PRODFLOAT distance(int, pos_data *, pos_data *);
void clean_list(int *);
PRODFLOAT virial(int, PRODFLOAT, int);
void merge_groups(int, int, PRODFLOAT);
void update_history(int, int, PRODFLOAT);
void accretion(int, int, int, int, int, PRODFLOAT);
void update(pos_data *, pos_data *);
int write_catalog(int);
#ifdef ONLYFORFIRSTBHS
int write_histories(int);
#else
int write_histories(void);
#endif
int compute_mf(int);
int find_location(int, int, int);
#ifdef PLC
int write_PLC();
void coord_transformation_cartesian_polar(PRODFLOAT *, double *, double *, double *);
#endif

/* SCOREP */
#if defined (_SCOREP)
   /* remove inlining */
   #define FORCE_INLINE
#else
#define FORCE_INLINE // inline
#endif /* _SCOREP */

static inline double GET_SECOND_DERIVATIVES(const int i, const int j, const int k)
{
  return second_derivatives[(i * 6 * MyGrids[i].total_local_size) + (j * MyGrids[i].total_local_size) + k];
}

static inline double* GET_P_SECOND_DERIVATIVES(const int i, const int j, const int k)
{
  return &second_derivatives[(i * 6 * MyGrids[i].total_local_size) + (j * MyGrids[i].total_local_size) + k];
}

static inline void SET_SECOND_DERIVATIVES(const int i, const int j, const int k, const double value)
{
  second_derivatives[(i * 6 * MyGrids[i].total_local_size) + (j * MyGrids[i].total_local_size) + k] = value;
}
