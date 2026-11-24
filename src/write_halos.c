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

#include "pinocchio.h"

#define FTOZ(A) (A > 0.0 ? A - 1 : A);

int NSlices = 1;

int compute_mf(int iout)
{
	/* computes the mass function of the groups and the analytic mass function */

	int i, ibin;
	char filename[LBLENGTH], lab1[10], lab2[10];
	double amass, x, dm, a, a1, a2, a3, m, D, mx, r, massvar, sigma, ni;
	FILE *file;

	D = GrowingMode(outputs.z[iout], params.k_for_GM);

	/* sets counters to zero */
	for (i = 0; i < mf.NBIN; i++)
	{
		mf.ninbin_local[i] = 0;
		mf.massinbin_local[i] = 0.0;
		mf.ninbin[i] = 0;
		mf.massinbin[i] = 0.0;
	}

	/* Constructs the histograms.  Under FRAG_OMP this rank owns FRAG_NSUB
	   sub-boxes and its local histogram is the sum over all of them, so that
	   the single MPI_Reduce below adds up exactly the halos that R*T ranks
	   would have reduced.  The integer histogram is therefore identical
	   however the box is decomposed; the double one is NOT, because summing T
	   arenas here and then reducing over R ranks associates the additions
	   differently from a reduction over R*T ranks.  That is M2 in the audit:
	   it moves only the three columns of mf.out that pass through
	   massinbin[], and leaves the halo counts exact.

	   NOT parallel over the sub-boxes, although the loop has exactly the
	   shape of the one write_catalog() now threads.  Two reasons, and the
	   first is enough: massinbin_local is a double accumulation, and an
	   OpenMP reduction adds the partials in an unspecified order, so the same
	   binary on the same input could print different last bits from one run
	   to the next -- a worse property than the deterministic decomposition
	   dependence that M2 documents.  The second is that it would buy little:
	   this pass is a histogram with no cosmology in it, while fill_mycat()
	   reaches GrowingMode(), q2x() and vel() for every halo, and the
	   measurement says the T-proportional cost of the window is there. */
	for (int isub = 0; isub < FRAG_NSUB; isub++)
	{
		FRAG_BIND(isub);

		for (i = FILAMENT + 1; i <= ngroups; i++)
			if (groups[i].point >= 0 && groups[i].good && groups[i].Mass >= params.MinHaloMass)
			{
				amass = groups[i].Mass * params.ParticleMass;
				ibin = (int)((log10(amass) - mf.mmin) / DELTAM);
				if (ibin < 0 || ibin >= mf.NBIN)
					continue;
				mf.ninbin_local[ibin]++;
				mf.massinbin_local[ibin] += amass;
			}
	}

	/* sums counters over all tasks */
	MPI_Reduce(mf.ninbin_local, mf.ninbin, mf.NBIN, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
	MPI_Reduce(mf.massinbin_local, mf.massinbin, mf.NBIN, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

	/* Writes result */
	if (!ThisTask)
	{
		sprintf(filename, "pinocchio.%6.4f.%s.mf.out", outputs.z[iout], params.RunFlag);
		printf("[%s] Writing mass function into file  %s\n", fdate(), filename);
		file = fopen(filename, "w");

		fprintf(file, "# Mass function for redshift %f\n", outputs.z[iout]);
		if (params.OutputInH100)
		{
			strcpy(lab1, "/h");
			strcpy(lab2, "h^4");
		}
		else
		{
			strcpy(lab1, "");
			strcpy(lab2, "");
		}

		fprintf(file, "# 1) mass (Msun%s)\n", lab1);
		fprintf(file, "# 2) n(m) (Mpc^-3 Msun^-1 %s)\n", lab2);
		fprintf(file, "# 3) upper +1-sigma limit for n(m) (Mpc^-3 Msun^-1 %s)\n", lab2);
		fprintf(file, "# 4) lower -1-sigma limit for n(m) (Mpc^-3 Msun^-1 %s)\n", lab2);
		fprintf(file, "# 5) number of halos in the bin\n");
		switch (params.AnalyticMassFunction)
		{
		case 0:
			fprintf(file, "# 6) analytical n(m) from Press & Schechter 1974\n");
			break;
		case 1:
			fprintf(file, "# 6) analytical n(m) from Sheth & Tormen 2001\n");
			break;
		case 2:
			fprintf(file, "# 6) analytical n(m) from Jenkins et al. 2001\n");
			break;
		case 3:
			fprintf(file, "# 6) analytical n(m) from Warren et al. 2006\n");
			break;
		case 4:
			fprintf(file, "# 6) analytical n(m) from Reed et al. 2007\n");
			break;
		case 5:
			fprintf(file, "# 6) analytical n(m) from Crocce et al. 2010\n");
			break;
		case 6:
			fprintf(file, "# 6) analytical n(m) from Tinker et al. 2010\n");
			break;
		case 7:
			fprintf(file, "# 6) analytical n(m) from Courtin et al. 2010\n");
			break;
		case 8:
			fprintf(file, "# 6) analytical n(m) from Angulo et al. 2012\n");
			break;
		case 9:
			fprintf(file, "# 6) analytical n(m) from Watson et al. 2013\n");
			break;
		case 10:
			fprintf(file, "# 6) analytical n(m) from Crocce et al. 2010, universal\n");
			break;
		default:
			break;
		}
		fprintf(file, "#\n");

		for (i = 0; i < mf.NBIN; i++)
		{
			x = mf.mmin + (i + 0.5) * DELTAM;
			m = pow(10., x);
			dm = params.ParticleMass *
				 (double)((int)(pow(10., mf.mmin + (i + 1) * DELTAM) / params.ParticleMass) -
						  (int)(pow(10., mf.mmin + i * DELTAM) / params.ParticleMass));
			if (dm > 0.0)
			{
				a = (double)mf.ninbin[i] / mf.vol / dm;
				a1 = ((double)mf.ninbin[i] + sqrt((double)mf.ninbin[i])) / mf.vol / dm;
				a2 = ((double)mf.ninbin[i] - sqrt((double)mf.ninbin[i])) / mf.vol / dm;
			}
			else
				a = a1 = a2 = 0.0;

			if (mf.ninbin[i] > 1)
				mx = mf.massinbin[i] / (double)mf.ninbin[i];
			else
				mx = m;
			a3 = AnalyticMassFunction(mx, outputs.z[iout]);

			r = SizeForMass(mx);
			massvar = MassVariance(r) * D * D;
			sigma = sqrt(massvar);
			ni = 1.686 / sigma;

			fprintf(file,
					" %15.8g %15.8g %15.8g %15.8g   %10d  %15.8g    %15.8g\n",
					mx * mf.hfactor,
					a / mf.hfactor4,
					a1 / mf.hfactor4,
					a2 / mf.hfactor4,
					mf.ninbin[i],
					a3 / mf.hfactor4,
					ni);
		}
		fclose(file);
	}

	// LEVARE
	/*   if (iout==1) */
	/*     { */
	/*       FILE *ff=fopen("mydump","w"); */
	/*       for (int u=0; u<subbox.Nstored; u++) */
	/* #ifdef RECOMPUTE_DISPLACEMENTS */
	/* 	fprintf(ff," %d %d %d   %f %f %f\n", */
	/* 		u,frag_pos[u],sorted_pos[u],frag[u].Fmax,frag[u].Vel[0],frag[u].Vel_prev[0]); */
	/* #else */
	/* 	fprintf(ff," %d %d %d   %f %f %f\n", */
	/* 		u,frag_pos[u],sorted_pos[u],frag[u].Fmax,frag[u].Vel[0],0.0); */
	/* #endif	 */
	/*       fclose(ff); */
	/*     } */

	/* Bye! */
	return 0;
}

/*
   GENERAL COMMUNICATION SCHEME

   The code wants to write a catalog splitted in params.NumFiles
   Each file will be written by this number of tasks
	  NTasksPerFile=NTasks/params.NumFiles;

   Task ThisTask will write on file
	  ThisFile=ThisTask/NTasksPerFile;

   Among the tasks that access the file, one task will collect information
   and write it on the file. This is:
	  collector=ThisFile*NTasksPerFile;

   1: initialization of whatever

   2: each task constructs its own catalog (whatever it is)

   3: collector task opens the file and writes the header

   4: collector task writes the catalog on the file

   5: loop on all other tasks that write on the same file

	 5a: the task sends its catalog to collector task
	 5b: collector task receives the catalog

	 5c: collector task writes the catalog on the file

   6: collector task closes the file

*/

/* Fills the catalog of the sub-box that is currently bound into mycat and
   returns the number of halos it holds.

   Split out of write_catalog() because under FRAG_OMP it is called once per
   sub-box of this rank: every sub-box is a virtual task and contributes its
   own block to the file, exactly as a rank of an (R*T) x 1 run does. */
static int fill_mycat(int iout, double hfactor, double *GGrid, catalog_data *mycat)
{
	int i, j, igood;
	double SGrid[3];
	pos_data obj1;

	/* The origin of the sub-box belongs to the bound arena, so it has to be
	   read here and not once for the whole rank. */
	SGrid[0] = (double)subbox.stabl[_x_];
	SGrid[1] = (double)subbox.stabl[_y_];
	SGrid[2] = (double)subbox.stabl[_z_];

	for (i = FILAMENT + 1, igood = 0; i <= ngroups; i++)
		if (groups[i].point >= 0 && groups[i].good &&
			groups[i].Mass >= params.MinHaloMass)
		{
			set_obj(i, outputs.F[iout], &obj1);
			set_obj_vel(i, outputs.F[iout], &obj1);
			mycat[igood].name = groups[i].name;
#ifndef LIGHT_OUTPUT
			mycat[igood].n = groups[i].Mass;
#endif
			mycat[igood].M = groups[i].Mass * params.ParticleMass * hfactor;
			for (j = 0; j < 3; j++)
			{
				/* q and x are in sub-box coordinates, they are transformed
				   to global box coordinates (forcing PBCs) */
				mycat[igood].q[j] = groups[i].Pos[j] + SGrid[j];
				if (mycat[igood].q[j] < 0)
					mycat[igood].q[j] += GGrid[j];
				if (mycat[igood].q[j] >= GGrid[j])
					mycat[igood].q[j] -= GGrid[j];
				mycat[igood].q[j] *= params.InterPartDist * hfactor;

				/* displacement is done up to ORDER_FOR_CATALOG */
				mycat[igood].x[j] = q2x(j, &obj1, subbox.pbc[j], (double)subbox.Lgwbl[j], ORDER_FOR_CATALOG) + SGrid[j];
				if (mycat[igood].x[j] < 0)
					mycat[igood].x[j] += GGrid[j];
				if (mycat[igood].x[j] >= GGrid[j])
					mycat[igood].x[j] -= GGrid[j];
				mycat[igood].x[j] *= params.InterPartDist * hfactor;
				mycat[igood].v[j] = vel(j, &obj1);
			}
			igood++;
		}

	return igood;
}

/* How many halos the bound sub-box will contribute. */
static int count_mycat(void)
{
	int i, ngood;

	for (i = FILAMENT + 1, ngood = 0; i <= ngroups; i++)
		if (groups[i].point >= 0 && groups[i].good &&
			groups[i].Mass >= params.MinHaloMass)
			ngood++;

	return ngood;
}

/* Emits the block of one virtual task: the count record and, when the count is
   not zero, the records themselves.  The collector calls it both for its own
   sub-boxes and for every block it receives, so the two copies of this code
   that used to sit in write_catalog() can no longer drift apart. */
static void write_catalog_block(FILE *file, catalog_data *mycat, int ngood)
{
	int igood, idummy;

	if (params.CatalogInAscii)
	{
		for (igood = 0; igood < ngood; igood++)
#ifndef LIGHT_OUTPUT
			fprintf(file, " %12Lu %13.6e %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %12d\n",
#else
			fprintf(file, " %12Lu %13.6e %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f\n",
#endif
					mycat[igood].name,
					mycat[igood].M,
					mycat[igood].q[0], mycat[igood].q[1], mycat[igood].q[2],
					mycat[igood].x[0], mycat[igood].x[1], mycat[igood].x[2],
					mycat[igood].v[0], mycat[igood].v[1], mycat[igood].v[2]
#ifndef LIGHT_OUTPUT
					,
					mycat[igood].n
#endif
			);

		return;
	}

	idummy = sizeof(int);
	fwrite(&idummy, sizeof(int), 1, file);
	fwrite(&ngood, sizeof(int), 1, file);
	fwrite(&idummy, sizeof(int), 1, file);

	if (ngood)
	{
		idummy = ngood * sizeof(catalog_data);
		fwrite(&idummy, sizeof(int), 1, file);
		for (igood = 0; igood < ngood; igood++)
			fwrite(mycat + igood, sizeof(catalog_data), 1, file);
		fwrite(&idummy, sizeof(int), 1, file);
	}
}

int write_catalog(int iout)
{
	/* Writes the group catalogues */

	int ngood, nhalos;
	double hfactor, GGrid[3];
	char filename[LBLENGTH], labh[3];
	int NTasksPerFile, NRanksPerFile, collector, itask, next, ThisFile;
	catalog_data *mycat;
	FILE *file = NULL;
	MPI_Status status;
	int idummy;

	/* ordering of coordinates to accomodate for rotation caused by fft ordering */

	if (params.DoNotWriteCatalogs)
	{
		if (!ThisTask)
			printf("Halo catalog at z=%f will not be written\n", outputs.z[iout]);
		return 0;
	}

	GGrid[0] = (double)MyGrids[0].GSglobal[_x_];
	GGrid[1] = (double)MyGrids[0].GSglobal[_y_];
	GGrid[2] = (double)MyGrids[0].GSglobal[_z_];

	/* VIRTUAL TASKS.  The file is a sequence of blocks, one per contributing
	   task, and under FRAG_OMP the contributing unit is the SUB-BOX, not the
	   rank: a rank owns FRAG_NSUB of them and emits FRAG_NSUB consecutive
	   blocks, in the order of the global sub-box index ThisTask*T+t.  That is
	   what makes this file identical to the one written by R*T ranks with one
	   sub-box each, and it is the contract M1 of the audit: the count in the
	   header is the number of VIRTUAL tasks per file.

	   The arithmetic on the RANKS below is left exactly as it was, and it can
	   be: NumFiles is forced to be a divisor of NTasks (initialization.c), so
	   every file owns a whole number of ranks and the sub-boxes of one rank
	   never straddle two files -- which would otherwise mean sending the
	   blocks of a single rank to two different collectors.  The check below
	   states that precondition instead of assuming it in silence. */
	if (NTasks % params.NumFiles)
	{
		if (!ThisTask)
		{
			printf("ERROR: NumFiles=%d does not divide NTasks=%d, so the sub-boxes of a\n",
				   params.NumFiles, NTasks);
			printf("       rank would straddle two catalog files.  This is not supposed to\n");
			printf("       be reachable: initialization.c fixes NumFiles to a divisor.\n");
			fflush(stdout);
		}
		return 1;
	}

	NRanksPerFile = NTasks / params.NumFiles;
	NTasksPerFile = NRanksPerFile * FRAG_NSUB;
	ThisFile = ThisTask / NRanksPerFile;
	collector = ThisFile * NRanksPerFile;

	/* output in H100 or in Htrue */
	if (params.OutputInH100)
		hfactor = params.Hubble100;
	else
		hfactor = 1.0;

	/* ------------------------------------------------------------------
	   THE TWO PASSES OVER THE GROUPS, ONE THREAD PER SUB-BOX.

	   Composing a block is the expensive half of writing a catalog, and it
	   was serial over the sub-boxes: with R*T fixed, a rank owning T
	   sub-boxes walked its groups T times in a row, while the bytes written,
	   the writer and the number of blocks stayed the same in every
	   configuration (with NumFiles=1 the writer is task 0 alone, and every
	   log says so, twenty times, at (32,1) as at (4,8)).

	   The evidence, and its limit.  cputime.io is task 0's own clock over a
	   window holding three serial loops over the sub-boxes -- count_mycat()
	   here, fill_mycat() here, and the histogram in compute_mf() -- plus a
	   barrier and the writes.  On gen10 at 320^3, 20 outputs, it costs 37.6
	   / 62.2 / 103.6 / 170.9 ms per output at T = 1 / 2 / 4 / 8, which a
	   least-squares a + b*T fits with a = 23 ms and b = 19 ms, residuals
	   under 5 ms.  Linear in T is what three serial per-sub-box passes
	   predict, and the bytes rule the disc out; but b is the three passes
	   TOGETHER, and nobody has timed them apart.  This patch threads the
	   first two and leaves compute_mf() serial on purpose (see the note
	   there), so the next round's number is the split.  The baseline moves
	   too: (32,1) measured 0.65, 0.75 and 0.89 s over three rounds.

	   In pure MPI all of this is parallel for free, because a sub-box IS a
	   process; here it has to be said.

	   What is parallel is only the composition, which touches nothing but
	   the bound arena (groups, ngroups, subbox, and the arena's own
	   wheretoplace_mycat buffer) plus read-only globals.  Everything that
	   follows -- the writes on the collector, the MPI_Send on the others --
	   stays serial and in sub-box order, because the file must remain a
	   sequence of blocks in global sub-box order (contract M1) and because
	   MPI_THREAD_FUNNELED does not let a worker thread call MPI at all.

	   Each thread takes its own set of GSL interpolation accelerators:
	   fill_mycat() reaches GrowingMode() through set_obj()/set_weight(), and
	   those accelerators are a mutable cache (cosmo.c, step 6b).  That is the
	   only shared mutable state on this path: set_obj() is already called
	   from the threaded walk (build_groups.c:1966 and :2052, inside the
	   parallel region of fragment.c), and q2x(), vel() and set_obj_vel()
	   hold no statics -- they read their argument, subbox and params.
	   ------------------------------------------------------------------ */

	/* Pass one: every sub-box checks that its block fits in its own buffer
	   BEFORE any message is sent.  Checking here rather than next to the fill
	   is what preserves the original property that no rank can bail out while
	   the collector is already waiting in MPI_Recv.  count_mycat() calls no
	   cosmology, so this pass needs no accelerators.  A return out of a
	   parallel region is illegal, hence the counter. */
	double t_comp = MPI_Wtime();
	int cerr = 0;
#pragma omp parallel for num_threads(NFragThreads) schedule(static, 1) \
    reduction(+ : cerr) if (FRAG_WALK_PARALLEL)
	for (int isub = 0; isub < FRAG_NSUB; isub++)
	{
		FRAG_BIND(isub);
		if (count_mycat() * sizeof(catalog_data) > subbox.PredNpeaks * sizeof(histories_data))
			cerr++;
		FRAG_SAVE(isub);
	}
	FRAG_BIND(0);

	if (cerr)
	{
		printf("ERROR on task %d: surprisingly, memory reserved to mycat is insufficient in write_catalog (%d sub-box%s)\n",
			   ThisTask, cerr, (cerr == 1 ? "" : "es"));
		fflush(stdout);
		return 1;
	}

	/* Pass two: compose the blocks.  Done here, before the collector/sender
	   split, because both sides need them: the collector writes its own and
	   the others send theirs, and in either case the block of sub-box t lives
	   in arena t's buffer, exactly as it did when the fill was inline. */
	int ngood_sub[FRAG_NSUB];
	int ferr = 0;
#pragma omp parallel num_threads(NFragThreads) reduction(+ : ferr) \
    if (FRAG_WALK_PARALLEL)
	{
		ferr += cosmo_accel_thread_begin();

#pragma omp for schedule(static, 1)
		for (int isub = 0; isub < FRAG_NSUB; isub++)
		{
			FRAG_BIND(isub);
			ngood_sub[isub] = fill_mycat(iout, hfactor, GGrid,
										 (catalog_data *)wheretoplace_mycat);
			FRAG_SAVE(isub);
		}

		cosmo_accel_thread_end();
	} /* omp parallel */
	FRAG_BIND(0);

	if (ferr)
	{
		printf("ERROR on task %d: could not give every thread its own GSL accelerators in write_catalog\n", ThisTask);
		fflush(stdout);
		return 1;
	}

	/* The two passes, timed.  Without this line their cost can only be
	   inferred from the slope of cputime.io against T, which is three serial
	   loops lumped together; with it, the next run says what the composition
	   costs and what is left is the barrier, the writes and compute_mf().
	   No timestamp and the value in the third field, like the other
	   [FRAG_OMP] lines, so the same awk sums them. */
	t_comp = MPI_Wtime() - t_comp;
	if (!ThisTask)
		printf("[FRAG_OMP] catalog: %10.3f s wall-clock over the %d sub-box(es)\n",
			   t_comp, FRAG_NSUB);

	nhalos = 0;

	/* The collector task opens the file, writes the header, and then writes
	   its own sub-boxes: they are the first blocks of the file. */
	if (ThisTask == collector)
	{
		if (params.NumFiles > 1)
			sprintf(filename, "pinocchio.%6.4f.%s.catalog.out.%d",
					outputs.z[iout], params.RunFlag, ThisFile);
		else
			sprintf(filename, "pinocchio.%6.4f.%s.catalog.out",
					outputs.z[iout], params.RunFlag);

		if (!ThisTask)
			printf("[%s] Opening file %s\n", fdate(), filename);

		file = fopen(filename, "w");

		if (params.CatalogInAscii)
		{
			fprintf(file, "# Group catalog for redshift %f and minimal mass of %d particle%s\n",
					outputs.z[iout], params.MinHaloMass, (params.MinHaloMass == 1 ? "" : "s"));

			if (params.OutputInH100)
				strcpy(labh, "/h");
			else
				strcpy(labh, "");

			fprintf(file, "#    1) group ID\n");
			fprintf(file, "#    2) group mass (Msun%s)\n", labh);
			fprintf(file, "# 3- 5) initial position (Mpc%s)\n", labh);
			fprintf(file, "# 6- 8) final position (Mpc%s)\n", labh);
			fprintf(file, "# 9-11) velocity (km/s)\n");
#ifndef LIGHT_OUTPUT
			fprintf(file, "#   12) number of particles\n");
#endif
			fprintf(file, "#\n");
		}
		else
		{
			idummy = 2 * sizeof(int);
			fwrite(&idummy, sizeof(int), 1, file);
			fwrite(&NTasksPerFile, sizeof(int), 1, file);
			idummy = sizeof(catalog_data);
			fwrite(&idummy, sizeof(int), 1, file);
			idummy = 2 * sizeof(int);
			fwrite(&idummy, sizeof(int), 1, file);
		}

		for (int isub = 0; isub < FRAG_NSUB; isub++)
		{
			FRAG_BIND(isub);
			mycat = (catalog_data *)wheretoplace_mycat;
			ngood = ngood_sub[isub];
			write_catalog_block(file, mycat, ngood);
			nhalos += ngood;
		}
	}

	/* loop on other tasks that must give data to collector

	   itask sends the number of good groups, collector receives it
	   then itask sends the groups to collector (and deallocates mycat)
	   while collector (allocates mycat and) receives the groups;
	   finally collector writes mycat on the file

	   Under FRAG_OMP each rank of the file sends its FRAG_NSUB blocks in
	   sub-box order, and the collector writes them in the order they arrive:
	   messages between two given ranks are delivered in order, so the file
	   ends up in global sub-box order.
	*/
	for (next = 1; next < NRanksPerFile; next++)
	{
		itask = collector + next;

		if (ThisTask == collector)
		{
			/* An incoming block lands in the buffer of sub-box 0, whose own
			   block is already on disc.  Every arena reserves the same space,
			   so it is large enough for any sender's block. */
			FRAG_BIND(0);
			mycat = (catalog_data *)wheretoplace_mycat;

			for (int isub = 0; isub < FRAG_NSUB; isub++)
			{
				ngood = 0;
				MPI_Recv(&ngood, 1, MPI_INT, itask, 0, MPI_COMM_WORLD, &status);

				if (ngood)
					MPI_Recv(mycat, ngood * sizeof(catalog_data), MPI_CHAR, itask, 0, MPI_COMM_WORLD, &status);

				write_catalog_block(file, mycat, ngood);
				nhalos += ngood;
			}
		}
		else if (ThisTask == itask)
		{
			for (int isub = 0; isub < FRAG_NSUB; isub++)
			{
				FRAG_BIND(isub);
				mycat = (catalog_data *)wheretoplace_mycat;
				ngood = ngood_sub[isub];

				MPI_Send(&ngood, 1, MPI_INT, collector, 0, MPI_COMM_WORLD);
				if (ngood)
					MPI_Send(mycat, ngood * sizeof(catalog_data), MPI_CHAR, collector, 0, MPI_COMM_WORLD);
			}
		}
	}
	/* end of loop on tasks */
	if (ThisTask == collector)
	{
		fclose(file);
		printf("[%s] Task %d has written %d halos on file %s\n", fdate(), ThisTask, nhalos, filename);
		fflush(stdout);
	}

	return 0;
}

#ifdef PLC
int write_PLC(int flag)
{
	/* Writes the plc catalogues */

	int i, nhalos, nstored;
	double hfactor, rhor, theta, phi, v_los;
	char filename[LBLENGTH], labh[3];
	int NTasksPerFile, collector, itask, next, ThisFile;
	FILE *file;
	MPI_Status status;
	static int FirstCall = 1;
	plc_write_data writethis;
	int idummy;

	if (params.DoNotWriteCatalogs)
	{
		if (!ThisTask && FirstCall)
			printf("PLC catalog will not be written\n");
		return 0;
	}

	NTasksPerFile = NTasks / params.NumFiles;
	ThisFile = ThisTask / NTasksPerFile;
	collector = ThisFile * NTasksPerFile;

	/* output in H100 or in Htrue */
	if (params.OutputInH100)
		hfactor = params.Hubble100;
	else
		hfactor = 1.0;
	nhalos = 0;

	/* The collector task opens the file and writes its catalogue */
	if (ThisTask == collector)
	{
		if (params.NumFiles > 1)
			sprintf(filename, "pinocchio.%s.plc.out.%d", params.RunFlag, ThisFile);
		else
			sprintf(filename, "pinocchio.%s.plc.out", params.RunFlag);

		if (!ThisTask)
		{
			if (FirstCall)
				printf("[%s] Opening file %s\n", fdate(), filename);
			else
				printf("[%s] Updating file %s\n", fdate(), filename);
		}

		if (FirstCall)
			file = fopen(filename, "w");
		else
			file = fopen(filename, "a");

		if (params.CatalogInAscii)
		{
			if (FirstCall)
			{
				fprintf(file, "# Group catalog on the Past Light Cone for a minimal mass of %d particle%s\n",
						params.MinHaloMass, (params.MinHaloMass == 1 ? "" : "s"));

				if (params.OutputInH100)
					strcpy(labh, "/h");
				else
					strcpy(labh, "");

#ifndef LIGHT_OUTPUT
				fprintf(file, "#    1) group ID\n");
				fprintf(file, "#    2) true redshift\n");
				fprintf(file, "#  3-5) comoving position (Mpc%s)\n", labh);
				fprintf(file, "#  6-8) velocity (km/s)\n");
				fprintf(file, "#    9) group mass (Msun%s)\n", labh);
				fprintf(file, "#   10) theta (degree)\n");
				fprintf(file, "#   11) phi (degree)\n");
				fprintf(file, "#   12) peculiar velocity along the line-of-sight (km/s)\n");
				fprintf(file, "#   13) observed redshift\n");
#else
				fprintf(file, "#    1) group ID\n");
				fprintf(file, "#    2) true redshift\n");
				fprintf(file, "#    3) group mass (Msun%s)\n", labh);
				fprintf(file, "#    4) theta (degree)\n");
				fprintf(file, "#    5) phi (degree)\n");
				fprintf(file, "#    6) observed redshift\n");
#endif
				fprintf(file, "#\n");
			}

			for (i = 0; i < plc.Nstored; i++)
			{
				coord_transformation_cartesian_polar(plcgroups[i].x, &rhor, &theta, &phi);
				writethis.name = plcgroups[i].name;
				writethis.red = plcgroups[i].z;
				writethis.Mass = plcgroups[i].Mass * params.ParticleMass * hfactor;
				writethis.theta = theta;
				writethis.phi = phi;
				v_los = (plcgroups[i].x[0] * plcgroups[i].v[0] +
						 plcgroups[i].x[1] * plcgroups[i].v[1] +
						 plcgroups[i].x[2] * plcgroups[i].v[2]) /
						rhor;
				writethis.obsz = plcgroups[i].z + v_los / SPEEDOFLIGHT * (1.0 + plcgroups[i].z);
#ifndef LIGHT_OUTPUT
				writethis.vx = plcgroups[i].v[0];
				writethis.vy = plcgroups[i].v[1];
				writethis.vz = plcgroups[i].v[2];
				writethis.x = plcgroups[i].x[0] * hfactor;
				writethis.y = plcgroups[i].x[1] * hfactor;
				writethis.z = plcgroups[i].x[2] * hfactor;
				writethis.v_los = v_los;
#endif

#ifdef LIGHT_OUTPUT
				fprintf(file, " %12Lu %16.6f %15.8e %16.6f %16.6f %16.6f\n",
						writethis.name,
						writethis.red,
						writethis.Mass,
						writethis.theta,
						writethis.phi,
						writethis.obsz);
#else
				fprintf(file, " %12Lu %16.6f %16.6f %16.6f %16.6f %16.6f %16.6f %16.6f %15.8e %16.6f %16.6f %16.6f %16.6f\n",
						writethis.name,
						writethis.red,
						writethis.x, writethis.y, writethis.z,
						writethis.vx, writethis.vy, writethis.vz,
						writethis.Mass,
						writethis.theta,
						writethis.phi,
						writethis.v_los,
						writethis.obsz);
#endif
				nhalos++;
			}
		}
		else
		{

			if (FirstCall)
			{
				idummy = sizeof(int);
				fwrite(&idummy, sizeof(int), 1, file);
				idummy = sizeof(plc_write_data);
				fwrite(&idummy, sizeof(int), 1, file);
				idummy = sizeof(int);
				fwrite(&idummy, sizeof(int), 1, file);
			}

			/* Safe guard: skips when no data is there to be written */
			if (plc.Nstored > 0)
			{
				idummy = sizeof(int);
				fwrite(&idummy, sizeof(int), 1, file);
				fwrite(&plc.Nstored, sizeof(int), 1, file);
				fwrite(&idummy, sizeof(int), 1, file);

				idummy = plc.Nstored * sizeof(plc_write_data);
				fwrite(&idummy, sizeof(int), 1, file);

				for (i = 0; i < plc.Nstored; i++)
				{
					coord_transformation_cartesian_polar(plcgroups[i].x, &rhor, &theta, &phi);
					writethis.name = plcgroups[i].name;
					writethis.red = plcgroups[i].z;
					writethis.Mass = plcgroups[i].Mass * params.ParticleMass * hfactor;
					writethis.theta = theta;
					writethis.phi = phi;
					v_los = (plcgroups[i].x[0] * plcgroups[i].v[0] +
							 plcgroups[i].x[1] * plcgroups[i].v[1] +
							 plcgroups[i].x[2] * plcgroups[i].v[2]) /
							rhor;
					writethis.obsz = plcgroups[i].z + v_los / SPEEDOFLIGHT * (1.0 + plcgroups[i].z);
#ifndef LIGHT_OUTPUT
					writethis.vx = plcgroups[i].v[0];
					writethis.vy = plcgroups[i].v[1];
					writethis.vz = plcgroups[i].v[2];
					writethis.x = plcgroups[i].x[0] * hfactor;
					writethis.y = plcgroups[i].x[1] * hfactor;
					writethis.z = plcgroups[i].x[2] * hfactor;
					writethis.v_los = v_los;
#endif

					idummy = sizeof(plc_write_data);
					fwrite(&writethis, sizeof(plc_write_data), 1, file);
					nhalos++;
				}
				idummy = plc.Nstored * sizeof(plc_write_data);
				fwrite(&idummy, sizeof(int), 1, file);
			}
			else
			{
				printf("[%s] WARNING: Task %d has found no data to write in the PLC for this step. Safely skipped.\n", fdate(), ThisTask);
			}
		}
	}

	/* loop on other tasks that collect data on collector

	   itask sends the number of good groups, collector receives it
	   then itask sends the groups to collector (and deallocates mycat)
	   while collector (allocates mycat and) receives the groups;
	   finally collector writes mycat on the file
	*/
	for (next = 1; next < NTasksPerFile; next++)
	{
		itask = collector + next;

		if (ThisTask == collector)
		{
			nstored = 0;
			MPI_Recv(&nstored, 1, MPI_INT, itask, 0, MPI_COMM_WORLD, &status);

			if (nstored)
			{

				MPI_Recv(plcgroups, nstored * sizeof(plcgroup_data), MPI_CHAR, itask, 0, MPI_COMM_WORLD, &status);

				if (params.CatalogInAscii)
				{
					for (i = 0; i < nstored; i++)
					{
						coord_transformation_cartesian_polar(plcgroups[i].x, &rhor, &theta, &phi);
						writethis.name = plcgroups[i].name;
						writethis.red = plcgroups[i].z;
						writethis.Mass = plcgroups[i].Mass * params.ParticleMass * hfactor;
						writethis.theta = theta;
						writethis.phi = phi;
						v_los = (plcgroups[i].x[0] * plcgroups[i].v[0] +
								 plcgroups[i].x[1] * plcgroups[i].v[1] +
								 plcgroups[i].x[2] * plcgroups[i].v[2]) /
								rhor;
						writethis.obsz = plcgroups[i].z + v_los / SPEEDOFLIGHT * (1.0 + plcgroups[i].z);
#ifndef LIGHT_OUTPUT
						writethis.vx = plcgroups[i].v[0];
						writethis.vy = plcgroups[i].v[1];
						writethis.vz = plcgroups[i].v[2];
						writethis.x = plcgroups[i].x[0] * hfactor;
						writethis.y = plcgroups[i].x[1] * hfactor;
						writethis.z = plcgroups[i].x[2] * hfactor;
						writethis.v_los = v_los;
#endif

#ifdef LIGHT_OUTPUT
						fprintf(file, " %12Lu %16.6f %15.8e %16.6f %16.6f %16.6f\n",
								writethis.name,
								writethis.red,
								writethis.Mass,
								writethis.theta,
								writethis.phi,
								writethis.obsz);
#else
						fprintf(file, " %12Lu %16.6f %16.6f %16.6f %16.6f %16.6f %16.6f %16.6f %15.8e %16.6f %16.6f %16.6f %16.6f\n",
								writethis.name,
								writethis.red,
								writethis.x, writethis.y, writethis.z,
								writethis.vx, writethis.vy, writethis.vz,
								writethis.Mass,
								writethis.theta,
								writethis.phi,
								writethis.v_los,
								writethis.obsz);
#endif
						nhalos++;
					}
				}
				else
				{
					idummy = sizeof(int);
					fwrite(&idummy, sizeof(int), 1, file);
					fwrite(&nstored, sizeof(int), 1, file);
					fwrite(&idummy, sizeof(int), 1, file);

					idummy = nstored * sizeof(plc_write_data);
					fwrite(&idummy, sizeof(int), 1, file);
					for (i = 0; i < nstored; i++)
					{
						coord_transformation_cartesian_polar(plcgroups[i].x, &rhor, &theta, &phi);
						writethis.name = plcgroups[i].name;
						writethis.red = plcgroups[i].z;
						writethis.Mass = plcgroups[i].Mass * params.ParticleMass * hfactor;
						writethis.theta = theta;
						writethis.phi = phi;
						v_los = (plcgroups[i].x[0] * plcgroups[i].v[0] +
								 plcgroups[i].x[1] * plcgroups[i].v[1] +
								 plcgroups[i].x[2] * plcgroups[i].v[2]) /
								rhor;
						writethis.obsz = plcgroups[i].z + v_los / SPEEDOFLIGHT * (1.0 + plcgroups[i].z);
#ifndef LIGHT_OUTPUT
						writethis.vx = plcgroups[i].v[0];
						writethis.vy = plcgroups[i].v[1];
						writethis.vz = plcgroups[i].v[2];
						writethis.x = plcgroups[i].x[0] * hfactor;
						writethis.y = plcgroups[i].x[1] * hfactor;
						writethis.z = plcgroups[i].x[2] * hfactor;
						writethis.v_los = v_los;
#endif

						fwrite(&writethis, sizeof(plc_write_data), 1, file);

						nhalos++;
					}
					idummy = nstored * sizeof(plc_write_data);
					fwrite(&idummy, sizeof(int), 1, file);
				}
			}
		}
		else if (ThisTask == itask)
		{
			MPI_Send(&plc.Nstored, 1, MPI_INT, collector, 0, MPI_COMM_WORLD);
			if (plc.Nstored)
			{
				MPI_Send(plcgroups, plc.Nstored * sizeof(plcgroup_data), MPI_CHAR, collector, 0, MPI_COMM_WORLD);
			}
		}
	}
	/* end of loop on tasks */
	if (ThisTask == collector)
	{
		fclose(file);
		printf("[%s] Task %d has written %d halos on file %s\n", fdate(), ThisTask, nhalos, filename);
		fflush(stdout);
	}

	FirstCall = 0;

	/* writes the n(z) at the last call */
	if (flag)
	{
		/* Guard against invalid or inconsistent bin counts, and synchronize them across ranks */
		int nzbins_local = plc.nzbins;
		if (nzbins_local < 0)
		{
			fprintf(stderr, "[Task %d] ERROR: plc.nzbins is negative (%d) in write_halos.\n", ThisTask, nzbins_local);
			fflush(stderr);
			MPI_Abort(MPI_COMM_WORLD, 99);
		}
		int nz_min = 0, nz_max = 0;
		MPI_Allreduce(&nzbins_local, &nz_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		MPI_Allreduce(&nzbins_local, &nz_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		if (nz_min != nz_max)
		{
			fprintf(stderr, "[Task %d] ERROR: Inconsistent plc.nzbins across ranks (min=%d, max=%d). Aborting to avoid MPI_Reduce mismatch.\n", ThisTask, nz_min, nz_max);
			fflush(stderr);
			MPI_Abort(MPI_COMM_WORLD, 99);
		}
		int nzbins = nz_min; /* synchronized count for all ranks */
		double *totnz = (nzbins > 0) ? (double *)calloc(nzbins, sizeof(double)) : NULL;

		/* Only perform reduction if there is at least one bin */
		if (nzbins > 0)
			MPI_Reduce(plc.nz, totnz, nzbins, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
		else
			MPI_Reduce(NULL, NULL, 0, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

		/* Task 0 writes the file */
		if (!ThisTask)
		{
			double tot = 0;
			for (int ibin = 0; ibin < nzbins; ibin++)
				tot += totnz[ibin];
			printf("[%s] total number of halos in the PLC: %g\n", fdate(), tot);

			sprintf(filename, "pinocchio.%s.nz.out", params.RunFlag);
			printf("[%s] Opening file %s\n", fdate(), filename);
			file = fopen(filename, "w");
			fprintf(file, "# 1) lower z for bin\n");
			fprintf(file, "# 2) upper z for bin\n");
			fprintf(file, "# 3) number of objects in bin\n");
			fprintf(file, "# 4) number per square degree\n");
			fprintf(file, "# 5) prediction for number of objects in bin\n");
			fprintf(file, "#\n");

			double skyarea = (1 - cos((params.PLCAperture > 90. ? 90. : params.PLCAperture) / 180. * PI)) * 2. * PI * pow(180. / PI, 2.);
			for (int ibin = 0; ibin < nzbins; ibin++)
			{
				double zlow = params.LastzForPLC + ibin * plc.delta_z;
				double zhigh = params.LastzForPLC + (ibin + 1) * plc.delta_z;
				if (ibin == nzbins - 1)
					zhigh = params.StartingzForPLC;
				double prediction = compute_Nhalos_in_PLC(zlow, zhigh);
				fprintf(file, "%8.3f %8.3f %12g %8.3f %12g\n",
						zlow, zhigh, totnz[ibin], totnz[ibin] / skyarea, prediction);
			}

			fclose(file);
		}
		if (totnz)
			free(totnz);
	}

	return 0;
}
#endif

/* How many branches the bound sub-box will contribute. */
static int count_histories(void)
{
	int i, nbranch_all;

	for (i = FILAMENT + 1, nbranch_all = 0; i <= ngroups; i++)
		if (groups[groups[i].halo_app].good &&                     /* if the halo belongs to a good group */
			groups[groups[i].halo_app].Mass >= params.MinHaloMass) /* and if its mass is large enough */
			nbranch_all++;

	return nbranch_all;
}

/* Builds the merger-history catalog of the bound sub-box into mycat and
   returns, through ntrees_out, the number of trees it contains.  nbranch_all
   is the count from count_histories().

   Split out of write_histories() because under FRAG_OMP it runs once per
   sub-box of this rank: it writes into the arena's own mycat buffer and
   mutates that arena's groups[] (trackT/trackC), so it must run with the
   sub-box bound. */
static void build_histories(histories_data *mycat, int nbranch_all, int *ntrees_out)
{
	int i, ntrees, nbranch_tree, ibranch, thisbranch, next;

	for (i = 0; i <= ngroups; i++)
		groups[i].trackT = 0;
	for (i = 0; i <= ngroups; i++)
		groups[i].trackC = 0;

	ntrees = 0;

	/* assign the catalog by looping on all the trees */
	if (nbranch_all)
	{
		thisbranch = 0; /* this is the counter of the number of stored halos (branches) */

		/* loop on main halos */
		for (i = FILAMENT + 1, ntrees = 0; i <= ngroups; i++)
			if (groups[i].halo_app == i &&            /* if this is a main halo */
				groups[i].good &&                     /* and if it is a good one */
				groups[i].Mass >= params.MinHaloMass) /* and if its mass is large enough */
			{
				++ntrees;

				/* counts the number of branches in the tree */
				nbranch_tree = 0;
				next = i;
				do
				{
					++nbranch_tree;
					next = groups[next].ll; /* next branch in the tree */
				} while (next != i);

				ibranch = 0; /* this is the counter of branches within the tree, starting from zero
						but zero is assigned to the main halo, whose nick will be nbranch_tree */
				next = i;    /* this is the pointer to the halo in the main catalog */
				/* NB: we start from the main halo */

				do
				{
					/* track vector keeps track of the relation between main catalog and numbering within the single tree */
					groups[thisbranch].trackT = next;
					mycat[thisbranch].nick = groups[next].trackC = (ibranch ? ibranch : nbranch_tree);
					mycat[thisbranch].ll = ++ibranch;
					mycat[thisbranch].mass = groups[next].Mass;
					mycat[thisbranch].name = groups[next].name;
					mycat[thisbranch].mam = groups[next].mass_at_merger;
					mycat[thisbranch].zap = FTOZ(groups[next].t_appear);
					mycat[thisbranch].zpe = FTOZ(groups[next].t_peak);
					mycat[thisbranch].zme = FTOZ(groups[next].t_merge);
					++thisbranch;

					next = groups[next].ll; /* next branch in the tree */
				} /* this loop closes when we get to the original halo, that is stored as the last one */
				while (next != i);

				/* now it fixes all the merged_with fields */
				for (ibranch = thisbranch - nbranch_tree; ibranch < thisbranch; ibranch++)
					if (groups[groups[ibranch].trackT].merged_with > FILAMENT)
						mycat[ibranch].mw = groups[groups[groups[ibranch].trackT].merged_with].trackC;
					else
						mycat[ibranch].mw = -1;
			}
	}

	*ntrees_out = ntrees;
}

/* Emits the block of one virtual task.  The collector calls it for its own
   sub-boxes and for every block it receives; thistree is the running tree
   number of the whole file, used by the ascii format only. */
static void write_histories_block(FILE *file, histories_data *mycat,
								  int ntrees, int nbranch_all, int *thistree)
{
	int itree, ibranch, thisbranch, nbranch_tree, idummy;

	if (!nbranch_all)
		return;

	thisbranch = 0;
	if (params.CatalogInAscii)
	{
		for (itree = 0; itree < ntrees; itree++)
		{
			nbranch_tree = mycat[thisbranch].nick;
			fprintf(file, "#Tree %d, Nbranches=%d\n", (*thistree)++, nbranch_tree);
			for (ibranch = 0; ibranch < nbranch_tree; ibranch++)
			{
				fprintf(file, " %12Ld %6d %6d %6d %9d %9d %9.4f %9.4f %9.4f\n",
						mycat[thisbranch].name,
						mycat[thisbranch].nick,
						mycat[thisbranch].ll,
						mycat[thisbranch].mw,
						mycat[thisbranch].mass,
						mycat[thisbranch].mam,
						mycat[thisbranch].zme,
						mycat[thisbranch].zpe,
						mycat[thisbranch].zap);
				++thisbranch;
			}
		}
	}
	else
	{
#ifndef LIGHT_OUTPUT
		idummy = sizeof(int);
		fwrite(&idummy, sizeof(int), 1, file);
		fwrite(&ntrees, sizeof(int), 1, file);
		fwrite(&idummy, sizeof(int), 1, file);

		idummy = ntrees * sizeof(int);
		fwrite(&idummy, sizeof(int), 1, file);
		for (itree = 0, ibranch = 0; itree < ntrees; itree++)
		{
			fwrite(&mycat[ibranch].nick, sizeof(int), 1, file);
			ibranch += mycat[ibranch].nick;
		}
		fwrite(&idummy, sizeof(int), 1, file);

		idummy = nbranch_all * sizeof(histories_data);
		fwrite(&idummy, sizeof(int), 1, file);
#endif
		for (ibranch = 0; ibranch < nbranch_all; ibranch++)
			fwrite(mycat + ibranch, sizeof(histories_data), 1, file);
#ifndef LIGHT_OUTPUT
		fwrite(&idummy, sizeof(int), 1, file);
#endif

		/*
		for (itree=0; itree<ntrees; itree++)
		  {
			nbranch_tree=mycat[thisbranch].nick;
			idummy=2*sizeof(int);
			fwrite(&idummy,sizeof(int),1,file);
			fwrite(&thistree,sizeof(int),1,file);
			fwrite(&nbranch_tree,sizeof(int),1,file);
			++thistree;
			fwrite(&idummy,sizeof(int),1,file);

			idummy=nbranch_tree*sizeof(histories_data);
			fwrite(&idummy,sizeof(int),1,file);
			for (ibranch=0; ibranch<nbranch_tree; ibranch++)
		  fwrite(mycat+thisbranch++,sizeof(histories_data),1,file);
			idummy=nbranch_tree*sizeof(histories_data);
			fwrite(&idummy,sizeof(int),1,file);
			} */
	}
}

#ifdef ONLYFORFIRSTBHS
int write_histories(int iout)
#else
int write_histories(void)
#endif
{
	/* writes merger histories at the end of the run */

	int commint[2], ntrees, nbranch_all, ntrees_global = 0, nbranch_global = 0, thistree;
	char filename[LBLENGTH];
	int NRanksPerFile, collector, itask, next, ThisFile;
	histories_data *mycat;
	FILE *file = NULL;
	MPI_Status status;
	int idummy;
	int *ntrees_sub, *nbranch_sub;

	if (params.DoNotWriteHistories)
	{
		if (!ThisTask)
			printf("Merger histories will not be written\n");
		return 0;
	}

	/* VIRTUAL TASKS: see the long comment in write_catalog().  Each sub-box is
	   a virtual task and contributes its own block, in global sub-box order.
	   This file has no task count in its header -- the header carries the
	   total number of trees and branches -- so here the sub-boxes only have to
	   add their counts to those totals. */
	if (NTasks % params.NumFiles)
	{
		if (!ThisTask)
		{
			printf("ERROR: NumFiles=%d does not divide NTasks=%d (see write_catalog)\n",
				   params.NumFiles, NTasks);
			fflush(stdout);
		}
		return 1;
	}

	NRanksPerFile = NTasks / params.NumFiles;
	ThisFile = ThisTask / NRanksPerFile;
	collector = ThisFile * NRanksPerFile;

	ntrees_sub = (int *)malloc(FRAG_NSUB * sizeof(int));
	nbranch_sub = (int *)malloc(FRAG_NSUB * sizeof(int));
	if (ntrees_sub == NULL || nbranch_sub == NULL)
	{
		printf("ERROR on task %d: cannot allocate the per-sub-box counters in write_histories\n", ThisTask);
		fflush(stdout);
		free(ntrees_sub);
		free(nbranch_sub);
		return 1;
	}

	/* Each sub-box builds its own catalogue, in its own buffer.  All of them
	   have to be built before anything is written, because the header carries
	   the total number of trees and branches of the file; the buffers survive
	   because every arena has one of its own. */
	ntrees = nbranch_all = 0;
	for (int isub = 0; isub < FRAG_NSUB; isub++)
	{
		FRAG_BIND(isub);

		nbranch_sub[isub] = count_histories();
		if (nbranch_sub[isub] * sizeof(histories_data) > subbox.PredNpeaks * sizeof(histories_data))
		{
			printf("ERROR on task %d: surprisingly, memory reserved to mycat is insufficient in write_histories\n", ThisTask);
			fflush(stdout);
			free(ntrees_sub);
			free(nbranch_sub);
			return 1;
		}

		build_histories((histories_data *)wheretoplace_mycat, nbranch_sub[isub],
						&ntrees_sub[isub]);

		ntrees += ntrees_sub[isub];
		nbranch_all += nbranch_sub[isub];
	}

	/* computes the total number of trees and branches in the file */
	/* NB: this could be done by a reduce, but redefining the communicator is boring */
	/* NB2: one message per RANK, carrying the sums over its sub-boxes: integer
	   sums are exact, so the totals are the same as those of R*T ranks */
	if (ThisTask == collector)
	{
		ntrees_global = ntrees;
		nbranch_global = nbranch_all;
	}
	for (next = 1; next < NRanksPerFile; next++)
	{
		itask = collector + next;
		if (ThisTask == collector)
		{
			MPI_Recv(commint, 2, MPI_INT, itask, 0, MPI_COMM_WORLD, &status);
			ntrees_global += commint[0];
			nbranch_global += commint[1];
		}
		else if (ThisTask == itask)
		{
			commint[0] = ntrees;
			commint[1] = nbranch_all;
			MPI_Send(commint, 2, MPI_INT, collector, 0, MPI_COMM_WORLD);
		}
	}

	/* collector task opens the file and writes the header */
	thistree = 0;
	if (ThisTask == collector)
	{

#ifdef ONLYFORFIRSTBHS
		if (params.NumFiles > 1)
			sprintf(filename, "pinocchio.%6.4f.%s.histories.out.%d", outputs.z[iout], params.RunFlag, ThisFile);
		else
			sprintf(filename, "pinocchio.%6.4f.%s.histories.out", outputs.z[iout], params.RunFlag);
#else
		if (params.NumFiles > 1)
			sprintf(filename, "pinocchio.%s.histories.out.%d", params.RunFlag, ThisFile);
		else
			sprintf(filename, "pinocchio.%s.histories.out", params.RunFlag);
#endif

		if (!ThisTask)
			printf("[%s] Opening file %s\n", fdate(), filename);

		file = fopen(filename, "w");

		if (params.CatalogInAscii)
		{
			fprintf(file, "# Merger histories for halos with minimal mass of %d particle%s\n",
					params.MinHaloMass, (params.MinHaloMass == 1 ? "" : "s"));

			fprintf(file, "#  1) group ID\n");
			fprintf(file, "#  2) index within the tree\n");
			fprintf(file, "#  3) linking list\n");
			fprintf(file, "#  4) merged with\n");
			fprintf(file, "#  5) mass of halo at merger (particles)\n");
			fprintf(file, "#  6) mass of main halo it merges with, at merger (particles)\n");
			fprintf(file, "#  7) merger redshift\n");
			fprintf(file, "#  8) redshift of peak collapse\n");
			fprintf(file, "#  9) redshift at which the halo overtakes the minimal mass\n");
			fprintf(file, "#\n");
			fprintf(file, "# Ntrees & Nbranches: \n");
			fprintf(file, " %d  %d\n", ntrees_global, nbranch_global);
		}
		else
		{
			idummy = sizeof(int);
			fwrite(&idummy, sizeof(int), 1, file);
			idummy = sizeof(histories_data);
			fwrite(&idummy, sizeof(int), 1, file);
			idummy = sizeof(int);
			fwrite(&idummy, sizeof(int), 1, file);

			idummy = 2 * sizeof(int);
			fwrite(&idummy, sizeof(int), 1, file);
			fwrite(&ntrees_global, sizeof(int), 1, file);
			fwrite(&nbranch_global, sizeof(int), 1, file);
			fwrite(&idummy, sizeof(int), 1, file);
		}

		/* collector writes its own sub-boxes: they are the first blocks */
		for (int isub = 0; isub < FRAG_NSUB; isub++)
		{
			FRAG_BIND(isub);
			write_histories_block(file, (histories_data *)wheretoplace_mycat,
								  ntrees_sub[isub], nbranch_sub[isub], &thistree);
		}
	}

	/* loop on other tasks that must give data to collector

	   itask sends the number of good groups, collector receives it
	   then itask sends the groups to collector (and deallocates mycat)
	   while collector (allocates mycat and) receives the groups;
	   finally collector writes mycat on the file

	   Under FRAG_OMP each rank sends its FRAG_NSUB blocks in sub-box order,
	   and messages between two given ranks are delivered in order, so the file
	   ends up in global sub-box order.
	*/

	for (next = 1; next < NRanksPerFile; next++)
	{
		itask = collector + next;

		if (ThisTask == collector)
		{
			/* An incoming block lands in the buffer of sub-box 0, whose own
			   block is already on disc.  Every arena reserves the same space,
			   so it is large enough for any sender's block. */
			FRAG_BIND(0);
			mycat = (histories_data *)wheretoplace_mycat;

			for (int isub = 0; isub < FRAG_NSUB; isub++)
			{
				MPI_Recv(commint, 2, MPI_INT, itask, 0, MPI_COMM_WORLD, &status);
				nbranch_all = commint[0];
				ntrees = commint[1];

				if (nbranch_all)
					MPI_Recv(mycat, nbranch_all * sizeof(histories_data), MPI_CHAR, itask, 0, MPI_COMM_WORLD, &status);

				/* writes the catalog that has just received */
				write_histories_block(file, mycat, ntrees, nbranch_all, &thistree);
			}
		}
		else if (ThisTask == itask)
		{
			/* itask sends its data to collector, one block per sub-box */
			for (int isub = 0; isub < FRAG_NSUB; isub++)
			{
				FRAG_BIND(isub);
				mycat = (histories_data *)wheretoplace_mycat;

				commint[0] = nbranch_sub[isub];
				commint[1] = ntrees_sub[isub];
				MPI_Send(commint, 2, MPI_INT, collector, 0, MPI_COMM_WORLD);

				if (nbranch_sub[isub])
					MPI_Send(mycat, nbranch_sub[isub] * sizeof(histories_data), MPI_CHAR, collector, 0, MPI_COMM_WORLD);
			}
		}
	}

	/* end of loop on tasks */
	if (ThisTask == collector)
	{
		fclose(file);
		printf("[%s] Task %d has written %d trees and %d branches on file %s\n", fdate(), ThisTask, ntrees_global, nbranch_global, filename);
		fflush(stdout);
	}

	free(ntrees_sub);
	free(nbranch_sub);

	return 0;
}
