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
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#define BUFLEN 50000

// #define DEBUG

static product_data *comm_buffer;
#ifndef CLASSIC_FRAGMENTATION
/* Cursor into frag/frag_pos of the sub-box being filled.  Under FRAG_OMP the
   local half of the redistribution runs on several sub-boxes at once, so each
   thread needs its own; the value is then handed to the serial half in the
   dist_carry, because threadprivate follows the THREAD and the serial half
   runs on one thread for all the sub-boxes. */
static unsigned long long frag_offset;
#ifdef FRAG_OMP
#pragma omp threadprivate(frag_offset)
#endif
#endif

int intersection(int *, int *, int *);
int send_data(int *, int);
int recv_data(int *, int);
int keep_data(int *, int *, double *);
unsigned int fft_space_index(unsigned int, int *);
unsigned int subbox_space_index(unsigned int, int *);
int distribute_alltoall(void);
#ifndef CLASSIC_FRAGMENTATION
int get_distmap_bit(unsigned int *, unsigned int);
void set_distmap_bit(unsigned int *, unsigned int, int);
void build_distmap(unsigned int *, int *);
void update_distmap(unsigned int *, int *);
unsigned int distmap_length(unsigned int);
#endif

typedef struct
{
  unsigned long long pos;
  product_data prod;
} dist_data;

static int get_task_count_size(size_t *ntasks)
{
  if (NTasks <= 0)
  {
    printf("ERROR on task %d: invalid MPI task count %d in distribute\n", ThisTask, NTasks);
    fflush(stdout);
    return 1;
  }

  *ntasks = (size_t)NTasks;
  return 0;
}

#ifdef DEBUG
FILE *DBGFD;
#endif

int distribute(void)
{
  /* Distributes products from fft-space to sub-volumes */

  int my_fft_box[6], my_subbox[6];
  int log_ntask, bit, receiver, sender;

  /* this defines the box that the task possesses in the FFT space */
  my_fft_box[0] = MyGrids[0].GSstart[_x_];
  my_fft_box[1] = MyGrids[0].GSstart[_y_];
  my_fft_box[2] = MyGrids[0].GSstart[_z_];
  my_fft_box[3] = MyGrids[0].GSlocal[_x_];
  my_fft_box[4] = MyGrids[0].GSlocal[_y_];
  my_fft_box[5] = MyGrids[0].GSlocal[_z_];

  /* this defines the box that the task possesses in the subbox space
     (the starting coordinate may be negative) */
  my_subbox[0] = subbox.stabl[_x_];
  my_subbox[1] = subbox.stabl[_y_];
  my_subbox[2] = subbox.stabl[_z_];
  my_subbox[3] = subbox.Lgwbl[_x_];
  my_subbox[4] = subbox.Lgwbl[_y_];
  my_subbox[5] = subbox.Lgwbl[_z_];

#ifdef DEBUG
  char fname[SBLENGTH];
  sprintf(fname, "Task%d.dbg", ThisTask);
  DBGFD = fopen(fname, "a");
#endif

  /* let's synchronize the tasks here */
  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  /* these are the already stored particles */
#ifndef CLASSIC_FRAGMENTATION
  frag_offset = subbox.Nneeded;
#endif

  /* stores the data relative to the intersection of the fft box and subbox */
  if (keep_data(my_fft_box, my_subbox, NULL))
    return 1;

  comm_buffer = (product_data *)calloc(BUFLEN, sizeof(product_data));
  if (comm_buffer == 0x0)
  {
    printf("ERROR on task %d: could not allocate comm_buffer in distribute\n", ThisTask);
    fflush(stdout);
    return 1;
  }

  /* hypercubic communication scheme */
  for (log_ntask = 0; log_ntask < 1000; log_ntask++)
    if (1 << log_ntask >= NTasks)
      break;

  /* loop on hypercube dimension */
  for (bit = 1; bit < 1 << log_ntask; bit++)
  {
    /* loop on tasks */
    for (sender = 0; sender < NTasks; sender++)
    {
      /* receiver task is computed with a bitwise xor */
      receiver = sender ^ bit;

      /* condition on sender and receiver */
      if (receiver < NTasks && sender < receiver)
      {

        /* the communication will be done
     first sender -> receiver and then receiver -> sender */

        if (ThisTask == sender)
          send_data(my_fft_box, receiver);
        else if (ThisTask == receiver)
        {
          if (recv_data(my_subbox, sender))
            return 1;
        }

        if (ThisTask == receiver)
          send_data(my_fft_box, sender);
        else if (ThisTask == sender)
        {
          if (recv_data(my_subbox, receiver))
            return 1;
        }
      }
    }
  }

  /* updates the number of stored particles */
#ifdef CLASSIC_FRAGMENTATION
  subbox.Nstored = subbox.Npart;
#else

  if (frag_offset > subbox.Nalloc)
    subbox.Nstored = subbox.Nalloc;
  else
    subbox.Nstored = frag_offset;

  subbox.Nneeded = frag_offset;

#endif

  free(comm_buffer);

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

#ifdef DEBUG
  fclose(DBGFD);
#endif

  return 0;
}

/* -------------------------------------------------------------------
 * Helper types and functions for distribute_alltoall
 * ------------------------------------------------------------------- */

#ifndef CLASSIC_FRAGMENTATION

typedef struct
{
  int nsend_int;    /* intersections: my_fft_box ∩ partner_subbox */
  int send_int[48]; /* up to 8 intersection boxes × 6 ints each */
  int nrecv_int;    /* intersections: partner_fft_box ∩ my_subbox */
  int recv_int[48];
  int bm_sendcount; /* bitmap words I send (as receiver) to this peer */
  int bm_recvcount; /* bitmap words I receive (as sender) from this peer */
  int sendcount;    /* product particles I send */
  int recvcount;    /* product particles I receive */
} dist_peer_plan;

static inline void dist_append_frag(unsigned int spos, const product_data *src)
{
  if (frag_offset < (unsigned long long)subbox.Nalloc)
  {
    frag_pos[frag_offset] = spos;
    memcpy(&frag[frag_offset], src, sizeof(product_data));
  }
  ++frag_offset;
}

#endif /* !CLASSIC_FRAGMENTATION */

static int dist_intersection_copy(const int lhs[6], const int rhs[6], int *ibox)
{
  int a[6], b[6];
  memcpy(a, lhs, 6 * sizeof(int));
  memcpy(b, rhs, 6 * sizeof(int));
  return intersection(a, b, ibox);
}

static inline unsigned int dist_box_size(const int *box)
{
  return (unsigned int)box[3] * (unsigned int)box[4] * (unsigned int)box[5];
}

/* ---- Helper: exchange payload with one peer ----
   Performs a two-phase blocking send/recv with the given partner using
   the cached plan, bitmaps, and chunk buffers.  Called from both the
   default and staggered hypercube paths. */
#ifndef CLASSIC_FRAGMENTATION
/* ---- Where the hypercube's seconds go -----------------------------------
   The phase report had one number for the whole exchange, 5.0-7.5 s on
   gen10 at 320^3, i.e. 43-53% of Redistribution in every configuration, and
   with a maximum at (R=8,T=4) that no model of volume plus log2(R) rounds
   reproduces (it underestimates the middle by 1.5-2 s).  So the number is
   split here: packing and unpacking are this rank's own work, MPI_Send and
   MPI_Recv are blocking, so their time INCLUDES waiting for the peer -- which
   is exactly the thing we cannot currently tell apart from arithmetic.

   peer_exchange() is called only from distribute_alltoall(), which is
   strictly serial on the thread that drives the sub-box loop, so file
   statics are safe here and cost nothing.  distribute_alltoall() zeroes them
   before the exchange and prints them with the other phases. */
static double hc_pack, hc_send, hc_recv, hc_unpack;
static unsigned long long hc_sent, hc_recvd, hc_sendcalls, hc_recvcalls;
static int hc_peers;

/* ---- Lo stesso totale tagliato per MACCHINA e per socket (D2, multi-nodo) -
   L'ipercubo accoppia ogni rank con TUTTI gli altri, quindi QUANTI pari
   stiano nello stesso socket lo decide solo quanti rank ci sono per socket:
   7 di 31 a (32,1), 3 di 15 a (16,2), 1 di 7 a (8,4), 0 di 3 a (4,8).  Il
   piazzamento non cambia quel CONTEGGIO -- ma cambia il VOLUME, e di molto,
   perche' il traffico e' concentrato sui vicini in x e metterli o no nello
   stesso socket sposta le particelle da un secchio all'altro.  Misurato su
   Pleiadi a (8,4), a parita' di tutto il resto: same 4.8 M / cross 49.4 M col
   giro (PIN_MODE=auto) contro same 48.2 M / cross 6.1 M a blocchi
   (PIN_MODE=block).  Il commento che stava qui diceva che il piazzamento
   cambia solo l'ORDINE: era sbagliato, e ci e' voluto l'esperimento per
   vederlo.

   TRE secchi, non due, perche' con piu' di una macchina il NUMERO del nodo
   NUMA si ripete: il nodo 0 della macchina A e il nodo 0 della macchina B
   sono due cose diverse, e a due secchi finivano insieme.  La classificazione
   e' per la coppia (macchina, nodo NUMA):
     0  same-sock    stesso socket della stessa macchina
     1  cross-sock   stessa macchina, altro socket  (QPI/UPI)
     2  off-node     un'altra macchina              (la rete)
   e same+cross+off = pack+send+recv+unpack esattamente (vedi sotto perche'
   non e' il tempo di parete della chiamata).

   Da dove vengono i due identificatori:
   * il nodo NUMA: pin.sh lo esporta in PIN_MY_NODE, che e' la via piu'
     diretta e non aggiunge dipendenze.  Senza pin.sh si ripiega sulla
     chiamata di sistema getcpu().  Se nemmeno quella risponde, il taglio
     same-sock/cross-sock NON vale e il referto lo dichiara -- ma off-node
     resta valido, perche' non dipende da getcpu.
   * la macchina: MPI_Comm_split_type(MPI_COMM_TYPE_SHARED), e come nome si
     prende il rank globale piu' basso del comunicatore a memoria condivisa.
     E' lo stesso meccanismo che usa il ramo NODE_AWARE_DISTRIBUTE: non
     aggiunge dipendenze e non si fida del nome di host. */
enum { HC_SAME_SOCK = 0, HC_CROSS_SOCK = 1, HC_OFF_NODE = 2, HC_NCLASS = 3 };
static double hc_t[HC_NCLASS];
static unsigned long long hc_part[HC_NCLASS];
static int hc_pk[HC_NCLASS];
static int *hc_node = NULL;   /* nodo NUMA di ogni rank, una volta per run */
static int *hc_host = NULL;   /* macchina di ogni rank, idem */
static int hc_node_known = 0;

static int hc_my_node(void)
{
  const char *e = getenv("PIN_MY_NODE");
  if (e && *e)
  {
    char *end = NULL;
    long v = strtol(e, &end, 10);
    if (end != e && v >= 0)
      return (int)v;
  }
#if defined(__linux__) && defined(SYS_getcpu)
  {
    unsigned int cpu = 0, node = 0;
    if (syscall(SYS_getcpu, &cpu, &node, NULL) == 0)
      return (int)node;
  }
#endif
  return -1;
}

/* Il nome della macchina: il rank globale piu' basso fra quelli che
   condividono la memoria.  Collettiva su MPI_COMM_WORLD, la chiamano tutti. */
static int hc_host_id(void)
{
  MPI_Comm shm;
  int leader = ThisTask;
  if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, ThisTask,
                          MPI_INFO_NULL, &shm) == MPI_SUCCESS)
  {
    /* chiave = ThisTask, quindi il rank 0 di shm e' il piu' basso del nodo */
    MPI_Bcast(&leader, 1, MPI_INT, 0, shm);
    MPI_Comm_free(&shm);
  }
  return leader;
}

/* Collettiva, una volta per run, dal thread che guida il ciclo dei sotto-box:
   distribute_remote() e' seriale e in ordine globale di sotto-box, quindi
   ogni rank ci arriva lo stesso numero di volte e nello stesso ordine. */
static void hc_nodes_once(void)
{
  if (hc_node_known)
    return;
  hc_node_known = 1;

  int mine[2];
  mine[0] = hc_my_node();
  mine[1] = hc_host_id();

  hc_node = (int *)malloc((size_t)NTasks * sizeof(int));
  hc_host = (int *)malloc((size_t)NTasks * sizeof(int));
  int *buf = (int *)malloc((size_t)NTasks * 2 * sizeof(int));

  /* Se la malloc fallisse su UN SOLO rank e quello tornasse subito, gli altri
     resterebbero nell'Allgather per sempre.  Prima ci si mette d'accordo. */
  int bad = (!hc_node || !hc_host || !buf), anybad = 0;
  MPI_Allreduce(&bad, &anybad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (anybad)
  {
    free(hc_node);
    free(hc_host);
    free(buf);
    hc_node = hc_host = NULL;
    if (!ThisTask)
      printf("  hc nodes:      memoria insufficiente per il taglio per"
             " socket: i tre secchi restano a zero\n");
    return;
  }

  MPI_Allgather(mine, 2, MPI_INT, buf, 2, MPI_INT, MPI_COMM_WORLD);
  for (int r = 0; r < NTasks; r++)
  {
    hc_node[r] = buf[2 * r];
    hc_host[r] = buf[2 * r + 1];
  }
  free(buf);

  if (!ThisTask)
  {
    int unknown = 0, nhost = 0;
    for (int r = 0; r < NTasks; r++)
    {
      if (hc_node[r] < 0)
        unknown++;
      if (hc_host[r] == r)   /* r e' il capo della propria macchina */
        nhost++;
    }
    printf("  hc hosts:     ");
    for (int r = 0; r < NTasks; r++)
      printf(" %d", hc_host[r]);
    printf("   (%d macchina/e; il nome e' il rank piu' basso di ognuna)\n",
           nhost);
    if (unknown)
      printf("  hc nodes:      %d rank su %d non sanno il proprio nodo NUMA:"
             " il taglio same-sock/cross-sock non vale (off-node si')\n",
             unknown, NTasks);
    else
    {
      printf("  hc nodes:     ");
      for (int r = 0; r < NTasks; r++)
        printf(" %d", hc_node[r]);
      printf("   (nodo NUMA di ogni rank)\n");
    }
    fflush(stdout);
  }
}

static void peer_exchange(int partner, int send_first,
                          dist_peer_plan *plan,
                          unsigned int *bm_recvbuf, int *bm_rdispls,
                          dist_data *send_chunk, dist_data *recv_chunk,
                          MPI_Datatype dist_data_type)
{
  int hc_busy = (plan[partner].sendcount || plan[partner].recvcount);
  if (hc_busy)
    hc_peers++;

  /* same-sock / cross-sock / off-node: il taglio dello stesso totale.
     Senza hc_host (malloc fallita) non si classifica niente, invece di
     mettere tutto in un secchio sbagliato. */
  int hc_cls = HC_OFF_NODE;
  if (hc_host && hc_host[partner] == hc_host[ThisTask])
    hc_cls = (hc_node && hc_node[ThisTask] >= 0 &&
              hc_node[partner] == hc_node[ThisTask]) ? HC_SAME_SOCK
                                                     : HC_CROSS_SOCK;

  /* I tre secchi dividono ESATTAMENTE i quattro cronometri, non il tempo di
     parete della chiamata: si prende la somma dei quattro all'ingresso e la
     si ritoglie all'uscita.  Prima si usava il tempo di parete, e quella era
     una quantita' leggermente DIVERSA -- dentro c'era anche il lavoro che i
     quattro cronometri non coprono (il `continue` quando non c'e' niente da
     spedire, il giro sui box).  A 320^3 i due conti danno 8.32 contro 8.31 s,
     cioe' lo 0.1%: invisibile.  A 128^3 in un container, dove uno scambio
     dura un millisecondo, era il 50%, e un referto che non torna non si usa.
     Cosi' invece same+cross+off = pack+send+recv+unpack per costruzione, e
     chi legge puo' controllarlo con la somma. */
  double hc_s0 = hc_pack + hc_send + hc_recv + hc_unpack;

  for (int phase = 0; phase < 2; phase++)
  {
    int do_send = (phase == 0) ? send_first : !send_first;

    if (do_send)
    {
      /* ---- SEND to partner ---- */
      if (plan[partner].sendcount == 0)
        continue;

      unsigned int *bm_ptr = bm_recvbuf + bm_rdispls[partner];
      int bufcount = 0;
      double t_p = MPI_Wtime();

      for (int box = 0; box < plan[partner].nsend_int; box++)
      {
        int *b = plan[partner].send_int + 6 * box;
        unsigned int size = dist_box_size(b);
        unsigned int mapl = distmap_length(size);

        for (unsigned int i = 0; i < size; i++)
        {
          if (!get_distmap_bit(bm_ptr, i))
            continue;

          unsigned int pfft = fft_space_index(i, b);
          unsigned int ip, jp, kp;
          int g[3];

          INDEX_TO_COORD(i, ip, jp, kp, b + 3);
          g[_x_] = (ip + b[_x_]) % MyGrids[0].GSglobal[_x_];
          g[_y_] = (jp + b[_y_]) % MyGrids[0].GSglobal[_y_];
          g[_z_] = (kp + b[_z_]) % MyGrids[0].GSglobal[_z_];

          send_chunk[bufcount].pos =
              COORD_TO_INDEX(g[_x_], g[_y_], g[_z_], MyGrids[0].GSglobal);
          memcpy(&send_chunk[bufcount].prod, &products[pfft], sizeof(product_data));
          bufcount++;

          if (bufcount == BUFLEN)
          {
            double t_s = MPI_Wtime();
            hc_pack += t_s - t_p;
            MPI_Send(send_chunk, bufcount, dist_data_type, partner, 0, MPI_COMM_WORLD);
            t_p = MPI_Wtime();
            hc_send += t_p - t_s;
            hc_sent += (unsigned long long)bufcount;
            hc_sendcalls++;
            bufcount = 0;
          }
        }
        bm_ptr += mapl;
      }

      if (bufcount > 0)
      {
        double t_s = MPI_Wtime();
        hc_pack += t_s - t_p;
        MPI_Send(send_chunk, bufcount, dist_data_type, partner, 0, MPI_COMM_WORLD);
        hc_send += MPI_Wtime() - t_s;
        hc_sent += (unsigned long long)bufcount;
        hc_sendcalls++;
      }
      else
        hc_pack += MPI_Wtime() - t_p;
    }
    else
    {
      /* ---- RECEIVE from partner ---- */
      int received = 0;
      int nrecv = plan[partner].recvcount;

      while (received < nrecv)
      {
        int chunk = nrecv - received;
        if (chunk > BUFLEN)
          chunk = BUFLEN;

        double t_r = MPI_Wtime();
        MPI_Recv(recv_chunk, chunk, dist_data_type, partner, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double t_u = MPI_Wtime();
        hc_recv += t_u - t_r;
        hc_recvd += (unsigned long long)chunk;
        hc_recvcalls++;

        for (int ri = 0; ri < chunk; ri++)
        {
          int g[3], l[3];
          INDEX_TO_COORD(recv_chunk[ri].pos,
                         g[_x_], g[_y_], g[_z_], MyGrids[0].GSglobal);

          l[_x_] = (g[_x_] - subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_];
          l[_y_] = (g[_y_] - subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_];
          l[_z_] = (g[_z_] - subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_];

          unsigned int spos = COORD_TO_INDEX(l[_x_], l[_y_], l[_z_], subbox.Lgwbl);
          dist_append_frag(spos, &recv_chunk[ri].prod);
        }
        hc_unpack += MPI_Wtime() - t_u;
        received += chunk;
      }
    }
  }

  if (hc_host)
  {
    /* il TEMPO si somma sempre, cosi' la somma dei secchi torna; il CONTO
       dei pari solo per i pari che hanno davvero scambiato qualcosa */
    hc_t[hc_cls] += (hc_pack + hc_send + hc_recv + hc_unpack) - hc_s0;
    if (hc_busy)
    {
      hc_part[hc_cls] += (unsigned long long)plan[partner].sendcount +
                         (unsigned long long)plan[partner].recvcount;
      hc_pk[hc_cls]++;
    }
  }
}
#endif /* !CLASSIC_FRAGMENTATION */

#ifndef CLASSIC_FRAGMENTATION
/* ---- The local half: keep_data(), no MPI.  See pinocchio.h, step 6a. ---- */
int distribute_local(dist_carry *c)
{
  int my_fft_box[6];
  double t0;

  my_fft_box[0] = MyGrids[0].GSstart[_x_];
  my_fft_box[1] = MyGrids[0].GSstart[_y_];
  my_fft_box[2] = MyGrids[0].GSstart[_z_];
  my_fft_box[3] = MyGrids[0].GSlocal[_x_];
  my_fft_box[4] = MyGrids[0].GSlocal[_y_];
  my_fft_box[5] = MyGrids[0].GSlocal[_z_];

  /* keep_data() -> intersection() REWRITES these three, see pinocchio.h */
  c->my_subbox[0] = subbox.stabl[_x_];
  c->my_subbox[1] = subbox.stabl[_y_];
  c->my_subbox[2] = subbox.stabl[_z_];
  c->my_subbox[3] = subbox.Lgwbl[_x_];
  c->my_subbox[4] = subbox.Lgwbl[_y_];
  c->my_subbox[5] = subbox.Lgwbl[_z_];

  /* these are the already stored particles */
  frag_offset = subbox.Nneeded;

  /* omp_get_wtime(), not MPI_Wtime(): this function runs on worker threads,
     and under MPI_THREAD_FUNNELED only the thread that initialised MPI may
     call into MPI -- MPI_Wtime() included, harmless as it is in practice. */
  t0 = omp_get_wtime();
  c->t_keep3[0] = c->t_keep3[1] = c->t_keep3[2] = 0.0;
  if (keep_data(my_fft_box, c->my_subbox, c->t_keep3))
    return 1;
  c->t_keep = omp_get_wtime() - t0;
  c->offset = frag_offset;

  return 0;
}
#endif

int distribute_alltoall(void)
{
#ifdef CLASSIC_FRAGMENTATION
  if (!ThisTask)
    printf("ERROR: distribute_alltoall no longer supports CLASSIC_FRAGMENTATION\n");
  fflush(stdout);
  return 1;
#else
  /* the two halves back to back: the single-sub-box path and the
     non-FRAG_OMP build see exactly the original sequence of operations */
  dist_carry c;

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  if (distribute_local(&c))
    return 1;

  return distribute_remote(&c);
#endif
}

int distribute_remote(dist_carry *c)
{
#ifdef CLASSIC_FRAGMENTATION
  return 1;
#else
  /* Distributes products from fft-space to sub-volumes.
     All intersections and bitmap sizes are cached in a per-peer plan.
     Bitmap exchange uses non-blocking point-to-point (MPI_Isend/Irecv)
     to avoid the MPI_Alltoallv collective that scaled poorly.
     Data exchange uses the proven hypercube schedule with BUFLEN chunks. */

  int my_fft_box[6], my_subbox[6];
  size_t ntasks = 0;
  unsigned long long before_recv = 0ULL;

  int *all_fftboxes = NULL;
  int *all_subboxes = NULL;
  dist_peer_plan *plan = NULL;

  int *bm_sdispls = NULL;
  int *bm_rdispls = NULL;
  unsigned int *bm_sendbuf = NULL;
  unsigned int *bm_recvbuf = NULL;
  MPI_Request *reqs = NULL;

  int *sendcounts = NULL;
  int *recvcounts = NULL;

  dist_data *send_chunk = NULL;
  dist_data *recv_chunk = NULL;
  MPI_Datatype dist_data_type = MPI_DATATYPE_NULL;
  int dtype_committed = 0;

#ifdef NODE_AWARE_DISTRIBUTE
  int *node_id = NULL; /* node identifier per rank (identical on all tasks) */
#endif

  double t_phase, t_keep, t_plan, t_bm_build, t_bm_xchg, t_filter, t_alltoall, t_hypercube;
  double t_min, t_max;

  if (get_task_count_size(&ntasks))
    return 1;

  my_fft_box[0] = MyGrids[0].GSstart[_x_];
  my_fft_box[1] = MyGrids[0].GSstart[_y_];
  my_fft_box[2] = MyGrids[0].GSstart[_z_];
  my_fft_box[3] = MyGrids[0].GSlocal[_x_];
  my_fft_box[4] = MyGrids[0].GSlocal[_y_];
  my_fft_box[5] = MyGrids[0].GSlocal[_z_];

  /* AS NORMALISED by intersection() inside keep_data(): it is these values,
     not subbox.stabl, that the Allgather below has to publish */
  memcpy(my_subbox, c->my_subbox, 6 * sizeof(int));

  /* resume where the local half left the cursor */
  frag_offset = c->offset;
  before_recv = frag_offset;
  t_keep = c->t_keep;

  /* ---- Gather all boxes ---- */
  t_phase = MPI_Wtime();
  all_fftboxes = (int *)malloc(6 * ntasks * sizeof(int));
  all_subboxes = (int *)malloc(6 * ntasks * sizeof(int));
  plan = (dist_peer_plan *)calloc(ntasks, sizeof(dist_peer_plan));

  if (!all_fftboxes || !all_subboxes || !plan)
  {
    printf("ERROR on task %d: alloc failed in distribute_alltoall (boxes/plan)\n", ThisTask);
    fflush(stdout);
    goto fail;
  }

  MPI_Allgather(my_fft_box, 6, MPI_INT, all_fftboxes, 6, MPI_INT, MPI_COMM_WORLD);
  MPI_Allgather(my_subbox, 6, MPI_INT, all_subboxes, 6, MPI_INT, MPI_COMM_WORLD);

  /* ---- Build per-peer intersection plan (computed once, reused) ---- */
  for (int peer = 0; peer < NTasks; peer++)
  {
    if (peer == ThisTask)
      continue;

    plan[peer].nsend_int =
        dist_intersection_copy(my_fft_box, all_subboxes + 6 * peer, plan[peer].send_int);
    plan[peer].nrecv_int =
        dist_intersection_copy(all_fftboxes + 6 * peer, my_subbox, plan[peer].recv_int);

    /* Bitmap sizes computed locally — no communication needed.
       bm_sendcount: I send need-maps for recv_int (peer_fft ∩ my_subbox).
       bm_recvcount: I receive need-maps for send_int (my_fft ∩ peer_subbox).
       Both sides agree on intersection layout, so sizes match. */
    plan[peer].bm_sendcount = 0;
    for (int box = 0; box < plan[peer].nrecv_int; box++)
      plan[peer].bm_sendcount += (int)distmap_length(dist_box_size(plan[peer].recv_int + 6 * box));

    plan[peer].bm_recvcount = 0;
    for (int box = 0; box < plan[peer].nsend_int; box++)
      plan[peer].bm_recvcount += (int)distmap_length(dist_box_size(plan[peer].send_int + 6 * box));
  }

  free(all_fftboxes);
  all_fftboxes = NULL;
  free(all_subboxes);
  all_subboxes = NULL;
  t_plan = MPI_Wtime() - t_phase;

  /* ---- Allocate bitmap flat buffers ---- */
  bm_sdispls = (int *)calloc(ntasks, sizeof(int));
  bm_rdispls = (int *)calloc(ntasks, sizeof(int));

  if (!bm_sdispls || !bm_rdispls)
  {
    printf("ERROR on task %d: alloc failed in distribute_alltoall (bm_displs)\n", ThisTask);
    fflush(stdout);
    goto fail;
  }

  {
    int bm_total_send = 0, bm_total_recv = 0;
    for (int peer = 0; peer < NTasks; peer++)
    {
      bm_sdispls[peer] = bm_total_send;
      bm_total_send += plan[peer].bm_sendcount;
      bm_rdispls[peer] = bm_total_recv;
      bm_total_recv += plan[peer].bm_recvcount;
    }

    if (bm_total_send > 0)
    {
      bm_sendbuf = (unsigned int *)calloc((size_t)bm_total_send, sizeof(unsigned int));
      if (!bm_sendbuf)
      {
        printf("ERROR on task %d: alloc failed in distribute_alltoall (bm_sendbuf)\n", ThisTask);
        fflush(stdout);
        goto fail;
      }
    }

    if (bm_total_recv > 0)
    {
      bm_recvbuf = (unsigned int *)calloc((size_t)bm_total_recv, sizeof(unsigned int));
      if (!bm_recvbuf)
      {
        printf("ERROR on task %d: alloc failed in distribute_alltoall (bm_recvbuf)\n", ThisTask);
        fflush(stdout);
        goto fail;
      }
    }
  }

  /* ---- Build receiver-side need-bitmaps ---- */
  t_phase = MPI_Wtime();
  for (int peer = 0; peer < NTasks; peer++)
  {
    if (peer == ThisTask || plan[peer].bm_sendcount == 0)
      continue;

    int offset = bm_sdispls[peer];
    for (int box = 0; box < plan[peer].nrecv_int; box++)
    {
      int *b = plan[peer].recv_int + 6 * box;
      unsigned int mapl = distmap_length(dist_box_size(b));
      build_distmap(bm_sendbuf + offset, b);
      offset += (int)mapl;
    }
  }

  t_bm_build = MPI_Wtime() - t_phase;

  /* ---- Exchange bitmaps via non-blocking point-to-point ---- */
  t_phase = MPI_Wtime();
  reqs = (MPI_Request *)malloc(2 * ntasks * sizeof(MPI_Request));
  if (!reqs)
  {
    printf("ERROR on task %d: alloc failed in distribute_alltoall (reqs)\n", ThisTask);
    fflush(stdout);
    goto fail;
  }

  {
    int nreq = 0;

    /* Post all receives first */
    for (int peer = 0; peer < NTasks; peer++)
    {
      if (peer == ThisTask || plan[peer].bm_recvcount == 0)
        continue;
      MPI_Irecv(bm_recvbuf + bm_rdispls[peer], plan[peer].bm_recvcount,
                MPI_UNSIGNED, peer, 1, MPI_COMM_WORLD, &reqs[nreq++]);
    }

    /* Post all sends */
    for (int peer = 0; peer < NTasks; peer++)
    {
      if (peer == ThisTask || plan[peer].bm_sendcount == 0)
        continue;
      MPI_Isend(bm_sendbuf + bm_sdispls[peer], plan[peer].bm_sendcount,
                MPI_UNSIGNED, peer, 1, MPI_COMM_WORLD, &reqs[nreq++]);
    }

    MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
  }

  free(reqs);
  reqs = NULL;
  free(bm_sendbuf);
  bm_sendbuf = NULL;
  free(bm_sdispls);
  bm_sdispls = NULL;
  t_bm_xchg = MPI_Wtime() - t_phase;

  /* ---- Sender-side Fmax filtering + particle count ---- */
  t_phase = MPI_Wtime();
  sendcounts = (int *)calloc(ntasks, sizeof(int));
  recvcounts = (int *)calloc(ntasks, sizeof(int));

  if (!sendcounts || !recvcounts)
  {
    printf("ERROR on task %d: alloc failed in distribute_alltoall (counts)\n", ThisTask);
    fflush(stdout);
    goto fail;
  }

  for (int peer = 0; peer < NTasks; peer++)
  {
    if (peer == ThisTask || plan[peer].bm_recvcount == 0)
      continue;

    unsigned int *bm_ptr = bm_recvbuf + bm_rdispls[peer];
    int count = 0;

    for (int box = 0; box < plan[peer].nsend_int; box++)
    {
      int *b = plan[peer].send_int + 6 * box;
      unsigned int size = dist_box_size(b);
      unsigned int mapl = distmap_length(size);

      update_distmap(bm_ptr, b);

      /* One popcount per word instead of 32 bit extractions.  The bits beyond
         `size` in the last word MUST be masked off: update_distmap() leaves
         them as they were, and what they were is whatever the sender's
         allocation happened to contain. */
      for (unsigned int w = 0; w < mapl; w++)
      {
        unsigned int base = w * UINTLEN;
        unsigned int nbit = (base + UINTLEN <= size ? UINTLEN : size - base);
        unsigned int mask = (nbit == UINTLEN ? ~0u : ((1u << nbit) - 1u));
#if defined(__GNUC__) || defined(__clang__)
        count += __builtin_popcount(bm_ptr[w] & mask);
#else
        {
          unsigned int v = bm_ptr[w] & mask;
          while (v) { count += (int)(v & 1u); v >>= 1; }
        }
#endif
      }
      bm_ptr += mapl;
    }

    plan[peer].sendcount = count;
    sendcounts[peer] = count;
  }

  t_filter = MPI_Wtime() - t_phase;

  t_phase = MPI_Wtime();
  MPI_Alltoall(sendcounts, 1, MPI_INT, recvcounts, 1, MPI_INT, MPI_COMM_WORLD);
  t_alltoall = MPI_Wtime() - t_phase;

  for (int peer = 0; peer < NTasks; peer++)
    plan[peer].recvcount = recvcounts[peer];

  /* ---- Create MPI datatype for dist_data ---- */
  MPI_Type_contiguous((int)sizeof(dist_data), MPI_BYTE, &dist_data_type);
  MPI_Type_commit(&dist_data_type);
  dtype_committed = 1;

#ifdef NODE_AWARE_DISTRIBUTE
  /* ---- Build a global node-id array so that every rank can test
         whether any two ranks (a, b) share a node, not just ThisTask
         vs. some peer.  node_id[r] is the smallest world-rank on the
         node that contains rank r. ---- */
  {
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, ThisTask,
                        MPI_INFO_NULL, &node_comm);

    /* Find the minimum world rank on this node = our node leader */
    int my_node_leader;
    MPI_Allreduce(&ThisTask, &my_node_leader, 1, MPI_INT, MPI_MIN, node_comm);

    node_id = (int *)malloc(ntasks * sizeof(int));
    if (!node_id)
    {
      printf("ERROR on task %d: alloc failed in distribute_alltoall (node_id)\n", ThisTask);
      fflush(stdout);
      MPI_Comm_free(&node_comm);
      goto fail;
    }

    /* Gather so every rank knows every other rank's node leader */
    MPI_Allgather(&my_node_leader, 1, MPI_INT, node_id, 1, MPI_INT, MPI_COMM_WORLD);

    int node_size;
    MPI_Comm_size(node_comm, &node_size);
    int num_local = node_size - 1; /* excluding self */
    int num_remote = NTasks - node_size;
    if (!ThisTask)
      printf("  distribute_alltoall node-aware: %d local peers, %d remote peers per task\n",
             num_local, num_remote);

    MPI_Comm_free(&node_comm);
  }
#endif /* NODE_AWARE_DISTRIBUTE */

  /* Zeroed here and not inside the branch below, because the
     MULTILAYER_DISTRIBUTE path calls peer_exchange() too. */
  hc_nodes_once();
  hc_pack = hc_send = hc_recv = hc_unpack = 0.0;
  hc_sent = hc_recvd = hc_sendcalls = hc_recvcalls = 0;
  hc_peers = 0;
  for (int c = 0; c < HC_NCLASS; c++)
  {
    hc_t[c] = 0.0;
    hc_part[c] = 0;
    hc_pk[c] = 0;
  }

#ifndef MULTILAYER_DISTRIBUTE
  /* ---- Allocate chunk buffers ---- */
  send_chunk = (dist_data *)malloc(BUFLEN * sizeof(dist_data));
  recv_chunk = (dist_data *)malloc(BUFLEN * sizeof(dist_data));

  if (!send_chunk || !recv_chunk)
  {
    printf("ERROR on task %d: alloc failed in distribute_alltoall (chunks)\n", ThisTask);
    fflush(stdout);
    goto fail;
  }

  /* ---- Hypercube data exchange using cached plan ---- */
  t_phase = MPI_Wtime();
  {
    int log_ntask;
    for (log_ntask = 0; log_ntask < 1000; log_ntask++)
      if ((1 << log_ntask) >= NTasks)
        break;

#ifdef NODE_AWARE_DISTRIBUTE
    /* Two passes: pass 0 = intra-node only, pass 1 = inter-node only */
    for (int node_pass = 0; node_pass < 2; node_pass++)
    {
      if (!ThisTask && node_pass == 0)
        printf("  distribute_alltoall node-aware: intra-node pass\n");
      else if (!ThisTask && node_pass == 1)
        printf("  distribute_alltoall node-aware: inter-node pass\n");
#endif

      for (int bit = 1; bit < (1 << log_ntask); bit++)
      {
        int partner = ThisTask ^ bit;
        if (partner >= NTasks)
          continue;

#ifdef NODE_AWARE_DISTRIBUTE
        /* Skip partner if it doesn't belong to this node-aware pass */
        if (node_pass == 0 && node_id[partner] != node_id[ThisTask])
          continue;
        if (node_pass == 1 && node_id[partner] == node_id[ThisTask])
          continue;
#endif

        int send_first = (ThisTask < partner);
        peer_exchange(partner, send_first, plan, bm_recvbuf, bm_rdispls,
                      send_chunk, recv_chunk, dist_data_type);
      }

#ifdef NODE_AWARE_DISTRIBUTE
      /* Strict phase boundary: no inter-node traffic begins until all
         intra-node exchanges are complete everywhere. */
      if (node_pass == 0)
        MPI_Barrier(MPI_COMM_WORLD);
    } /* end node_pass loop */
#endif
  }

  t_hypercube = MPI_Wtime() - t_phase;

#else /* MULTILAYER_DISTRIBUTE */

#ifndef MAX_CONCURRENT_PAIRS
#define MAX_CONCURRENT_PAIRS 16
#endif

  /* ---- Staggered hypercube data exchange ---- */
  /* Same blocking MPI_Send/MPI_Recv as the default path, but within each
     hypercube step pairs are split into sub-rounds so that at most
     MAX_CONCURRENT_PAIRS pairs communicate simultaneously.  A barrier
     separates sub-rounds to enforce the global concurrency limit.
     Without NODE_AWARE_DISTRIBUTE all pairs are staggered.
     With NODE_AWARE_DISTRIBUTE only the inter-node pass is staggered;
     intra-node pairs exchange at full concurrency.
     No extra memory beyond send_chunk/recv_chunk. */

  send_chunk = (dist_data *)malloc(BUFLEN * sizeof(dist_data));
  recv_chunk = (dist_data *)malloc(BUFLEN * sizeof(dist_data));

  if (!send_chunk || !recv_chunk)
  {
    printf("ERROR on task %d: alloc failed in distribute_alltoall (chunks/staggered)\n", ThisTask);
    fflush(stdout);
    goto fail;
  }

  t_phase = MPI_Wtime();
  {
    int log_ntask;
    for (log_ntask = 0; log_ntask < 1000; log_ntask++)
      if ((1 << log_ntask) >= NTasks)
        break;

#ifdef NODE_AWARE_DISTRIBUTE
    /* Two passes: pass 0 = intra-node (full concurrency),
                   pass 1 = inter-node (staggered with MAX_CONCURRENT_PAIRS) */
    for (int node_pass = 0; node_pass < 2; node_pass++)
    {
      if (node_pass == 0)
      {
        /* ---- Intra-node pass: no throttling ---- */
        if (!ThisTask)
          printf("  distribute_alltoall node-aware: intra-node pass (full concurrency)\n");

        for (int bit = 1; bit < (1 << log_ntask); bit++)
        {
          int partner = ThisTask ^ bit;
          if (partner >= NTasks)
            continue;
          if (node_id[partner] != node_id[ThisTask])
            continue;

          int send_first = (ThisTask < partner);
          peer_exchange(partner, send_first, plan, bm_recvbuf, bm_rdispls,
                        send_chunk, recv_chunk, dist_data_type);
        }

        /* Strict phase boundary: no inter-node traffic begins until all
           intra-node exchanges are complete everywhere. */
        MPI_Barrier(MPI_COMM_WORLD);
      }
      else
      {
        /* ---- Inter-node pass: staggered with MAX_CONCURRENT_PAIRS ---- */
        if (!ThisTask)
          printf("  distribute_alltoall node-aware: inter-node pass"
                 " (staggered, MAX_CONCURRENT_PAIRS=%d)\n",
                 MAX_CONCURRENT_PAIRS);
#endif /* NODE_AWARE_DISTRIBUTE */

        for (int bit = 1; bit < (1 << log_ntask); bit++)
        {
          int partner = ThisTask ^ bit;

          /* Count active pairs for this bit.  When NODE_AWARE_DISTRIBUTE
             is active we are in the inter-node pass, so count only
             inter-node pairs using the global node_id[]. */
          int num_active_pairs = 0;
          for (int t = 0; t < NTasks; t++)
          {
            int p = t ^ bit;
            if (p < NTasks && t < p)
            {
#ifdef NODE_AWARE_DISTRIBUTE
              if (node_id[t] == node_id[p])
                continue; /* skip intra-node pairs */
#endif
              num_active_pairs++;
            }
          }

          int num_sub_rounds = (num_active_pairs + MAX_CONCURRENT_PAIRS - 1) / MAX_CONCURRENT_PAIRS;

          /* Compute which sub-round this task's pair belongs to */
          int my_sub_round = -1;
          if (partner < NTasks)
          {
#ifdef NODE_AWARE_DISTRIBUTE
            /* Only proceed for remote partners (inter-node) */
            if (node_id[ThisTask] != node_id[partner])
            {
#endif
              int my_pair_id = 0;
              int low = (ThisTask < partner) ? ThisTask : partner;
              for (int t = 0; t < low; t++)
              {
                int p = t ^ bit;
                if (p < NTasks && t < p)
                {
#ifdef NODE_AWARE_DISTRIBUTE
                  if (node_id[t] == node_id[p])
                    continue;
#endif
                  my_pair_id++;
                }
              }
              my_sub_round = my_pair_id / MAX_CONCURRENT_PAIRS;
#ifdef NODE_AWARE_DISTRIBUTE
            }
#endif
          }

          for (int sr = 0; sr < num_sub_rounds; sr++)
          {
            if (sr == my_sub_round && partner < NTasks)
            {
              int send_first = (ThisTask < partner);
              peer_exchange(partner, send_first, plan, bm_recvbuf, bm_rdispls,
                            send_chunk, recv_chunk, dist_data_type);
            }

            /* Synchronize before next sub-round so that at most
               MAX_CONCURRENT_PAIRS pairs are ever active at once */
            MPI_Barrier(MPI_COMM_WORLD);
          }
        }

#ifdef NODE_AWARE_DISTRIBUTE
      } /* end else (inter-node pass) */
    } /* end node_pass loop */
#endif
  }

  t_hypercube = MPI_Wtime() - t_phase;

#ifdef NODE_AWARE_DISTRIBUTE
  if (!ThisTask)
    printf("  distribute_alltoall: intra-node full concurrency,"
           " inter-node staggered (MAX_CONCURRENT_PAIRS=%d, NTasks=%d)\n",
           MAX_CONCURRENT_PAIRS, NTasks);
#else
  if (!ThisTask)
    printf("  distribute_alltoall: staggered exchange"
           " (MAX_CONCURRENT_PAIRS=%d, NTasks=%d)\n",
           MAX_CONCURRENT_PAIRS, NTasks);
#endif

#endif /* MULTILAYER_DISTRIBUTE */

  /* ---- Phase timing report ---- */
  if (!ThisTask)
    printf("  distribute_alltoall phase timings (task 0):\n"
           "    keep_data:     %10.3f s\n"
           "    plan+gather:   %10.3f s\n"
           "    bitmap build:  %10.3f s\n"
           "    bitmap xchg:   %10.3f s\n"
           "    Fmax filter:   %10.3f s\n"
           "    alltoall cnt:  %10.3f s\n"
           "    hypercube:     %10.3f s\n",
           t_keep, t_plan, t_bm_build, t_bm_xchg, t_filter, t_alltoall, t_hypercube);

  /* The hypercube, split.  "hc send" and "hc recv" are blocking calls, so
     they include the wait for the peer; "hc pack" and "hc unpack" are this
     rank's own arithmetic and memory.  accept/sumphases.awk sums only the
     lines whose label is letters and spaces and whose value ends in " s", so
     it takes these four and leaves the volume line and the three buckets
     (hyphen in the label) alone -- which is what we want, because the three
     buckets are the SAME seconds split another way, not extra ones.
     "chunk" is the size in bytes of one MPI_Send of the hypercube: it is the
     message size to use when measuring the fabric with accept/run_sonda.sh,
     instead of guessing it. */
  if (!ThisTask)
    printf("    hc pack:       %10.3f s\n"
           "    hc send:       %10.3f s\n"
           "    hc recv:       %10.3f s\n"
           "    hc unpack:     %10.3f s\n"
           "    hc volume:     %llu sent  %llu recv  %d peer(s)  %llu send call(s)  %llu recv call(s)  chunk %zu B\n"
           "    hc same-sock:  %10.3f s\n"
           "    hc cross-sock: %10.3f s\n"
           "    hc off-node:   %10.3f s\n"
           "    hc sockvol:    %llu same-sock  %llu cross-sock  %llu off-node  (particelle)\n"
           "    hc sockpeers:  %d same-sock  %d cross-sock  %d off-node\n",
           hc_pack, hc_send, hc_recv, hc_unpack,
           hc_sent, hc_recvd, hc_peers, hc_sendcalls, hc_recvcalls,
           (size_t)BUFLEN * sizeof(dist_data),
           hc_t[HC_SAME_SOCK], hc_t[HC_CROSS_SOCK], hc_t[HC_OFF_NODE],
           hc_part[HC_SAME_SOCK], hc_part[HC_CROSS_SOCK], hc_part[HC_OFF_NODE],
           hc_pk[HC_SAME_SOCK], hc_pk[HC_CROSS_SOCK], hc_pk[HC_OFF_NODE]);

  /* Report min/max across tasks for each phase to detect outliers */
  {
    double my_times[7] = {t_keep, t_plan, t_bm_build, t_bm_xchg, t_filter, t_alltoall, t_hypercube};
    double min_times[7], max_times[7];
    MPI_Reduce(my_times, min_times, 7, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(my_times, max_times, 7, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!ThisTask)
    {
      const char *labels[7] = {"keep_data", "plan+gather", "bitmap build",
                               "bitmap xchg", "Fmax filter", "alltoall cnt", "hypercube"};
      printf("  distribute_alltoall min/max across %d tasks:\n", NTasks);
      for (int ph = 0; ph < 7; ph++)
        printf("    %-14s  min=%10.3f  max=%10.3f  (spread=%.1fx)\n",
               labels[ph], min_times[ph], max_times[ph],
               min_times[ph] > 0.001 ? max_times[ph] / min_times[ph] : 0.0);
    }
  }

  /* ---- Overflow check + finalize ---- */
  {
    unsigned long long accepted = frag_offset - before_recv;
    unsigned long long cap_left =
        (before_recv >= (unsigned long long)subbox.Nalloc)
            ? 0ULL
            : (unsigned long long)subbox.Nalloc - before_recv;

    if (accepted > cap_left)
    {
      printf("WARNING on task %d: distribute_alltoall accepted %llu particles but only %llu slots available\n",
             ThisTask, accepted, cap_left);
      fflush(stdout);
    }
  }

  subbox.Nstored = (frag_offset > (unsigned long long)subbox.Nalloc)
                       ? subbox.Nalloc
                       : frag_offset;
  subbox.Nneeded = frag_offset;

  /* ---- Cleanup (success path) ---- */
  if (dtype_committed)
    MPI_Type_free(&dist_data_type);
  free(recv_chunk);
  free(send_chunk);
  free(recvcounts);
  free(sendcounts);
  free(bm_recvbuf);
  free(bm_rdispls);
  free(plan);
#ifdef NODE_AWARE_DISTRIBUTE
  free(node_id);
#endif

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  return 0;

fail:
  if (dtype_committed)
    MPI_Type_free(&dist_data_type);
  free(recv_chunk);
  free(send_chunk);
  free(recvcounts);
  free(sendcounts);
  free(bm_recvbuf);
  free(bm_sendbuf);
  free(bm_rdispls);
  free(bm_sdispls);
  free(reqs);
  free(plan);
  free(all_subboxes);
  free(all_fftboxes);
#ifdef NODE_AWARE_DISTRIBUTE
  free(node_id);
#endif
  return 1;
#endif /* CLASSIC_FRAGMENTATION */
}

int intersection(int *fbox, int *sbox, int *ibox)
{

  unsigned int istart[3], istop[3], istart2[3], istop2[3], dim, Nint,
      stop1, stop2, this, off;
  unsigned int ISTARTx, ISTOPx, ISTARTy, ISTOPy, ISTARTz, ISTOPz, ax, ay, az;

  /* intersection of the two boxes is considered dimension by dimension */
  Nint = 1;
  for (dim = 0; dim < 3; dim++)
  {
    /* in case, fix negative starting point */
    if (sbox[dim] < 0)
      sbox[dim] += MyGrids[0].GSglobal[dim];

    /* first stopping point for subbox is at most the global box edge */
    stop1 = fbox[dim] + fbox[dim + 3];
    if (sbox[dim] + sbox[dim + 3] > MyGrids[0].GSglobal[dim])
      stop2 = MyGrids[0].GSglobal[dim];
    else
      stop2 = sbox[dim] + sbox[dim + 3];

    /* intersection up to the global box edge */
    istart[dim] = (fbox[dim] > sbox[dim] ? fbox[dim] : sbox[dim]);
    istop[dim] = (stop1 < stop2 ? stop1 : stop2);

    /* if the subbox goes beyond the global box edge,
 apply PBCs to the other segment and check the intersection */
    if ((stop2 = sbox[dim] + sbox[dim + 3]) > MyGrids[0].GSglobal[dim])
    {
      stop2 = stop2 % MyGrids[0].GSglobal[dim];
      istart2[dim] = (fbox[dim] > 0 ? fbox[dim] : 0);
      istop2[dim] = (stop1 < stop2 ? stop1 : stop2);
    }
    else
    {
      istart2[dim] = 1;
      istop2[dim] = 0;
    }

    /* this dimension contributes 0, 1 or 2 */
    Nint *= (istart[dim] < istop[dim]) + (istart2[dim] < istop2[dim]);
  }

  /* store all intersections, looping on the two options for each dimension */
  if (Nint)
  {
    this = 0;
    for (ax = 0; ax < 2; ax++)
    {
      if (ax)
      {
        ISTARTx = istart[0];
        ISTOPx = istop[0];
      }
      else
      {
        ISTARTx = istart2[0];
        ISTOPx = istop2[0];
      }
      for (ay = 0; ay < 2; ay++)
      {
        if (ay)
        {
          ISTARTy = istart[1];
          ISTOPy = istop[1];
        }
        else
        {
          ISTARTy = istart2[1];
          ISTOPy = istop2[1];
        }
        for (az = 0; az < 2; az++)
        {
          if (az)
          {
            ISTARTz = istart[2];
            ISTOPz = istop[2];
          }
          else
          {
            ISTARTz = istart2[2];
            ISTOPz = istop2[2];
          }

          if ((ISTARTx < ISTOPx) & (ISTARTy < ISTOPy) & (ISTARTz < ISTOPz))
          {
            off = this * 6;
            ibox[off] = ISTARTx;
            ibox[1 + off] = ISTARTy;
            ibox[2 + off] = ISTARTz;
            ibox[3 + off] = ISTOPx - ISTARTx;
            ibox[4 + off] = ISTOPy - ISTARTy;
            ibox[5 + off] = ISTOPz - ISTARTz;
            this++;
          }
        }
      }
    }
  }

#ifdef DEBUG
  fprintf(DBGFD, "INTERSECTION\n");
  fprintf(DBGFD, "Task %d, fft box:        %d %d %d   %d %d %d\n",
          ThisTask, fbox[0], fbox[1], fbox[2], fbox[3], fbox[4], fbox[5]);
  fprintf(DBGFD, "         subvolume:      %d %d %d   %d %d %d\n",
          sbox[0], sbox[1], sbox[2], sbox[3], sbox[4], sbox[5]);
  for (this = 0; this < Nint; this++)
  {
    off = this * 6;
    fprintf(DBGFD, "         intersection %d: %d %d %d   %d %d %d\n",
            this, ibox[off], ibox[1 + off], ibox[2 + off], ibox[3 + off], ibox[4 + off], ibox[5 + off]);
  }
  if (!Nint)
    fprintf(DBGFD, "        no intersections\n");
#endif

  /* THE precondition of the index arithmetic, checked where the boxes are
     CREATED instead of assumed where they are consumed.  fft_space_index()
     and subbox_space_index_at() drop a modulo per dimension on the strength
     of it: every returned box must lie inside the global grid.

     Cost: three compares per returned box, a few hundred times per run, next
     to nothing -- as against 671 million cells per rank that no longer pay a
     division.  It stays in production builds on purpose: an assert() would
     vanish under -DNDEBUG one day and take the guarantee with it.

     This also verifies, through the normalisation at the top of this
     function, that -GSglobal < stabl < GSglobal: `sbox` arrives as the
     sub-box {stabl, Lgwbl} and a stabl outside that range would still be
     negative here. */
  for (this = 0; this < Nint; this++)
    for (int d = 0; d < 3; d++)
    {
      int lo = ibox[this * 6 + d], len = ibox[this * 6 + 3 + d];
      ptrdiff_t G = MyGrids[0].GSglobal[d];
      if (lo < 0 || (ptrdiff_t)lo + len > G || sbox[d] < 0 || (ptrdiff_t)sbox[d] >= G)
      {
        printf("ERROR on task %d: intersection() produced a box outside the grid: "
               "d=%d start=%d length=%d sbox=%d GSglobal=%td\n",
               ThisTask, d, lo, len, sbox[d], G);
        printf("       The index arithmetic of the redistribution relies on\n");
        printf("       0 <= start and start+length <= GSglobal and 0 <= sbox < GSglobal.\n");
        fflush(stdout);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }

  return Nint;
}

int send_data(int *mybox, int target)
{
  /* This routine sends the content of a box to a target task.
     Communication is divided in these stages:
     1) the sender communicates the start and length of its box,
     2) the sender receives the start and the length of the needed box,
     3) intersection of the sender and target boxes is computed
     4) if there is an intersection the sender receives a map of needed particles
     5) the sender loops on particles and sends them in chunks of size BUFLEN
  */
#ifndef CLASSIC_FRAGMENTATION
  unsigned int *map, mapl;
#endif
  unsigned int size, bufcount;
  int targetbox[6], interbox[48], i, Nint, box, off;
  MPI_Status status;

  MPI_Send(mybox, 6, MPI_INT, target, 0, MPI_COMM_WORLD);
  MPI_Recv(targetbox, 6, MPI_INT, target, 0, MPI_COMM_WORLD, &status);

  /* up to 8 intersections of the two boxes */
  Nint = intersection(mybox, targetbox, interbox);
  for (box = 0; box < Nint; box++)
  {
    off = box * 6;
    size = interbox[3 + off] * interbox[4 + off] * interbox[5 + off];

#ifdef DEBUG
    fprintf(DBGFD, "Task %d will send this box: %d %d %d -- %d %d %d\n",
            ThisTask, interbox[0 + off], interbox[1 + off], interbox[2 + off],
            interbox[3 + off], interbox[4 + off], interbox[5 + off]);
#endif

#ifndef CLASSIC_FRAGMENTATION
    /* receive the map of needed particles */
    mapl = distmap_length(size);
    map = (unsigned int *)calloc(mapl, sizeof(unsigned int));

    /* the receiver has built its map and is sending it */
    MPI_Recv(map, mapl, MPI_INT, target, 0, MPI_COMM_WORLD, &status);

    /* updates the map and sends it back to the target */
    update_distmap(map, interbox + off);
    MPI_Send(map, mapl, MPI_INT, target, 0, MPI_COMM_WORLD);
#endif

    /* load particles on the buffer and send them to the target */
    bufcount = 0;
    for (i = 0; i < size; i++)
    {
#ifndef CLASSIC_FRAGMENTATION
      if (get_distmap_bit(map, i))
#endif
      {
        memcpy(&comm_buffer[bufcount], &products[fft_space_index(i, interbox + off)], sizeof(product_data));

        bufcount++;
      }
      if (bufcount == BUFLEN)
      {
#ifdef DEBUG
        fprintf(DBGFD, "...sending %d products to Task %d... %d\n", bufcount, target, (int)sizeof(product_data));
        if (bufcount < 10)
        {
          for (int u = 0; u < bufcount; u++)
            fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
          fprintf(DBGFD, "\n");
        }
        else
        {
          for (int u = 0; u < 5; u++)
            fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
          fprintf(DBGFD, " ... ");
          for (int u = bufcount - 5; u < bufcount; u++)
            fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
          fprintf(DBGFD, "\n");
        }
#endif
        MPI_Send(&bufcount, 1, MPI_INT, target, 0, MPI_COMM_WORLD);
        MPI_Send(comm_buffer, bufcount * sizeof(product_data), MPI_BYTE, target, 0, MPI_COMM_WORLD);
        bufcount = 0;
      }
    }

    if (bufcount)
    {
#ifdef DEBUG
      fprintf(DBGFD, "...sending %d products to Task %d...\n", bufcount, target);
      if (bufcount < 10)
      {
        for (int u = 0; u < bufcount; u++)
          fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
        fprintf(DBGFD, "\n");
      }
      else
      {
        for (int u = 0; u < 5; u++)
          fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
        fprintf(DBGFD, " ... ");
        for (int u = bufcount - 5; u < bufcount; u++)
          fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
        fprintf(DBGFD, "\n");
      }
#endif
      MPI_Send(&bufcount, 1, MPI_INT, target, 0, MPI_COMM_WORLD);
      MPI_Send(comm_buffer, bufcount * sizeof(product_data), MPI_BYTE, target, 0, MPI_COMM_WORLD);
    }

#ifndef CLASSIC_FRAGMENTATION
    free(map);
#endif
  }

  /* done */
  return 0;
}

int recv_data(int *mybox, int sender)
{
  /* This routine receives the content of a box from a sender task.
     Communication is divided in these stages:
     1) the target receives the start and length of sender box,
     2) the target sends the start and the length of its box,
     3) intersection of the sender and target boxes is computed
     4) if there is an intersection the target sends a map of needed particles
     5) the target loops on particles and receives them in chunks of size BUFLEN
  */
#ifndef CLASSIC_FRAGMENTATION
  unsigned int *map, mapl;
  int nstore;
#endif
  unsigned int size, nsent, boff, expected, received;
  int senderbox[6], interbox[48], i, Nint, box;
  MPI_Status status;

  MPI_Recv(senderbox, 6, MPI_INT, sender, 0, MPI_COMM_WORLD, &status);
  MPI_Send(mybox, 6, MPI_INT, sender, 0, MPI_COMM_WORLD);

  /* up to 8 intersections of the two boxes */
  Nint = intersection(senderbox, mybox, interbox);
  for (box = 0; box < Nint; box++)
  {
    boff = box * 6;
    size = interbox[3 + boff] * interbox[4 + boff] * interbox[5 + boff];

#ifdef DEBUG
    fprintf(DBGFD, "Task %d will receive this box: %d %d %d -- %d %d %d\n",
            ThisTask, interbox[0 + boff], interbox[1 + boff], interbox[2 + boff],
            interbox[3 + boff], interbox[4 + boff], interbox[5 + boff]);
#endif

#ifndef CLASSIC_FRAGMENTATION
    /* send the map of needed particles */
    mapl = distmap_length(size);
    map = (unsigned int *)calloc(mapl, sizeof(unsigned int));

    /* constructs the map for the intersection and send it to the sender */
    build_distmap(map, interbox + boff);
    MPI_Send(map, mapl, MPI_INT, sender, 0, MPI_COMM_WORLD);

    /* map is nulled before getting it back */
    memset(map, 0, mapl * sizeof(unsigned int));

    /* the map is updated by the sender and sent back */
    MPI_Recv(map, mapl, MPI_INT, sender, 0, MPI_COMM_WORLD, &status);

    /* record positions of particles that will be stored
 and count how many particles will be sent */
    int off = frag_offset;
    int count = frag_offset;

    for (i = 0; i < size; i++)
      if (get_distmap_bit(map, i))
      {
        ++count;
        if (off < subbox.Nalloc)
          frag_pos[off++] = subbox_space_index(i, interbox + boff);
      }

    expected = count - frag_offset;
#else
    expected = size;
#endif

    /* receive particles */
    received = 0;

    if (expected)
    {

      do
      {

        MPI_Recv(&nsent, 1, MPI_INT, sender, 0, MPI_COMM_WORLD, &status);
        MPI_Recv(comm_buffer, nsent * sizeof(product_data), MPI_BYTE, sender, 0, MPI_COMM_WORLD, &status);
#ifdef DEBUG
        fprintf(DBGFD, "...receiving %d products from Task %d... %d\n", nsent, sender, (int)sizeof(product_data));
        if (nsent < 10)
        {
          for (int u = 0; u < nsent; u++)
            fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
          fprintf(DBGFD, "\n");
        }
        else
        {
          for (int u = 0; u < 5; u++)
            fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
          fprintf(DBGFD, " ... ");
          for (int u = nsent - 5; u < nsent; u++)
            fprintf(DBGFD, "  %f  ", comm_buffer[u].Fmax);
          fprintf(DBGFD, "\n");
        }
#endif

#ifdef CLASSIC_FRAGMENTATION
        for (i = 0; i < nsent; i++)
          memcpy(&frag[subbox_space_index(i + received, interbox + boff)], &comm_buffer[i], sizeof(product_data));
#else
        if (frag_offset + nsent < subbox.Nalloc)
          nstore = nsent;
        else
          nstore = (long long)subbox.Nalloc - (long long)frag_offset;

        for (i = 0; i < nstore; i++)
          memcpy(&frag[frag_offset + i], &comm_buffer[i], sizeof(product_data));
        frag_offset += nsent;
#endif
        received += nsent;

      } while (received < expected);
    }

#ifndef CLASSIC_FRAGMENTATION
    free(map);
#endif
  }

  /* done */
  return 0;
}

int keep_data(int *fft_box, int *sub_box, double *t3)
{
  /* this routine transfers products from the fft space to the subbox space.

     t3, when not NULL, collects the time of the THREE passes this function
     makes over the cells of each intersection box: build_distmap(),
     update_distmap() and the copy loop.  It exists because the split between
     them could until now only be DEDUCED from the remote half's timers
     (t_bm_build, t_filter), which measure the same two routines on different
     volumes; and twice in this project a deduction of that kind turned out
     wrong by a factor of several.  omp_get_wtime(), not MPI_Wtime(), for the
     reason given in distribute_local(): worker threads do not call MPI. */

#ifndef CLASSIC_FRAGMENTATION
  unsigned int *map, mapl;
#endif
  int interbox[48], i, Nint, box, off;
  unsigned int size;

  Nint = intersection(fft_box, sub_box, interbox);
  for (box = 0; box < Nint; box++)
  {
    off = box * 6;
    size = interbox[3 + off] * interbox[4 + off] * interbox[5 + off];

#ifdef DEBUG
    fprintf(DBGFD, "Task %d will keep this box: %d %d %d -- %d %d %d\n",
            ThisTask, interbox[0 + off], interbox[1 + off], interbox[2 + off], interbox[3 + off], interbox[4 + off], interbox[5 + off]);
#endif

#ifdef CLASSIC_FRAGMENTATION
    /* copy data */
    for (i = 0; i < size; i++)
      memcpy(&frag[subbox_space_index(i, interbox + off)],
             &products[fft_space_index(i, interbox + off)], sizeof(product_data));
#else

    /* map of needed particles */
    mapl = distmap_length(size);
    map = (unsigned int *)calloc(mapl, sizeof(unsigned int));

    double tp = (t3 ? omp_get_wtime() : 0.0);
    build_distmap(map, interbox + off);
    if (t3)
    {
      double now = omp_get_wtime();
      t3[0] += now - tp;
      tp = now;
    }

    update_distmap(map, interbox + off);
    if (t3)
    {
      double now = omp_get_wtime();
      t3[1] += now - tp;
      tp = now;
    }

    /* copy data */
    for (i = 0; i < size; i++)
    {
      if (get_distmap_bit(map, i))
      {
        if (frag_offset < subbox.Nalloc)
        {
          frag_pos[frag_offset] = subbox_space_index(i, interbox + off);
          memcpy(&frag[frag_offset],
                 &products[fft_space_index(i, interbox + off)], sizeof(product_data));
        }
        ++frag_offset;
      }
    }
    if (t3)
      t3[2] += omp_get_wtime() - tp;
    free(map);
#endif
  }

  return 0;
}

unsigned int fft_space_index(unsigned int pos, int *box)
{
  /* here we move:
     (1) from index i to the relative position of the point in intersection,
     (2) from that to global position without PBCs,
     (3) then we impose PBCs
     (4) then we compute the position in the local FFT box
     (5) and finally we compute the local particle index
     (these are the logical steps, formulas are more compact)
  */

  unsigned int ip, jp, kp;

  INDEX_TO_COORD(pos, ip, jp, kp, (box + 3));

  /* The three `% GSglobal` that used to sit here were the IDENTITY, and cost
     three 64-bit integer divisions per cell -- 24 cycles each on Skylake --
     on 671 million cells per rank per run at 320^3 on (R=4,T=8).

     Why they are the identity: intersection() (this file) returns only boxes
     with 0 <= box[d] and box[d] + box[d+3] <= GSglobal[d], so ip < box[3]
     gives ip + box[0] < GSglobal[_x_] and the modulo has nothing to do.  The
     precondition is now CHECKED where it is created, at the end of
     intersection(), not assumed where it is consumed.

     The (ptrdiff_t) casts are not decoration.  `ip` is unsigned int and
     `box[]` is int, so without them `(ip + box[0]) - GSstart[_x_]` would be
     evaluated in unsigned int and wrap; here GSstart is a ptrdiff_t and would
     force the promotion anyway, but subbox_space_index_at() has no such luck
     and the two must read alike. */
  ptrdiff_t fx = (ptrdiff_t)ip + box[0] - MyGrids[0].GSstart[_x_];
  ptrdiff_t fy = (ptrdiff_t)jp + box[1] - MyGrids[0].GSstart[_y_];
  ptrdiff_t fz = (ptrdiff_t)kp + box[2] - MyGrids[0].GSstart[_z_];

#ifdef FRAG_CHECK_INDEX
  {
    unsigned int was = COORD_TO_INDEX((ip + box[0]) % MyGrids[0].GSglobal[_x_] - MyGrids[0].GSstart[_x_],
                                      (jp + box[1]) % MyGrids[0].GSglobal[_y_] - MyGrids[0].GSstart[_y_],
                                      (kp + box[2]) % MyGrids[0].GSglobal[_z_] - MyGrids[0].GSstart[_z_],
                                      MyGrids[0].GSlocal);
    unsigned int now = (unsigned int)COORD_TO_INDEX(fx, fy, fz, MyGrids[0].GSlocal);
    if (was != now)
    {
      printf("ERROR task %d: fft_space_index mismatch pos=%u box=(%d,%d,%d %d,%d,%d) old=%u new=%u\n",
             ThisTask, pos, box[0], box[1], box[2], box[3], box[4], box[5], was, now);
      fflush(stdout);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
#endif

  return (unsigned int)COORD_TO_INDEX(fx, fy, fz, MyGrids[0].GSlocal);
}

/* The same index, with the sub-box geometry passed IN instead of read from
   the global `subbox`.  It exists because `subbox` is threadprivate
   (pinocchio.h:579): inside the omp region of build_distmap() a worker thread
   does not have the bound sub-box, so stabl[] and Lgwbl[] must be read before
   the region and handed over.  One formula, two entry points, so the two can
   never drift apart. */
static unsigned int subbox_space_index_at(unsigned int pos, const int *box,
                                          const int *stabl, const int *Lgwbl)
{
  unsigned int ip, jp, kp;

  INDEX_TO_COORD(pos, ip, jp, kp, (box + 3)); /* coords within the intersection */

  /* SIX 64-bit modulos per cell became none, in two independent steps.

     (1) The INNER `% GSglobal` is the identity, by the precondition that
     intersection() now checks: ip + box[_x_] < GSglobal[_x_].

     (2) The OUTER one is a modulo of a value that cannot be far out of range.
     With v = ip + box[_x_] in [0, G) and |stabl| < G -- the second half of
     what intersection() checks -- t = v - stabl + G lies in [0, 3G), and over
     that interval two conditional subtractions ARE the modulo, exactly, for
     every value.  Two compares instead of 24 cycles.

     Note what this deliberately does NOT assume.  A tempting alternative is
     one constant offset per intersection box, on the grounds that
     intersection() splits at the periodic seam; it does not split at the seam
     of THIS mapping, and boxes whose image wraps inside them do occur -- e.g.
     box[1]=0, len=83, stabl=45, G=128, where the offset would be 83 and
     83+83 > 128.  Checked and found: 40 such boxes over three of seven
     configurations at 64^3 and 128^3.  Conditional subtraction has no such
     hole: it is exact for any t in [0, 3G).

     The (ptrdiff_t) cast is load-bearing here.  `ip` is unsigned int and
     `box[]`/`stabl[]` are int: without it the subtraction is evaluated in
     unsigned int and wraps whenever stabl > ip + box[_x_], which happens on
     the wrapped segment of every sub-box with positive stabl, i.e. in
     production -- and since 2^32 mod 320 = 256, what comes out is a wrong
     index, not merely a different one. */
  const ptrdiff_t gx = MyGrids[0].GSglobal[_x_];
  const ptrdiff_t gy = MyGrids[0].GSglobal[_y_];
  const ptrdiff_t gz = MyGrids[0].GSglobal[_z_];

  ptrdiff_t sx = (ptrdiff_t)ip + box[_x_] - stabl[_x_] + gx;
  ptrdiff_t sy = (ptrdiff_t)jp + box[_y_] - stabl[_y_] + gy;
  ptrdiff_t sz = (ptrdiff_t)kp + box[_z_] - stabl[_z_] + gz;

  if (sx >= gx) sx -= gx;
  if (sx >= gx) sx -= gx;
  if (sy >= gy) sy -= gy;
  if (sy >= gy) sy -= gy;
  if (sz >= gz) sz -= gz;
  if (sz >= gz) sz -= gz;

#ifdef FRAG_CHECK_INDEX
  {
    unsigned int was = COORD_TO_INDEX(((ip + box[_x_]) % gx - stabl[_x_] + gx) % gx,
                                      ((jp + box[_y_]) % gy - stabl[_y_] + gy) % gy,
                                      ((kp + box[_z_]) % gz - stabl[_z_] + gz) % gz,
                                      Lgwbl);
    unsigned int now = (unsigned int)COORD_TO_INDEX(sx, sy, sz, Lgwbl);
    if (was != now)
    {
      printf("ERROR task %d: subbox_space_index mismatch pos=%u box=(%d,%d,%d %d,%d,%d) "
             "stabl=(%d,%d,%d) old=%u new=%u\n",
             ThisTask, pos, box[0], box[1], box[2], box[3], box[4], box[5],
             stabl[_x_], stabl[_y_], stabl[_z_], was, now);
      fflush(stdout);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
#endif

  return (unsigned int)COORD_TO_INDEX(sx, sy, sz, Lgwbl);
}

unsigned int subbox_space_index(unsigned int pos, int *box)
{
  /* here we go
     (1) from index pos to relative position in intersection,
     (2) from that to global position, imposing PBCs,
     (3) then we compute the position in the local subbox, imposing PBCs again,
     (4) and finally the index */

  return subbox_space_index_at(pos, box, subbox.stabl, subbox.Lgwbl);
}

#ifndef CLASSIC_FRAGMENTATION
unsigned int distmap_length(unsigned int size)
{
  return size / UINTLEN + (size % UINTLEN != 0);
}

int get_distmap_bit(unsigned int *map, unsigned int pos)
{
  /* this operates on the map allocated for the distribution */
  /* gets the bit corresponding to position pos */
  unsigned int rem = pos % UINTLEN;
  return (map[pos / UINTLEN] & (1 << rem)) >> rem;
}

void set_distmap_bit(unsigned int *map, unsigned int pos, int value)
{
  /* this operates on the map allocated for the distribution */
  /* sets to 1 the bit corresponding to position pos */
  if (value)
    map[pos / UINTLEN] |= (1 << pos % UINTLEN);
  else
    map[pos / UINTLEN] &= ~(1 << pos % UINTLEN);
}

void build_distmap(unsigned int *map, int *box)
{
  /* the receiver builds the map used for distribution.

     ONE WORD per iteration, not one cell.  set_distmap_bit() is a
     read-modify-write of a 32-bit word, so two threads touching two cells of
     the same word would lose one of the two updates; a thread that owns the
     whole word cannot.  Every bit is then computed by the same expression as
     before and written at the same position, and the bits beyond `size` in
     the last word are preserved rather than zeroed, so the map is identical
     bit by bit to the cell-by-cell loop -- whatever the number of threads.

     Three things are read BEFORE the region on purpose, and all three are
     threadprivate (pinocchio.h:734-746), i.e. a worker thread does NOT
     inherit the value the encountering thread has:
       map_to_be_used  -> use_map
       frag_map / frag_map_update -> src   (what get_map_bit/get_mapup_bit read)
       subbox.stabl, subbox.Lgwbl -> passed to subbox_space_index_at()

     The two clauses on the pragma are not decoration either.
     num_threads(NFragThreads): the number of threads a rank has is the T of
     the parameter file, one per sub-box, not whatever OMP_NUM_THREADS says --
     the same rule the causal walk and the local half already follow, and the
     reason the acceptance test exercises the parallel path while pinning
     OMP_NUM_THREADS=1.  It also means the FRAG_OMP=NO build, where
     NFragThreads stays 1 (variables.c:41), opens no region at all.
     !omp_in_parallel(): update_distmap() -- same pattern -- is called from
     keep_data(), which already runs one thread per sub-box; with the default
     max-active-levels a nested region collapses to one thread anyway, but a
     routine whose result must be reproducible cannot depend on a default that
     OMP_NESTED can flip. */
  unsigned int size = box[3] * box[4] * box[5];
  size_t nwords = (size_t)distmap_length(size);
  const int use_map = map_to_be_used;
  const unsigned int *src = (use_map ? frag_map : frag_map_update);
  const int stabl[3] = {subbox.stabl[_x_], subbox.stabl[_y_], subbox.stabl[_z_]};
  const int Lgwbl[3] = {subbox.Lgwbl[_x_], subbox.Lgwbl[_y_], subbox.Lgwbl[_z_]};

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(NFragThreads) \
    if (NFragThreads > 1 && !omp_in_parallel())
#endif
  for (size_t w = 0; w < nwords; w++)
  {
    unsigned int base = (unsigned int)(w * UINTLEN);
    unsigned int last = (base + UINTLEN < size ? base + UINTLEN : size);
    unsigned int nbit = last - base;
    unsigned int mask = (nbit == UINTLEN ? ~0u : ((1u << nbit) - 1u));
    unsigned int acc = 0;

    for (unsigned int i = base; i < last; i++)
    {
      unsigned int q = subbox_space_index_at(i, box, stabl, Lgwbl);
      if ((src[q / UINTLEN] >> (q % UINTLEN)) & 1u)
        acc |= (1u << (i - base));
    }

    map[w] = (map[w] & ~mask) | acc;
  }
}

/* ---- The precomputed Fmax bitmap --------------------------------------
   update_distmap() used to test products[i].Fmax >= outputs.Flast cell by
   cell.  Fmax is 4 bytes inside a product_data that measures 112 with the
   default options -- TWO_LPT + THREE_LPT + SNAPSHOT (which adds zacc and
   group_ID) + RECOMPUTE_DISPLACEMENTS -- so every test dragged a
   64-byte cache line in to use 4 of its bytes -- and the test runs on EVERY
   cell of every intersection, on all the passes of the segment loop, while
   only a minority of those cells is ever copied.  At 320^3 on 4 ranks that
   was ~1.2 GB read per pass per rank to consult 75 MB of Fmax.

   The predicate is constant for the whole of fragment():
     - products[].Fmax is written only by compute_collapse_times(), which is
       called only from the smoothing loop of fmax.c;
     - outputs.Flast = outputs.F[outputs.n-1] is assigned once, in
       initialization.c;
   so it can be evaluated once into one bit per cell of the local FFT slab.
   That is total_local_size/8 bytes -- 0.98 MB per rank at 320^3 on 4 ranks,
   an eighth of a byte per particle against a budget of 650 -- and it is
   read-only for the rest of fragmentation, so the threads share it exactly
   as they share products[].

   The result is identical by construction: same predicate, same order, only
   evaluated earlier.  If the bitmap is not there, update_distmap() takes the
   old path, so the two can be compared. */

static unsigned int *fmaxmap = NULL;

int fmaxmap_build(void)
{
  unsigned int size = MyGrids[0].total_local_size;
  size_t nwords = (size_t)distmap_length(size);

  /* Rebuild unconditionally.  Keeping a bitmap found in place would be a
     trap the day fragment() is called twice: every error path of fragment()
     returns without calling fmaxmap_free(), so a failed first call would
     leave a bitmap behind and the second would silently reuse it. */
  fmaxmap_free();

  /* malloc(0) may return NULL on a conforming implementation, which would
     turn an empty slab into a spurious allocation failure. */
  fmaxmap = (unsigned int *)malloc((nwords ? nwords : 1) * sizeof(unsigned int));
  if (fmaxmap == NULL)
  {
    printf("ERROR on task %d: cannot allocate the Fmax bitmap, %zu bytes\n",
           ThisTask, nwords * sizeof(unsigned int));
    fflush(stdout);
    return 1;
  }

  /* One WORD per iteration, not one cell: set_distmap_bit() is a
     read-modify-write of a word, so splitting the cells among threads would
     have two of them writing the same word.  A word depends only on
     products[], so the bitmap does not depend on the number of threads. */
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t w = 0; w < nwords; w++)
  {
    unsigned int acc = 0;
    unsigned int base = (unsigned int)(w * UINTLEN);
    unsigned int last = (base + UINTLEN < size ? base + UINTLEN : size);
    for (unsigned int i = base; i < last; i++)
      if (products[i].Fmax >= outputs.Flast)
        acc |= (1u << (i - base));
    fmaxmap[w] = acc;
  }

  return 0;
}

void fmaxmap_free(void)
{
  if (fmaxmap != NULL)
  {
    free(fmaxmap);
    fmaxmap = NULL;
  }
}

void update_distmap(unsigned int *map, int *box)
{
  /* ONE WORD per iteration, for the reason given at build_distmap().  Here it
     is even simpler to see that nothing changes: the new value of bit i
     depends only on the OLD value of bit i and on read-only state, so
     computing a whole word before storing it gives the same word the
     cell-by-cell read-modify-write gave.  Bits beyond `size` in the last word
     are left exactly as they were, as the old loop left them.

     Everything this loop reads besides `map` is shared, not threadprivate:
     products[], outputs.Flast, MyGrids[0] (inside fft_space_index) and the
     Fmax bitmap.  So, unlike build_distmap(), there is nothing to hoist.
     The two clauses on the pragma mean what they mean there. */
  unsigned int size = box[3] * box[4] * box[5];
  size_t nwords = (size_t)distmap_length(size);
  unsigned int *fm = fmaxmap; /* hoisted out of the loop on purpose */

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(NFragThreads) \
    if (NFragThreads > 1 && !omp_in_parallel())
#endif
  for (size_t w = 0; w < nwords; w++)
  {
    unsigned int base = (unsigned int)(w * UINTLEN);
    unsigned int last = (base + UINTLEN < size ? base + UINTLEN : size);
    unsigned int nbit = last - base;
    unsigned int mask = (nbit == UINTLEN ? ~0u : ((1u << nbit) - 1u));
    unsigned int word = map[w];
    unsigned int keep = 0;

    if (fm != NULL)
    {
      for (unsigned int i = base; i < last; i++)
        if (((word >> (i - base)) & 1u) &&
            get_distmap_bit(fm, fft_space_index(i, box)))
          keep |= (1u << (i - base));
    }
    else
    {
      for (unsigned int i = base; i < last; i++)
        if (((word >> (i - base)) & 1u) &&
            products[fft_space_index(i, box)].Fmax >= outputs.Flast)
          keep |= (1u << (i - base));
    }

    map[w] = (word & ~mask) | keep;
  }
}

#endif

#ifdef SNAPSHOT
/* distribution of zacc back to the FFT space */

typedef struct
{
  unsigned int pos;
  PRODFLOAT zacc;
  int group_ID;
} back_data;
back_data *back_buffer;

int keep_data_back(int *);
int send_data_back(int);
int recv_data_back(int *, int);

int distribute_back_alltoall(void)
{
  /* Distributes accretion times from sub-volumes to FFT-space
     using a single MPI_Alltoallv instead of explicit pairwise sends.
   */

  int my_fft_box[6];
  int This = ThisTask;
  size_t ntasks;

  if (get_task_count_size(&ntasks))
    return 1;

  /* This defines the box that the task possesses in the FFT space */
  my_fft_box[0] = MyGrids[0].GSstart[_x_];
  my_fft_box[1] = MyGrids[0].GSstart[_y_];
  my_fft_box[2] = MyGrids[0].GSstart[_z_];
  my_fft_box[3] = MyGrids[0].GSlocal[_x_];
  my_fft_box[4] = MyGrids[0].GSlocal[_y_];
  my_fft_box[5] = MyGrids[0].GSlocal[_z_];

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  /* Local intersection work, as before */
  if (keep_data_back(my_fft_box))
    return 1;

  /* back_buffer is no longer used for communication, but may still be
     needed elsewhere, so keep allocation for compatibility. */
  back_buffer = (back_data *)calloc(BUFLEN, sizeof(back_data));
  if (back_buffer == NULL)
  {
    printf("ERROR on task %d: could not allocate back_buffer in distribute_back_alltoall\n", This);
    fflush(stdout);
    return 1;
  }

  /* ------------------------------------------------------------------
   * 0) Gather all FFT boxes from all tasks
   * ------------------------------------------------------------------ */

  int *all_boxes = (int *)malloc(6 * ntasks * sizeof(int));
  if (all_boxes == NULL)
  {
    printf("ERROR on task %d: could not allocate all_boxes\n", This);
    fflush(stdout);
    free(back_buffer);
    return 1;
  }

  MPI_Allgather(my_fft_box, 6, MPI_INT,
                all_boxes, 6, MPI_INT,
                MPI_COMM_WORLD);

  /* ------------------------------------------------------------------
   * 1) Count how many back_data entries go to each destination
   * ------------------------------------------------------------------ */

  int *sendcounts = (int *)calloc(ntasks, sizeof(int));
  int *recvcounts = (int *)calloc(ntasks, sizeof(int));
  int *sdispls = (int *)calloc(ntasks, sizeof(int));
  int *rdispls = (int *)calloc(ntasks, sizeof(int));

  if (!sendcounts || !recvcounts || !sdispls || !rdispls)
  {
    printf("ERROR on task %d: could not allocate count/displs arrays\n", This);
    fflush(stdout);
    free(back_buffer);
    free(all_boxes);
    free(sendcounts);
    free(recvcounts);
    free(sdispls);
    free(rdispls);
    return 1;
  }

  int iz, ibox, jbox, kbox;

  for (iz = 0; iz < subbox.Nstored; iz++)
  {
#ifdef CLASSIC_FRAGMENTATION
    INDEX_TO_COORD(iz, ibox, jbox, kbox, subbox.Lgwbl);
#else
    INDEX_TO_COORD(frag_pos[iz], ibox, jbox, kbox, subbox.Lgwbl);
#endif

    int core_particle =
        (ibox >= subbox.safe[_x_] && ibox < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
         jbox >= subbox.safe[_y_] && jbox < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
         kbox >= subbox.safe[_z_] && kbox < subbox.Lgwbl[_z_] - subbox.safe[_z_]);

#ifdef MASS_MAPS_FILTER_UNCOLLAPSED
    int good_particle = (core_particle || frag[iz].zacc > (PRODFLOAT)-0.5);
#else
    int good_particle = core_particle;
#endif

    /* Global box frame, as in send_data_back */
    ibox = (ibox + subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_];
    jbox = (jbox + subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_];
    kbox = (kbox + subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_];

    if (!good_particle)
      continue;

    /* Find destination rank whose FFT box contains this cell */
    for (int dest = 0; dest < NTasks; dest++)
    {
      int *box = &all_boxes[6 * dest];

      if (ibox >= box[0] && ibox < box[0] + box[3] &&
          jbox >= box[1] && jbox < box[1] + box[4] &&
          kbox >= box[2] && kbox < box[2] + box[5])
      {
        sendcounts[dest] += 1;
        /* Assume non-overlapping domain, so break after first match */
        break;
      }
    }
  }

  /* ------------------------------------------------------------------
   * 2) Exchange counts so every rank knows recvcounts
   * ------------------------------------------------------------------ */

  MPI_Alltoall(sendcounts, 1, MPI_INT,
               recvcounts, 1, MPI_INT,
               MPI_COMM_WORLD);

  /* ------------------------------------------------------------------
   * 3) Build displacements and allocate send/recv buffers
   * ------------------------------------------------------------------ */

  int total_send = 0;
  int total_recv = 0;

  for (int r = 0; r < NTasks; r++)
  {
    sdispls[r] = total_send;
    total_send += sendcounts[r];

    rdispls[r] = total_recv;
    total_recv += recvcounts[r];
  }

  back_data *sendbuf = NULL;
  back_data *recvbuf = NULL;

  if (total_send > 0)
  {
    sendbuf = (back_data *)malloc((size_t)total_send * sizeof(back_data));
    if (sendbuf == NULL)
    {
      printf("ERROR on task %d: could not allocate sendbuf\n", This);
      fflush(stdout);
      free(back_buffer);
      free(all_boxes);
      free(sendcounts);
      free(recvcounts);
      free(sdispls);
      free(rdispls);
      return 1;
    }
  }

  if (total_recv > 0)
  {
    recvbuf = (back_data *)malloc((size_t)total_recv * sizeof(back_data));
    if (recvbuf == NULL)
    {
      printf("ERROR on task %d: could not allocate recvbuf\n", This);
      fflush(stdout);
      free(back_buffer);
      free(all_boxes);
      free(sendbuf);
      free(sendcounts);
      free(recvcounts);
      free(sdispls);
      free(rdispls);
      return 1;
    }
  }

  /* ------------------------------------------------------------------
   * 4) Pack data into sendbuf grouped by destination
   * ------------------------------------------------------------------ */

  int *offset = (int *)calloc(ntasks, sizeof(int));
  if (!offset)
  {
    printf("ERROR on task %d: could not allocate offset array\n", This);
    fflush(stdout);
    free(back_buffer);
    free(all_boxes);
    free(sendbuf);
    free(recvbuf);
    free(sendcounts);
    free(recvcounts);
    free(sdispls);
    free(rdispls);
    return 1;
  }

  for (int r = 0; r < NTasks; r++)
    offset[r] = sdispls[r];

  for (iz = 0; iz < subbox.Nstored; iz++)
  {
#ifdef CLASSIC_FRAGMENTATION
    INDEX_TO_COORD(iz, ibox, jbox, kbox, subbox.Lgwbl);
#else
    INDEX_TO_COORD(frag_pos[iz], ibox, jbox, kbox, subbox.Lgwbl);
#endif

    int core_particle =
        (ibox >= subbox.safe[_x_] && ibox < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
         jbox >= subbox.safe[_y_] && jbox < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
         kbox >= subbox.safe[_z_] && kbox < subbox.Lgwbl[_z_] - subbox.safe[_z_]);

#ifdef MASS_MAPS_FILTER_UNCOLLAPSED
    int good_particle = (core_particle || frag[iz].zacc > (PRODFLOAT)-0.5);
#else
    int good_particle = core_particle;
#endif

    ibox = (ibox + subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_];
    jbox = (jbox + subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_];
    kbox = (kbox + subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_];

    if (!good_particle)
      continue;

    for (int dest = 0; dest < NTasks; dest++)
    {
      int *box = &all_boxes[6 * dest];

      if (ibox >= box[0] && ibox < box[0] + box[3] &&
          jbox >= box[1] && jbox < box[1] + box[4] &&
          kbox >= box[2] && kbox < box[2] + box[5])
      {
        int pos = COORD_TO_INDEX(ibox - box[0],
                                 jbox - box[1],
                                 kbox - box[2],
                                 (box + 3));

        int idx = offset[dest]++;

        sendbuf[idx].pos = pos;
        sendbuf[idx].zacc = frag[iz].zacc;
        sendbuf[idx].group_ID = frag[iz].group_ID;

        /* Assume non-overlapping domain */
        break;
      }
    }
  }

  free(offset);
  free(all_boxes);

  /* ------------------------------------------------------------------
   * 5) Perform the all-to-all variable-size exchange
   *    Use an MPI datatype matching back_data so counts/displs are in elements
   * ------------------------------------------------------------------ */

  MPI_Datatype back_data_type;
  MPI_Type_contiguous((int)sizeof(back_data), MPI_BYTE, &back_data_type);
  MPI_Type_commit(&back_data_type);

  MPI_Alltoallv(sendbuf, sendcounts, sdispls, back_data_type,
                recvbuf, recvcounts, rdispls, back_data_type,
                MPI_COMM_WORLD);

  MPI_Type_free(&back_data_type);

  /* ------------------------------------------------------------------
   * 6) Consume received data: same as recv_data_back inner loop
   * ------------------------------------------------------------------ */

  for (int i = 0; i < total_recv; i++)
  {
    unsigned int pos = recvbuf[i].pos;

    /* Existing local state (may have been filled by keep_data_back) */
    PRODFLOAT local_zacc = products[pos].zacc;
    int local_gid = products[pos].group_ID;

    /* Incoming state from another task */
    PRODFLOAT incoming_zacc = recvbuf[i].zacc;
    int incoming_gid = recvbuf[i].group_ID;

    /* ZACC:
       - Do not allow an incoming "unset" value (<= -0.5) to erase a local
         collapse tag (> -0.5).
       - Only fill a collapse time if the local value is still unset. */
    if (local_zacc <= (PRODFLOAT)-0.5 && incoming_zacc > (PRODFLOAT)-0.5)
      products[pos].zacc = incoming_zacc;

    /* group_ID:
       - Do not demote a local halo membership (>FILAMENT) to FILAMENT/none
         (<=FILAMENT) based on a ghost view.
       - Otherwise accept the incoming value. */
    if (!(local_gid > FILAMENT && incoming_gid <= FILAMENT))
      products[pos].group_ID = incoming_gid;
  }

  /* ------------------------------------------------------------------
   * Cleanup
   * ------------------------------------------------------------------ */

  free(recvbuf);
  free(sendbuf);
  free(sendcounts);
  free(recvcounts);
  free(sdispls);
  free(rdispls);

  free(back_buffer);

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  return 0;
}

int my_distribute_back(void)
{
  /* Distributes accretion times from sub-volumes to fft-space */

  int my_fft_box[6];
  int This = ThisTask;

  /* this defines the box that the task possesses in the FFT space */
  my_fft_box[0] = MyGrids[0].GSstart[_x_];
  my_fft_box[1] = MyGrids[0].GSstart[_y_];
  my_fft_box[2] = MyGrids[0].GSstart[_z_];
  my_fft_box[3] = MyGrids[0].GSlocal[_x_];
  my_fft_box[4] = MyGrids[0].GSlocal[_y_];
  my_fft_box[5] = MyGrids[0].GSlocal[_z_];

  /* synchronize the tasks here (kept for drop-in compatibility) */
  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  /* store the data relative to the intersection of the fft box and subbox */
  if (keep_data_back(my_fft_box))
    return 1;

  back_buffer = (back_data *)calloc(BUFLEN, sizeof(back_data));
  if (back_buffer == NULL)
  {
    printf("ERROR on task %d: could not allocate back_buffer in my_distribute_back\n", This);
    fflush(stdout);
    return 1;
  }

  /* ---- pairwise all-to-all schedule via round-robin algorithm ----
   *
   * We build a "tournament" schedule over total_teams slots.
   * If NTasks is odd, we add a dummy team that never corresponds to a real rank.
   * In each round, every real rank is paired with at most one other real rank.
   * Across all rounds, each unordered pair (i, j) appears exactly once.
   */

  int total_teams = NTasks;
  int have_dummy = 0;
  int dummy_rank = -1;

  if (total_teams % 2 == 1)
  {
    /* add a dummy slot */
    total_teams++;
    have_dummy = 1;
    dummy_rank = NTasks; /* no real task has this rank */
  }

  int *team = (int *)malloc(total_teams * sizeof(int));
  if (team == NULL)
  {
    printf("ERROR on task %d: could not allocate team array in my_distribute_back\n", This);
    fflush(stdout);
    free(back_buffer);
    return 1;
  }

  /* initial arrangement: 0..NTasks-1, plus dummy if needed */
  for (int i = 0; i < NTasks; i++)
    team[i] = i;

  if (have_dummy)
    team[total_teams - 1] = dummy_rank;
  else
    team[total_teams - 1] = total_teams - 1; /* last is also a real rank */

  int n_rounds = total_teams - 1; /* standard for round-robin */

  for (int round = 0; round < n_rounds; round++)
  {
    int partner = -1;

    /* determine my partner in this round, if any */
    for (int i = 0; i < total_teams / 2; i++)
    {
      int a = team[i];
      int b = team[total_teams - 1 - i];

      /* skip any pair involving the dummy slot */
      if (have_dummy && (a == dummy_rank || b == dummy_rank))
        continue;

      if (a == This)
      {
        partner = b;
        break;
      }
      else if (b == This)
      {
        partner = a;
        break;
      }
    }

    if (partner >= 0 && partner < NTasks)
    {
      /* symmetric two-way exchange between This and partner
         order chosen by rank to avoid deadlocks with blocking MPI calls */

      if (This < partner)
      {
        /* first send, then receive */
        if (send_data_back(partner))
        {
          free(team);
          free(back_buffer);
          return 1;
        }

        if (recv_data_back(my_fft_box, partner))
        {
          free(team);
          free(back_buffer);
          return 1;
        }
      }
      else
      {
        /* first receive, then send */
        if (recv_data_back(my_fft_box, partner))
        {
          free(team);
          free(back_buffer);
          return 1;
        }

        if (send_data_back(partner))
        {
          free(team);
          free(back_buffer);
          return 1;
        }
      }
    }

    /* rotate teams (round-robin "circle method"):
       keep team[0] fixed, rotate team[1..total_teams-1] to the right by one */
    int last = team[total_teams - 1];
    for (int i = total_teams - 1; i > 1; i--)
      team[i] = team[i - 1];
    team[1] = last;
  }

  free(team);
  free(back_buffer);

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  return 0;
}

int distribute_back(void)
{
  /* Distributes accretion times from sub-volumes to fft-space */

  int my_fft_box[6];
  int log_ntask, bit, receiver, sender;

  /* this defines the box that the task possesses in the FFT space */
  my_fft_box[0] = MyGrids[0].GSstart[_x_];
  my_fft_box[1] = MyGrids[0].GSstart[_y_];
  my_fft_box[2] = MyGrids[0].GSstart[_z_];
  my_fft_box[3] = MyGrids[0].GSlocal[_x_];
  my_fft_box[4] = MyGrids[0].GSlocal[_y_];
  my_fft_box[5] = MyGrids[0].GSlocal[_z_];

  /* let's synchronize the tasks here */
  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  /* stores the data relative to the intersection of the fft box and subbox */
  if (keep_data_back(my_fft_box))
    return 1;

  back_buffer = (back_data *)calloc(BUFLEN, sizeof(back_data));
  if (back_buffer == 0x0)
  {
    printf("ERROR on task %d: could not allocate back_buffer in distribute_back\n", ThisTask);
    fflush(stdout);
    return 1;
  }

  /* hypercubic communication scheme */
  for (log_ntask = 0; log_ntask < 1000; log_ntask++)
    if (1 << log_ntask >= NTasks)
      break;

  /* loop on hypercube dimension */
  for (bit = 1; bit < 1 << log_ntask; bit++)
  {
    /* loop on tasks */
    for (sender = 0; sender < NTasks; sender++)
    {
      /* receiver task is computed with a bitwise xor */
      receiver = sender ^ bit;

      /* condition on sender and receiver */
      if (receiver < NTasks && sender < receiver)
      {

        /* the communication will be done
     first sender -> receiver and then receiver -> sender */

        if (ThisTask == sender)
          send_data_back(receiver);
        else if (ThisTask == receiver)
        {
          if (recv_data_back(my_fft_box, sender))
            return 1;
        }

        if (ThisTask == receiver)
          send_data_back(sender);
        else if (ThisTask == sender)
        {
          if (recv_data_back(my_fft_box, receiver))
            return 1;
        }
      }
    }
  }

  free(back_buffer);

  fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);

  return 0;
}

int keep_data_back(int *fft_box)
{
  /* this routine transfers products from the fft space to the subbox space */

  unsigned int ibox, jbox, kbox, good_particle, fftpos;

  /* find particles that are wanted by the receiver */
  for (int iz = 0; iz < subbox.Nstored; iz++)
  {
#ifdef CLASSIC_FRAGMENTATION
    INDEX_TO_COORD(iz, ibox, jbox, kbox, subbox.Lgwbl);
#else
    INDEX_TO_COORD(frag_pos[iz], ibox, jbox, kbox, subbox.Lgwbl);
#endif

    /* this is still in the subbox frame */
    unsigned int core_particle = (ibox >= subbox.safe[_x_] && ibox < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
                                  jbox >= subbox.safe[_y_] && jbox < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
                                  kbox >= subbox.safe[_z_] && kbox < subbox.Lgwbl[_z_] - subbox.safe[_z_]);

#ifdef MASS_MAPS_FILTER_UNCOLLAPSED
    /* For MASS_MAPS_FILTER_UNCOLLAPSED we also need collapse times for halo
       particles that lie in the boundary layer; otherwise only the subset
       inside the core region would be filtered out of the mass maps while
       PLC catalogs use full halo masses, causing small mass mismatches when
       BoundaryLayerFactor > 0.  Treat any fragment with a valid zacc as
       eligible, even if outside the core. */
    good_particle = (core_particle || frag[iz].zacc > (PRODFLOAT)-0.5);
#else
    good_particle = core_particle;
#endif

    /* global box frame */
    ibox = (ibox + subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_];
    jbox = (jbox + subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_];
    kbox = (kbox + subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_];

    if (good_particle &&
        ibox >= fft_box[0] && ibox < fft_box[0] + fft_box[3] &&
        jbox >= fft_box[1] && jbox < fft_box[1] + fft_box[4] &&
        kbox >= fft_box[2] && kbox < fft_box[2] + fft_box[5])
    {
      /* position in the fft domain */
      fftpos = COORD_TO_INDEX(ibox - fft_box[0], jbox - fft_box[1], kbox - fft_box[2], (fft_box + 3));
      products[fftpos].zacc = frag[iz].zacc;
      products[fftpos].group_ID = frag[iz].group_ID;
    }
  }

  return 0;
}

int send_data_back(int target)
{
  /* This routine sends the content of a box to a target task.
     Communication is divided in these stages:
     1) the sender communicates the start and length of its box,
     2) the sender receives the start and the length of the needed box,
     3) intersection of the sender and target boxes is computed
     4) if there is an intersection the sender receives a map of needed particles
     5) the sender loops on particles and sends them in chunks of size BUFLEN
  */
  int ibox, jbox, kbox, good_particle;
  int recv_box[6];
  MPI_Status status;

  MPI_Recv(recv_box, 6, MPI_INT, target, 0, MPI_COMM_WORLD, &status);

  int bufcount = 0;
  int sent = 0;

  /* find particles that are wanted by the receiver */
  for (int iz = 0; iz < subbox.Nstored; iz++)
  {
#ifdef CLASSIC_FRAGMENTATION
    INDEX_TO_COORD(iz, ibox, jbox, kbox, subbox.Lgwbl);
#else
    INDEX_TO_COORD(frag_pos[iz], ibox, jbox, kbox, subbox.Lgwbl);
#endif
    unsigned int core_particle = (ibox >= subbox.safe[_x_] && ibox < subbox.Lgwbl[_x_] - subbox.safe[_x_] &&
                                  jbox >= subbox.safe[_y_] && jbox < subbox.Lgwbl[_y_] - subbox.safe[_y_] &&
                                  kbox >= subbox.safe[_z_] && kbox < subbox.Lgwbl[_z_] - subbox.safe[_z_]);

#ifdef MASS_MAPS_FILTER_UNCOLLAPSED
    good_particle = (core_particle || frag[iz].zacc > (PRODFLOAT)-0.5);
#else
    good_particle = core_particle;
#endif

    /* global box frame */
    ibox = (ibox + subbox.stabl[_x_] + MyGrids[0].GSglobal[_x_]) % MyGrids[0].GSglobal[_x_];
    jbox = (jbox + subbox.stabl[_y_] + MyGrids[0].GSglobal[_y_]) % MyGrids[0].GSglobal[_y_];
    kbox = (kbox + subbox.stabl[_z_] + MyGrids[0].GSglobal[_z_]) % MyGrids[0].GSglobal[_z_];

    if (good_particle &&
        ibox >= recv_box[0] && ibox < recv_box[0] + recv_box[3] &&
        jbox >= recv_box[1] && jbox < recv_box[1] + recv_box[4] &&
        kbox >= recv_box[2] && kbox < recv_box[2] + recv_box[5])
    {
      /* position in the fft domain */
      back_buffer[bufcount].pos = COORD_TO_INDEX(ibox - recv_box[0], jbox - recv_box[1], kbox - recv_box[2], (recv_box + 3));
      back_buffer[bufcount].zacc = frag[iz].zacc;
      back_buffer[bufcount].group_ID = frag[iz].group_ID;

      ++bufcount;
      ++sent;

      if (bufcount == BUFLEN)
      {
        MPI_Send(&bufcount, 1, MPI_INT, target, 0, MPI_COMM_WORLD);
        MPI_Send(back_buffer, bufcount * sizeof(back_data), MPI_BYTE, target, 0, MPI_COMM_WORLD);
        bufcount = 0;
      }
    }
  }

  if (bufcount)
  {
    MPI_Send(&bufcount, 1, MPI_INT, target, 0, MPI_COMM_WORLD);
    MPI_Send(back_buffer, bufcount * sizeof(back_data), MPI_BYTE, target, 0, MPI_COMM_WORLD);
  }

  bufcount = 0;
  MPI_Send(&bufcount, 1, MPI_INT, target, 0, MPI_COMM_WORLD);

  /* done */
  return 0;
}

int recv_data_back(int *mybox, int sender)
{
  /* This routine receives the content of a box from a sender task.
     Communication is divided in these stages:
     1) the target receives the start and length of sender box,
     2) the target sends the start and the length of its box,
     3) intersection of the sender and target boxes is computed
     4) if there is an intersection the target sends a map of needed particles
     5) the target loops on particles and receives them in chunks of size BUFLEN
  */
  unsigned int nsent, received;
  MPI_Status status;

  MPI_Send(mybox, 6, MPI_INT, sender, 0, MPI_COMM_WORLD);

  /* receive particles */
  received = 0;

  do
  {
    MPI_Recv(&nsent, 1, MPI_INT, sender, 0, MPI_COMM_WORLD, &status);
    if (nsent)
      MPI_Recv(back_buffer, nsent * sizeof(back_data), MPI_BYTE, sender, 0, MPI_COMM_WORLD, &status);
    for (int iz = 0; iz < nsent; iz++)
    {
      unsigned int pos = back_buffer[iz].pos;

      PRODFLOAT local_zacc = products[pos].zacc;
      int local_gid = products[pos].group_ID;

      PRODFLOAT incoming_zacc = back_buffer[iz].zacc;
      int incoming_gid = back_buffer[iz].group_ID;

      /* ZACC: preserve any existing collapse tag; only fill if unset. */
      if (local_zacc <= (PRODFLOAT)-0.5 && incoming_zacc > (PRODFLOAT)-0.5)
        products[pos].zacc = incoming_zacc;

      /* group_ID: avoid demoting an existing halo membership to FILAMENT/none. */
      if (!(local_gid > FILAMENT && incoming_gid <= FILAMENT))
        products[pos].group_ID = incoming_gid;
    }
    received += nsent;
  } while (nsent);

  /* done */
  return 0;
}

#endif
