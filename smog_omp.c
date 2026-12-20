/* SmogCast CCP-1, Phase 1: OpenMP version (row slabs, one barrier per step).
 * Build : gcc -O3 -march=native -ffp-contract=off -fopenmp -o smog_omp smog_omp.c -lm
 * Run   : OMP_NUM_THREADS=8 ./smog_omp S|M|L [reps] [outprefix] [perturb]
 * Check : python3 compare_outputs.py out_serial out_omp   (field bitwise, stats within 1e-9)
 * Data  : self-made deterministic synthetic generator (instructor generator not
 *         yet supplied); replace gen_* functions when it is.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include <omp.h>

#define KDIFF  50.0
#define LAMBDA 1.0e-5
#define NDIST  9
#define HOURS  48
#define NTOP   20
static const double THR[2] = {150.0, 250.0};

typedef struct { const char *name; int N; double dx; } Tier;
static const Tier TIERS[] = {{"S",120,1000.0},{"M",480,250.0},{"L",1200,100.0},{"XL",2400,50.0}};

#define IDX(i,j,W) (((size_t)(j)+1)*(W)+(size_t)(i)+1)

/* ---------- stable time step: integer number of steps per simulated hour ---------- */
static int steps_per_hour(double dx){
    double dtmax = 0.9/((3.0+3.0)/dx + 4.0*KDIFF/(dx*dx));
    return (int)ceil(3600.0/dtmax);
}

/* ---------- synthetic generator (deterministic) ---------- */
static uint64_t lcg_s=12345;
static double lcg(void){ lcg_s=lcg_s*6364136223846793005ULL+1442695040888963407ULL; return (double)(lcg_s>>11)/9007199254740992.0; }
static void wind(int h,double *u,double *v){
    *u = -(1.4+0.9*sin(2*M_PI*h/24.0));        /* easterly, |u|<=2.3 */
    *v =  0.8*sin(2*M_PI*h/17.0+0.5);          /* |v|<=0.8           */
}
static double burn_f(int h){ return 0.5+0.5*sin(2*M_PI*(h-10)/24.0); }
static void gen_fields(int N,double dx,double pert,double *Sb,double *Bm,double *pop,uint8_t *dist){
    size_t W=N+2; double cx=0.5*N, s=0.12*N, bj=0.4*N, bw=0.15*N;
    memset(Sb,0,W*W*sizeof(double)); memset(Bm,0,W*W*sizeof(double)); memset(pop,0,W*W*sizeof(double));
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){
        double r2=((i-cx)*(i-cx)+(j-cx)*(j-cx))/(s*s);
        Sb[IDX(i,j,W)] = (2e-5+1.2e-3*exp(-0.5*r2))*(1+pert);                 /* traffic */
        pop[IDX(i,j,W)] = 1.0+40.0*exp(-0.5*r2);
        dist[(size_t)j*N+i] = (uint8_t)((j*3/N)*3+(i*3/N));
        if(i>=N-(N/20)) Bm[IDX(i,j,W)] = 4e-3*exp(-0.5*(j-bj)*(j-bj)/(bw*bw))*(1+pert); /* burning band */
    }
    lcg_s=12345;                                                                 /* 12 kilns: mass-consistent */
    for(int k=0;k<12;k++){
        int i=(int)(lcg()*0.8*N+0.1*N), j=(int)(lcg()*0.8*N+0.1*N);
        Sb[IDX(i,j,W)] += (1e6/(dx*dx*500.0))*(1+pert);
    }
}
static void gen_inflow(int N,int h,double pert,double *cb){
    double bj=0.4*N,bw=0.15*N,f=burn_f(h);
    for(int j=0;j<N;j++) cb[j]=(20.0+260.0*exp(-0.5*(j-bj)*(j-bj)/(bw*bw))*f)*(1+pert);
}

typedef struct { double dmean[NDIST],dmax[NDIST],expo,n150,n250,topv[NTOP]; int topi[NTOP],topj[NTOP]; } Hourly;
static uint64_t fnv(uint64_t h,const void *p,size_t n){ const unsigned char *b=p; for(size_t k=0;k<n;k++){h^=b[k];h*=1099511628211ULL;} return h; }


/* ---------- one row of one time step, with the ghost cells this row needs ----------
 * Fusing the boundary refresh into the row update means a step needs ONE barrier:
 * row j reads only interior cells of rows j-1, j+1 (written in the previous step)
 * and the ghost cells of its own row, which this same call writes first.        */
static inline void step_row(double *restrict C,double *restrict Cn,const double *restrict Sb,
        const double *restrict Bm,const double *cb,double fb,int N,int j,double dx,double dt,
        double u,double v,double K,double lam){
    const size_t W=N+2;
    C[IDX(-1,j,W)] = C[IDX(0,j,W)];
    C[IDX(N,j,W)]  = (cb && u<0.0) ? cb[j] : C[IDX(N-1,j,W)];
    if(j==0)   for(int i=0;i<N;i++) C[IDX(i,-1,W)] = C[IDX(i,0,W)];
    if(j==N-1) for(int i=0;i<N;i++) C[IDX(i,N,W)]  = C[IDX(i,N-1,W)];
    const double kd=K/(dx*dx), idx=1.0/dx;
    const double up=u>0?u:0, um=u<0?u:0, vp=v>0?v:0, vm=v<0?v:0;
    const double *c=C+IDX(0,j,W); double *o=Cn+IDX(0,j,W);
    const double *sb=Sb+IDX(0,j,W), *bm=Bm+IDX(0,j,W);
    for(int i=0;i<N;i++){
        double cc=c[i], ce=c[i+1], cw=c[i-1], cn=c[i+W], cs=c[i-W];
        double lap = kd*(ce+cw+cn+cs-4.0*cc);
        double adv = (up*(cc-cw)+um*(ce-cc)+vp*(cc-cs)+vm*(cn-cc))*idx;
        o[i] = cc + dt*(lap - adv - lam*cc + sb[i] + fb*bm[i]);
    }
}

typedef struct { double t_init,t_step,t_red,t_io,t_total; uint64_t hash,fhash; } Timing;

/* ---------- full 48 h run, one persistent parallel region ---------- */
static Timing run(const Tier *T,double pert,const char *outprefix){
    Timing tm={0}; double t0=omp_get_wtime();
    const int N=T->N; const double dx=T->dx; const int sph=steps_per_hour(dx); const double dt=3600.0/sph;
    const size_t W=N+2, n=W*W; const int maxt=omp_get_max_threads();
    double *A=malloc(n*8),*B=malloc(n*8),*Sb=malloc(n*8),*Bm=malloc(n*8),*pop=malloc(n*8),*cb=malloc(N*8);
    uint8_t *dist=malloc((size_t)N*N); double dcnt[NDIST]={0},popw=0;
    /* first-touch: each thread zeroes the rows it will later update (NUMA placement) */
    #pragma omp parallel for schedule(static)
    for(long r=0;r<(long)W;r++){ memset(A+r*W,0,W*8); memset(B+r*W,0,W*8); memset(Sb+r*W,0,W*8); memset(Bm+r*W,0,W*8); memset(pop+r*W,0,W*8); }
    gen_fields(N,dx,pert,Sb,Bm,pop,dist);
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){ dcnt[dist[(size_t)j*N+i]]++; popw+=pop[IDX(i,j,W)]; A[IDX(i,j,W)]=20.0; }
    FILE *f=NULL; if(outprefix){ char nm[256]; snprintf(nm,256,"%s.csv",outprefix); f=fopen(nm,"w");
        fprintf(f,"hour"); for(int d=0;d<NDIST;d++) fprintf(f,",mean%d",d); for(int d=0;d<NDIST;d++) fprintf(f,",max%d",d);
        fprintf(f,",popexp,n150,n250"); for(int k=0;k<NTOP;k++) fprintf(f,",top%d_val,top%d_i,top%d_j",k,k,k); fprintf(f,"\n"); }
    uint64_t hash=1469598103934665603ULL; tm.t_init=omp_get_wtime()-t0;

    /* per-thread partial results, combined in thread-id order => deterministic for a fixed thread count */
    double (*PS)[NDIST]=malloc(sizeof(double)*NDIST*maxt), (*PM)[NDIST]=malloc(sizeof(double)*NDIST*maxt);
    double *PE=malloc(8*maxt), *PC1=malloc(8*maxt), *PC2=malloc(8*maxt);
    double (*TV)[NTOP]=malloc(sizeof(double)*NTOP*maxt); int (*TI)[NTOP]=malloc(sizeof(int)*NTOP*maxt), (*TJ)[NTOP]=malloc(sizeof(int)*NTOP*maxt);
    double u=0,v=0,fb=0,ta=0; double *final=NULL; int nt=1;

    #pragma omp parallel
    {
        const int tid=omp_get_thread_num();
        double *src=A,*dst=B;                                   /* thread-private pointers, swapped in lock-step */
        #pragma omp single
        nt=omp_get_num_threads();
        for(int h=0;h<HOURS;h++){
            #pragma omp single
            { wind(h,&u,&v); gen_inflow(N,h,pert,cb); fb=burn_f(h); ta=omp_get_wtime(); }   /* implicit barrier */
            const double uu=u,vv=v,ffb=fb;
            for(int s=0;s<sph;s++){
                #pragma omp for schedule(static)                /* the ONE barrier per step is the end of this loop */
                for(int j=0;j<N;j++) step_row(src,dst,Sb,Bm,cb,ffb,N,j,dx,dt,uu,vv,KDIFF,LAMBDA);
                double *t=src;src=dst;dst=t;
            }
            #pragma omp single
            { tm.t_step+=omp_get_wtime()-ta; ta=omp_get_wtime(); }
            /* ---- hourly reductions: private partials, no atomics ---- */
            double ps[NDIST]={0},pm[NDIST],pe=0,pc1=0,pc2=0,tv[NTOP]; int ti[NTOP],tj[NTOP];
            for(int d=0;d<NDIST;d++) pm[d]=-1e300;
            for(int k=0;k<NTOP;k++){tv[k]=-1;ti[k]=-1;tj[k]=-1;}
            #pragma omp for schedule(static) nowait
            for(int j=0;j<N;j++) for(int i=0;i<N;i++){
                double c=src[IDX(i,j,W)]; int d=dist[(size_t)j*N+i];
                ps[d]+=c; if(c>pm[d]) pm[d]=c;
                pe+=pop[IDX(i,j,W)]*c; pc1+=(c>THR[0]); pc2+=(c>THR[1]);
                if(c>tv[NTOP-1]){ int k=NTOP-1; while(k>0 && c>tv[k-1]){tv[k]=tv[k-1];ti[k]=ti[k-1];tj[k]=tj[k-1];k--;} tv[k]=c;ti[k]=i;tj[k]=j; }
            }
            memcpy(PS[tid],ps,sizeof ps); memcpy(PM[tid],pm,sizeof pm); PE[tid]=pe; PC1[tid]=pc1; PC2[tid]=pc2;
            memcpy(TV[tid],tv,sizeof tv); memcpy(TI[tid],ti,sizeof ti); memcpy(TJ[tid],tj,sizeof tj);
            #pragma omp barrier
            #pragma omp single
            {   /* combine in thread order; top-20 merge keeps the lowest linear index on ties, as the serial scan does */
                Hourly H; double sum[NDIST]={0},mx[NDIST],ex=0,c1=0,c2=0;
                for(int d=0;d<NDIST;d++) mx[d]=-1e300;
                for(int k=0;k<NTOP;k++){H.topv[k]=-1;H.topi[k]=-1;H.topj[k]=-1;}
                for(int t=0;t<nt;t++){
                    for(int d=0;d<NDIST;d++){ sum[d]+=PS[t][d]; if(PM[t][d]>mx[d]) mx[d]=PM[t][d]; }
                    ex+=PE[t]; c1+=PC1[t]; c2+=PC2[t];
                    for(int q=0;q<NTOP;q++){ if(TI[t][q]<0) continue; double c=TV[t][q];
                        if(c>H.topv[NTOP-1]){ int k=NTOP-1; while(k>0 && c>H.topv[k-1]){H.topv[k]=H.topv[k-1];H.topi[k]=H.topi[k-1];H.topj[k]=H.topj[k-1];k--;}
                            H.topv[k]=c;H.topi[k]=TI[t][q];H.topj[k]=TJ[t][q]; } }
                }
                for(int d=0;d<NDIST;d++){H.dmean[d]=sum[d]/dcnt[d];H.dmax[d]=mx[d];}
                H.expo=ex/popw; H.n150=c1; H.n250=c2;
                double tb=omp_get_wtime(); tm.t_red+=tb-ta;
                hash=fnv(hash,&H,sizeof(double)*(2*NDIST+3+NTOP)); hash=fnv(hash,H.topi,sizeof H.topi); hash=fnv(hash,H.topj,sizeof H.topj);
                if(f){ fprintf(f,"%d",h+1); for(int d=0;d<NDIST;d++) fprintf(f,",%.12g",H.dmean[d]); for(int d=0;d<NDIST;d++) fprintf(f,",%.12g",H.dmax[d]);
                       fprintf(f,",%.12g,%.0f,%.0f",H.expo,H.n150,H.n250); for(int k=0;k<NTOP;k++) fprintf(f,",%.12g,%d,%d",H.topv[k],H.topi[k],H.topj[k]); fprintf(f,"\n"); }
                tm.t_io+=omp_get_wtime()-tb;
            }
        }
        #pragma omp single
        final=src;
    }
    if(f) fclose(f);
    double tio=omp_get_wtime(); uint64_t fh=1469598103934665603ULL;
    for(int j=0;j<N;j++){ hash=fnv(hash,final+IDX(0,j,W),N*8); fh=fnv(fh,final+IDX(0,j,W),N*8); }
    if(outprefix){ char nm[256]; snprintf(nm,256,"%s.bin",outprefix); FILE *g=fopen(nm,"wb"); for(int j=0;j<N;j++) fwrite(final+IDX(0,j,W),8,N,g); fclose(g); }
    tm.t_io+=omp_get_wtime()-tio; tm.hash=hash; tm.fhash=fh; tm.t_total=omp_get_wtime()-t0;
    free(A);free(B);free(Sb);free(Bm);free(pop);free(cb);free(dist);free(PS);free(PM);free(PE);free(PC1);free(PC2);free(TV);free(TI);free(TJ);
    return tm;
}

int main(int argc,char **argv){
    const char *tn=argc>1?argv[1]:"S"; int reps=argc>2?atoi(argv[2]):3; const char *out=argc>3&&strcmp(argv[3],"-")?argv[3]:NULL; double pert=argc>4?atof(argv[4]):0.0;
    const Tier *T=NULL; for(int k=0;k<4;k++) if(!strcmp(TIERS[k].name,tn)) T=&TIERS[k]; if(!T){ fprintf(stderr,"tier?\n"); return 1; }
    int sph=steps_per_hour(T->dx); double updates=(double)T->N*T->N*sph*HOURS;
    printf("OpenMP, %d thread(s) (OMP_NUM_THREADS)\n",omp_get_max_threads());
    printf("tier %s: %dx%d, dx=%.0f m, dt=%.4f s, steps=%d, updates=%.3e\n",T->name,T->N,T->N,T->dx,3600.0/sph,sph*HOURS,updates);
    Timing best={0}; best.t_total=1e300;
    for(int r=0;r<reps;r++){ Timing t=run(T,pert,r==0?out:NULL);
        printf("  rep %d: total %.4f s  step %.4f  reduce %.4f  io %.4f  init %.4f  hash %016llx  fieldhash %016llx\n",r,t.t_total,t.t_step,t.t_red,t.t_io,t.t_init,(unsigned long long)t.hash,(unsigned long long)t.fhash);
        if(t.t_total<best.t_total) best=t; }
    printf("  MIN : total %.4f s  step %.4f  reduce %.4f  io %.4f  init %.4f  -> %.3f ns/update (stencil), %.3f ns/update (total)\n",
           best.t_total,best.t_step,best.t_red,best.t_io,best.t_init,1e9*best.t_step/updates,1e9*best.t_total/updates);
    return 0;
}
