/* SmogCast CCP-1, Phase 1: verified serial baseline.
 * Build : gcc -O3 -march=native -ffp-contract=off -o smog smog_serial.c -lm
 * Run   : ./smog S|M|L [reps] [outprefix] [perturb]   (timed run + hourly outputs)
 *         ./smog test                                  (verification suite)
 * Data  : self-made deterministic synthetic generator (instructor generator not
 *         yet supplied); replace gen_* functions when it is.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

#define KDIFF  50.0
#define LAMBDA 1.0e-5
#define NDIST  9
#define HOURS  48
#define NTOP   20
static const double THR[2] = {150.0, 250.0};

typedef struct { const char *name; int N; double dx; } Tier;
static const Tier TIERS[] = {{"S",120,1000.0},{"M",480,250.0},{"L",1200,100.0},{"XL",2400,50.0}};

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
#define IDX(i,j,W) (((size_t)(j)+1)*(W)+(size_t)(i)+1)

/* ---------- stable time step: integer number of steps per simulated hour ---------- */
static int steps_per_hour(double dx){
    double dtmax = 0.9/((3.0+3.0)/dx + 4.0*KDIFF/(dx*dx));
    return (int)ceil(3600.0/dtmax);
}

/* ---------- ghost cells (halo of width 1): zero-gradient, east Dirichlet inflow ---------- */
static void apply_bc(double *C,int N,double u,const double *cb){
    size_t W=N+2;
    for(int j=0;j<N;j++){
        C[IDX(-1,j,W)] = C[IDX(0,j,W)];
        C[IDX(N,j,W)]  = (cb && u<0.0) ? cb[j] : C[IDX(N-1,j,W)];
    }
    for(int i=0;i<N;i++){
        C[IDX(i,-1,W)] = C[IDX(i,0,W)];
        C[IDX(i,N,W)]  = C[IDX(i,N-1,W)];
    }
}

/* ---------- one time step: Cn = f(C). Double buffered: reads C only, writes Cn only ---------- */
static void step(const double *restrict C,double *restrict Cn,const double *restrict Sb,
                 const double *restrict Bm,double fb,int N,double dx,double dt,
                 double u,double v,double K,double lam){
    const size_t W=N+2;
    const double kd=K/(dx*dx), idx=1.0/dx;
    const double up=u>0?u:0, um=u<0?u:0, vp=v>0?v:0, vm=v<0?v:0;
    for(int j=0;j<N;j++){
        const double *c=C+IDX(0,j,W); double *o=Cn+IDX(0,j,W);
        const double *sb=Sb+IDX(0,j,W), *bm=Bm+IDX(0,j,W);
        for(int i=0;i<N;i++){
            double cc=c[i], ce=c[i+1], cw=c[i-1], cn=c[i+W], cs=c[i-W];
            double lap = kd*(ce+cw+cn+cs-4.0*cc);
            double adv = (up*(cc-cw)+um*(ce-cc)+vp*(cc-cs)+vm*(cn-cc))*idx;
            o[i] = cc + dt*(lap - adv - lam*cc + sb[i] + fb*bm[i]);
        }
    }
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

/* ---------- hourly reductions ---------- */
typedef struct { double dmean[NDIST],dmax[NDIST],expo,n150,n250,topv[NTOP]; int topi[NTOP],topj[NTOP]; } Hourly;
static void reduce(const double *C,int N,const double *pop,const uint8_t *dist,const double *popw,
                   const double *dcnt,Hourly *H){
    size_t W=N+2; double sum[NDIST]={0},mx[NDIST]; for(int d=0;d<NDIST;d++) mx[d]=-1e300;
    double ex=0; long c1=0,c2=0; int nt=0;
    for(int k=0;k<NTOP;k++){H->topv[k]=-1;H->topi[k]=-1;H->topj[k]=-1;}
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){
        double c=C[IDX(i,j,W)]; int d=dist[(size_t)j*N+i];
        sum[d]+=c; if(c>mx[d]) mx[d]=c;
        ex+=pop[IDX(i,j,W)]*c;
        c1+=(c>THR[0]); c2+=(c>THR[1]);
        if(c>H->topv[NTOP-1]){                      /* insertion into sorted top-20; strict > keeps lowest index on ties */
            int k=NTOP-1; while(k>0 && c>H->topv[k-1]){H->topv[k]=H->topv[k-1];H->topi[k]=H->topi[k-1];H->topj[k]=H->topj[k-1];k--;}
            H->topv[k]=c;H->topi[k]=i;H->topj[k]=j; nt++;
        }
    }
    for(int d=0;d<NDIST;d++){H->dmean[d]=sum[d]/dcnt[d];H->dmax[d]=mx[d];}
    H->expo=ex/popw[0]; H->n150=(double)c1; H->n250=(double)c2;
}
static uint64_t fnv(uint64_t h,const void *p,size_t n){ const unsigned char *b=p; for(size_t k=0;k<n;k++){h^=b[k];h*=1099511628211ULL;} return h; }

/* ---------- full 48 h run ---------- */
typedef struct { double t_init,t_step,t_red,t_io,t_total; uint64_t hash,fhash; } Timing;
static Timing run(const Tier *T,double pert,const char *outprefix,double **final_field){
    Timing tm={0}; double t0=now();
    int N=T->N; double dx=T->dx; int sph=steps_per_hour(dx); double dt=3600.0/sph; size_t W=N+2, n=W*W;
    double *A=calloc(n,8),*B=calloc(n,8),*Sb=malloc(n*8),*Bm=malloc(n*8),*pop=malloc(n*8),*cb=malloc(N*8);
    uint8_t *dist=malloc((size_t)N*N); double dcnt[NDIST]={0},popw=0;
    gen_fields(N,dx,pert,Sb,Bm,pop,dist);
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){ dcnt[dist[(size_t)j*N+i]]++; popw+=pop[IDX(i,j,W)]; A[IDX(i,j,W)]=20.0; }
    FILE *f=NULL; if(outprefix){ char nm[256]; snprintf(nm,256,"%s.csv",outprefix); f=fopen(nm,"w");
        fprintf(f,"hour"); for(int d=0;d<NDIST;d++) fprintf(f,",mean%d",d); for(int d=0;d<NDIST;d++) fprintf(f,",max%d",d);
        fprintf(f,",popexp,n150,n250"); for(int k=0;k<NTOP;k++) fprintf(f,",top%d_val,top%d_i,top%d_j",k,k,k); fprintf(f,"\n"); }
    uint64_t hash=1469598103934665603ULL; tm.t_init=now()-t0;
    for(int h=0;h<HOURS;h++){
        double u,v; wind(h,&u,&v); gen_inflow(N,h,pert,cb); double fb=burn_f(h);
        double ta=now();
        for(int s=0;s<sph;s++){ apply_bc(A,N,u,cb); step(A,B,Sb,Bm,fb,N,dx,dt,u,v,KDIFF,LAMBDA); double *t=A;A=B;B=t; }
        double tb=now(); tm.t_step+=tb-ta;
        Hourly H; reduce(A,N,pop,dist,&popw,dcnt,&H); double tc=now(); tm.t_red+=tc-tb;
        hash=fnv(hash,&H,sizeof(double)*(2*NDIST+3+NTOP)); hash=fnv(hash,H.topi,sizeof H.topi); hash=fnv(hash,H.topj,sizeof H.topj);
        if(f){ fprintf(f,"%d",h+1); for(int d=0;d<NDIST;d++) fprintf(f,",%.12g",H.dmean[d]); for(int d=0;d<NDIST;d++) fprintf(f,",%.12g",H.dmax[d]);
               fprintf(f,",%.12g,%.0f,%.0f",H.expo,H.n150,H.n250); for(int k=0;k<NTOP;k++) fprintf(f,",%.12g,%d,%d",H.topv[k],H.topi[k],H.topj[k]); fprintf(f,"\n"); }
        tm.t_io+=now()-tc;
    }
    if(f) fclose(f);
    double tio=now(); /* final field: checksum + optional dump */
    uint64_t fh=1469598103934665603ULL;
    for(int j=0;j<N;j++){ hash=fnv(hash,A+IDX(0,j,W),N*8); fh=fnv(fh,A+IDX(0,j,W),N*8); }
    tm.fhash=fh;
    if(outprefix){ char nm[256]; snprintf(nm,256,"%s.bin",outprefix); FILE *g=fopen(nm,"wb"); for(int j=0;j<N;j++) fwrite(A+IDX(0,j,W),8,N,g); fclose(g); }
    tm.t_io+=now()-tio; tm.hash=hash; tm.t_total=now()-t0;
    if(final_field) *final_field=A; else free(A);
    free(B);free(Sb);free(Bm);free(pop);free(cb);free(dist); return tm;
}

/* ================= verification suite ================= */
static int fails=0;
#define CHECK(name,cond,...) do{ int ok=(cond); printf("%-4s %-34s ",ok?"PASS":"FAIL",name); printf(__VA_ARGS__); printf("\n"); if(!ok) fails++; }while(0)

static double gauss_err(int N,double dx,double dt,int steps){
    size_t W=N+2,n=W*W; double *A=calloc(n,8),*B=calloc(n,8),*Z=calloc(n,8);
    double s0=1000.0,c0=100.0,cx=0.5*N*dx;
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){ double x=(i+0.5)*dx-cx,y=(j+0.5)*dx-cx; A[IDX(i,j,W)]=c0*exp(-(x*x+y*y)/(2*s0*s0)); }
    for(int s=0;s<steps;s++){ apply_bc(A,N,0,NULL); step(A,B,Z,Z,0,N,dx,dt,0,0,KDIFF,0); double *t=A;A=B;B=t; }
    double T=dt*steps,v=s0*s0+2*KDIFF*T,err=0,pk=c0*s0*s0/v;
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){ double x=(i+0.5)*dx-cx,y=(j+0.5)*dx-cx;
        double e=fabs(A[IDX(i,j,W)]-c0*s0*s0/v*exp(-(x*x+y*y)/(2*v))); if(e>err) err=e; }
    free(A);free(B);free(Z); return err/pk;
}
static void tests(void){
    printf("== SmogCast serial verification suite ==\n");
    { /* T1 decay */ int N=32; size_t W=N+2,n=W*W; double *A=calloc(n,8),*B=calloc(n,8),*Z=calloc(n,8);
      for(int j=0;j<N;j++) for(int i=0;i<N;i++) A[IDX(i,j,W)]=100.0;
      double dt=36; int st=200; for(int s=0;s<st;s++){ apply_bc(A,N,0,NULL); step(A,B,Z,Z,0,N,100,dt,0,0,KDIFF,LAMBDA); double *t=A;A=B;B=t; }
      double ex=100.0*pow(1-LAMBDA*dt,st), got=A[IDX(5,7,W)]; 
      CHECK("T1 pure decay (discrete exact)",fabs(got-ex)/ex<1e-12,"rel err %.2e",fabs(got-ex)/ex);
      CHECK("T1b decay vs exp(-lambda t)",fabs(got-100*exp(-LAMBDA*dt*st))/got<1e-3,"rel err %.2e (Euler O(dt))",fabs(got-100*exp(-LAMBDA*dt*st))/got); free(A);free(B);free(Z); }
    { /* T2 uniform field invariance under wind */ int N=32; size_t W=N+2,n=W*W; double *A=calloc(n,8),*B=calloc(n,8),*Z=calloc(n,8);
      for(int j=0;j<N;j++) for(int i=0;i<N;i++) A[IDX(i,j,W)]=77.0;
      for(int s=0;s<200;s++){ apply_bc(A,N,1.5,NULL); step(A,B,Z,Z,0,N,100,36,1.5,-0.7,KDIFF,0); double *t=A;A=B;B=t; }
      double md=0; for(int j=0;j<N;j++) for(int i=0;i<N;i++) md=fmax(md,fabs(A[IDX(i,j,W)]-77.0));
      CHECK("T2 uniform field stays uniform",md==0.0,"max dev %.1e",md); free(A);free(B);free(Z); }
    { /* T3 diffusion vs analytic, second-order convergence (dt ~ dx^2) */
      double e1=gauss_err(240,100.0,36.0,100), e2=gauss_err(120,200.0,144.0,25);
      CHECK("T3 diffusion vs analytic",e1<5e-3,"rel max err %.2e (dx=100 m)",e1);
      CHECK("T3b convergence order ~2",e2/e1>3.0&&e2/e1<5.0,"err(200m)/err(100m)=%.2f",e2/e1); }
    { /* T4 advection: conservation + centroid moves at u*t */ int N=300; size_t W=N+2,n=W*W; double *A=calloc(n,8),*B=calloc(n,8),*Z=calloc(n,8);
      double dx=100,dt=36,u=1.5,v=-0.5,s0=500; int st=100;
      for(int j=0;j<N;j++) for(int i=0;i<N;i++){ double x=i-100,y=j-200; A[IDX(i,j,W)]=100*exp(-(x*x+y*y)*dx*dx/(2*s0*s0)); }
      double m0=0; for(int j=0;j<N;j++) for(int i=0;i<N;i++) m0+=A[IDX(i,j,W)];
      for(int s=0;s<st;s++){ apply_bc(A,N,u,NULL); step(A,B,Z,Z,0,N,dx,dt,u,v,0,0); double *t=A;A=B;B=t; }
      double m=0,cxs=0,cys=0; for(int j=0;j<N;j++) for(int i=0;i<N;i++){ double c=A[IDX(i,j,W)]; m+=c;cxs+=c*i;cys+=c*j; }
      double dxm=(cxs/m-100)*dx, dym=(cys/m-200)*dx, tt=dt*st;
      CHECK("T4 advection mass conserved",fabs(m-m0)/m0<1e-12,"rel %.2e",fabs(m-m0)/m0);
      CHECK("T4b centroid shift = u*t",fabs(dxm-u*tt)<1.0&&fabs(dym-v*tt)<1.0,"dx %.2f m (exp %.0f), dy %.2f m (exp %.0f)",dxm,u*tt,dym,v*tt); free(A);free(B);free(Z); }
    { /* T5 transpose symmetry, T6 in-place vs double buffer */ int N=64; size_t W=N+2,n=W*W; double *A=calloc(n,8),*B=calloc(n,8),*Z=calloc(n,8),*P=calloc(n,8);
      for(int j=0;j<N;j++) for(int i=0;i<N;i++){ double x=i-20,y=j-20; A[IDX(i,j,W)]=P[IDX(i,j,W)]=100*exp(-(x*x+y*y)/50.0); }
      double dx=100,dt=20,u=1.2; int st=60; /* dt satisfies 4K dt/dx^2+(|u|+|v|)dt/dx<=1 */
      for(int s=0;s<st;s++){ apply_bc(A,N,u,NULL); step(A,B,Z,Z,0,N,dx,dt,u,u,KDIFF,LAMBDA); double *t=A;A=B;B=t; }
      double asym=0,pk=0; for(int j=0;j<N;j++) for(int i=0;i<N;i++){ asym=fmax(asym,fabs(A[IDX(i,j,W)]-A[IDX(j,i,W)])); pk=fmax(pk,A[IDX(i,j,W)]); }
      CHECK("T5 transpose symmetry (u=v)",asym/pk<1e-13,"asym/peak %.2e",asym/pk);
      for(int s=0;s<st;s++){ apply_bc(P,N,u,NULL);                       /* UNSAFE in-place update, for demonstration only */
          const double kd=KDIFF/(dx*dx),id=1/dx; for(int j=0;j<N;j++) for(int i=0;i<N;i++){ double *c=P+IDX(i,j,W);
          double cc=*c,ce=c[1],cw=c[-1],cn=c[W],cs=c[-(long)W];
          *c=cc+dt*(kd*(ce+cw+cn+cs-4*cc)-(u*(cc-cw)+u*(cc-cs))*id-LAMBDA*cc); } }
      double dd=0; for(int j=0;j<N;j++) for(int i=0;i<N;i++) dd=fmax(dd,fabs(A[IDX(i,j,W)]-P[IDX(i,j,W)]));
      CHECK("T6 in-place update is WRONG",dd/pk>1e-3,"in-place vs double-buffer differ by %.2e of peak",dd/pk); free(A);free(B);free(Z);free(P); }
    printf("%s (%d failure(s))\n",fails?"SUITE FAILED":"SUITE PASSED",fails);
}

int main(int argc,char **argv){
    if(argc>1 && !strcmp(argv[1],"test")){ tests(); return fails?1:0; }
    const char *tn=argc>1?argv[1]:"S"; int reps=argc>2?atoi(argv[2]):3; const char *out=argc>3&&strcmp(argv[3],"-")?argv[3]:NULL; double pert=argc>4?atof(argv[4]):0.0;
    const Tier *T=NULL; for(int k=0;k<4;k++) if(!strcmp(TIERS[k].name,tn)) T=&TIERS[k]; if(!T){ fprintf(stderr,"tier?\n"); return 1; }
    int sph=steps_per_hour(T->dx); double updates=(double)T->N*T->N*sph*HOURS;
    printf("tier %s: %dx%d, dx=%.0f m, dt=%.4f s, steps=%d, updates=%.3e\n",T->name,T->N,T->N,T->dx,3600.0/sph,sph*HOURS,updates);
    Timing best={0}; best.t_total=1e300;
    for(int r=0;r<reps;r++){ Timing t=run(T,pert,r==0?out:NULL,NULL);
        printf("  rep %d: total %.4f s  step %.4f  reduce %.4f  io %.4f  init %.4f  hash %016llx  fieldhash %016llx\n",r,t.t_total,t.t_step,t.t_red,t.t_io,t.t_init,(unsigned long long)t.hash,(unsigned long long)t.fhash);
        if(t.t_total<best.t_total) best=t; }
    printf("  MIN : total %.4f s  step %.4f  reduce %.4f  io %.4f  init %.4f  -> %.3f ns/update (stencil), %.3f ns/update (total)\n",
           best.t_total,best.t_step,best.t_red,best.t_io,best.t_init,1e9*best.t_step/updates,1e9*best.t_total/updates);
    return 0;
}
