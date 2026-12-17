#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

extern void generate_test_image(uint8_t *img, int W, int H);
extern double canny_sequential(const uint8_t * __restrict__ img, uint8_t * __restrict__ edges,
                               int W, int H, float low_thresh, float high_thresh);
extern double canny_parallel_best(const uint8_t * __restrict__ img, uint8_t * __restrict__ edges,
                                  int W, int H, float low_thresh, float high_thresh, int num_threads);

#define STRONG_EDGE 255
#define WEAK_EDGE   128
#define NO_EDGE     0

static const float GAUSS_5X5[5][5] = {
    { 2.0f/159,  4.0f/159,  5.0f/159,  4.0f/159, 2.0f/159 },
    { 4.0f/159,  9.0f/159, 12.0f/159,  9.0f/159, 4.0f/159 },
    { 5.0f/159, 12.0f/159, 15.0f/159, 12.0f/159, 5.0f/159 },
    { 4.0f/159,  9.0f/159, 12.0f/159,  9.0f/159, 4.0f/159 },
    { 2.0f/159,  4.0f/159,  5.0f/159,  4.0f/159, 2.0f/159 }
};

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    qsort(arr, n, sizeof(double), cmp_dbl);
    return arr[n / 2];
}

/* Forced-parallel without if-clause for small-image comparison */
static double canny_no_if_small(const uint8_t *img, uint8_t *edges, int W, int H, int p) {
    size_t N = (size_t)W * H;
    float *blurred = calloc(N, sizeof(float));
    float *mag = calloc(N, sizeof(float));
    uint8_t *dir = calloc(N, 1);
    size_t *stack = malloc(N * sizeof(size_t));
    int seam_active[2] = {0, 0};
    omp_set_num_threads(p);
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int y=2;y<H-2;y++) {
            const uint8_t *r0=&img[(size_t)(y-2)*W],*r1=&img[(size_t)(y-1)*W],*r2=&img[(size_t)y*W],*r3=&img[(size_t)(y+1)*W],*r4=&img[(size_t)(y+2)*W];
            float *o=&blurred[(size_t)y*W];
            #pragma omp simd
            for (int x=2;x<W-2;x++)
                o[x]=r0[x-2]*GAUSS_5X5[0][0]+r0[x-1]*GAUSS_5X5[0][1]+r0[x]*GAUSS_5X5[0][2]+r0[x+1]*GAUSS_5X5[0][3]+r0[x+2]*GAUSS_5X5[0][4]+
                     r1[x-2]*GAUSS_5X5[1][0]+r1[x-1]*GAUSS_5X5[1][1]+r1[x]*GAUSS_5X5[1][2]+r1[x+1]*GAUSS_5X5[1][3]+r1[x+2]*GAUSS_5X5[1][4]+
                     r2[x-2]*GAUSS_5X5[2][0]+r2[x-1]*GAUSS_5X5[2][1]+r2[x]*GAUSS_5X5[2][2]+r2[x+1]*GAUSS_5X5[2][3]+r2[x+2]*GAUSS_5X5[2][4]+
                     r3[x-2]*GAUSS_5X5[3][0]+r3[x-1]*GAUSS_5X5[3][1]+r3[x]*GAUSS_5X5[3][2]+r3[x+1]*GAUSS_5X5[3][3]+r3[x+2]*GAUSS_5X5[3][4]+
                     r4[x-2]*GAUSS_5X5[4][0]+r4[x-1]*GAUSS_5X5[4][1]+r4[x]*GAUSS_5X5[4][2]+r4[x+1]*GAUSS_5X5[4][3]+r4[x+2]*GAUSS_5X5[4][4];
        }
        #pragma omp for schedule(static)
        for (int y=1;y<H-1;y++) {
            const float *pr=&blurred[(size_t)(y-1)*W],*cu=&blurred[(size_t)y*W],*nx=&blurred[(size_t)(y+1)*W];
            float *mr=&mag[(size_t)y*W]; uint8_t *dr=&dir[(size_t)y*W];
            #pragma omp simd
            for (int x=1;x<W-1;x++) {
                float gx=-pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1];
                float gy=-pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1];
                mr[x]=sqrtf(gx*gx+gy*gy);
                float ax=fabsf(gx), ay=fabsf(gy);
                dr[x]=(ay<=0.41421356f*ax)?0:((ay>2.41421356f*ax)?2:(((gx>0&&gy>0)||(gx<0&&gy<0))?1:3));
            }
        }
        #pragma omp for schedule(static)
        for (int y=0;y<H;y++) {
            if (y==0||y==H-1) { memset(&edges[(size_t)y*W],0,W); continue; }
            edges[(size_t)y*W]=0; edges[(size_t)y*W+W-1]=0;
            for (int x=1;x<W-1;x++) {
                size_t i=(size_t)y*W+x; float m=mag[i],m1=0,m2=0;
                switch(dir[i]){case 0:m1=mag[i-1];m2=mag[i+1];break;case 1:m1=mag[i-W-1];m2=mag[i+W+1];break;case 2:m1=mag[i-W];m2=mag[i+W];break;case 3:m1=mag[i-W+1];m2=mag[i+W-1];break;}
                float v=(m>=m1&&m>=m2)?m:0.f;
                edges[i]=(v>=80.f)?255:((v>=30.f)?128:0);
            }
        }
        int tid=omp_get_thread_num(), nt=omp_get_num_threads();
        int ih=H-2, base=ih/nt, rem=ih%nt;
        int ys=1+tid*base+(tid<rem?tid:rem), ye=ys+base+(tid<rem?1:0);
        size_t *ms=(ys<ye)?(stack+(size_t)(ys-1)*W):NULL;
        if (ys<ye) {
            size_t lt=0;
            for (int y=ys;y<ye;y++) for (int x=1;x<W-1;x++) if (edges[(size_t)y*W+x]==255) ms[lt++]=(size_t)y*W+x;
            while (lt>0) {
                size_t c=ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                    for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                        size_t ni=(size_t)ny*W+nx; if (edges[ni]==128) { edges[ni]=255; ms[lt++]=ni; }
                    }
                }
            }
        }
        #pragma omp barrier
        if (nt > 1) {
            int round=0;
            while (1) {
                int r=round&1; size_t lt=0;
                if (ys<ye) {
                    if (ys>1) { const uint8_t *cr=&edges[(size_t)ys*W], *ur=&edges[(size_t)(ys-1)*W]; for (int x=1;x<W-1;x++) if (cr[x]==128&&(ur[x-1]==255||ur[x]==255||ur[x+1]==255)) ms[lt++]=(size_t)ys*W+x; }
                    if (ye<H-1 && ye-ys>1) { const uint8_t *cr=&edges[(size_t)(ye-1)*W], *dr=&edges[(size_t)ye*W]; for (int x=1;x<W-1;x++) if (cr[x]==128&&(dr[x-1]==255||dr[x]==255||dr[x+1]==255)) ms[lt++]=(size_t)(ye-1)*W+x; }
                    if (lt>0) {
                        #pragma omp atomic
                        seam_active[r]++;
                    }
                }
                #pragma omp barrier
                if (seam_active[r]==0) break;
                if (tid==0) seam_active[(round+1)&1]=0;
                if (lt>0) {
                    for (size_t i=0;i<lt;i++) edges[ms[i]]=255;
                    while (lt>0) {
                        size_t c=ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (edges[ni]==128) { edges[ni]=255; ms[lt++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp barrier
                round++;
            }
        }
        #pragma omp for schedule(static) nowait
        for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (edges[(size_t)y*W+x]!=255) edges[(size_t)y*W+x]=0;
    }
    double t1 = omp_get_wtime();
    free(blurred); free(mag); free(dir); free(stack);
    return t1 - t0;
}

static void bench_stages_median(const uint8_t *img, uint8_t *edges, int W, int H, int p) {
    size_t N = (size_t)W * H;
    double tot[7], g[7], s[7], nm[7], df[7], sm[7], cl[7];
    for (int rep = 0; rep < 7; rep++) {
        float *blurred = calloc(N, sizeof(float));
        float *mag = calloc(N, sizeof(float));
        uint8_t *dir = calloc(N, 1);
        size_t *stack = malloc(N * sizeof(size_t));
        int seam_active[2] = {0, 0};
        omp_set_num_threads(p);
        double t0, t1, t2, t3, t4, t5, t6;
        t0 = omp_get_wtime();
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int y=2;y<H-2;y++) {
                const uint8_t *r0=&img[(size_t)(y-2)*W],*r1=&img[(size_t)(y-1)*W],*r2=&img[(size_t)y*W],*r3=&img[(size_t)(y+1)*W],*r4=&img[(size_t)(y+2)*W]; float *o=&blurred[(size_t)y*W];
                #pragma omp simd
                for (int x=2;x<W-2;x++) o[x]=r0[x-2]*GAUSS_5X5[0][0]+r0[x-1]*GAUSS_5X5[0][1]+r0[x]*GAUSS_5X5[0][2]+r0[x+1]*GAUSS_5X5[0][3]+r0[x+2]*GAUSS_5X5[0][4]+r1[x-2]*GAUSS_5X5[1][0]+r1[x-1]*GAUSS_5X5[1][1]+r1[x]*GAUSS_5X5[1][2]+r1[x+1]*GAUSS_5X5[1][3]+r1[x+2]*GAUSS_5X5[1][4]+r2[x-2]*GAUSS_5X5[2][0]+r2[x-1]*GAUSS_5X5[2][1]+r2[x]*GAUSS_5X5[2][2]+r2[x+1]*GAUSS_5X5[2][3]+r2[x+2]*GAUSS_5X5[2][4]+r3[x-2]*GAUSS_5X5[3][0]+r3[x-1]*GAUSS_5X5[3][1]+r3[x]*GAUSS_5X5[3][2]+r3[x+1]*GAUSS_5X5[3][3]+r3[x+2]*GAUSS_5X5[3][4]+r4[x-2]*GAUSS_5X5[4][0]+r4[x-1]*GAUSS_5X5[4][1]+r4[x]*GAUSS_5X5[4][2]+r4[x+1]*GAUSS_5X5[4][3]+r4[x+2]*GAUSS_5X5[4][4];
            }
            #pragma omp master
            t1 = omp_get_wtime();
            #pragma omp for schedule(static)
            for (int y=1;y<H-1;y++) {
                const float *pr=&blurred[(size_t)(y-1)*W],*cu=&blurred[(size_t)y*W],*nx=&blurred[(size_t)(y+1)*W]; float *mr=&mag[(size_t)y*W]; uint8_t *dr=&dir[(size_t)y*W];
                #pragma omp simd
                for (int x=1;x<W-1;x++) { float gx=-pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1]; float gy=-pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1]; mr[x]=sqrtf(gx*gx+gy*gy); float ax=fabsf(gx),ay=fabsf(gy); dr[x]=(ay<=0.41421356f*ax)?0:((ay>2.41421356f*ax)?2:(((gx>0&&gy>0)||(gx<0&&gy<0))?1:3)); }
            }
            #pragma omp master
            t2 = omp_get_wtime();
            #pragma omp for schedule(static)
            for (int y=0;y<H;y++) {
                if (y==0||y==H-1) { memset(&edges[(size_t)y*W],0,W); continue; }
                edges[(size_t)y*W]=0; edges[(size_t)y*W+W-1]=0;
                for (int x=1;x<W-1;x++) { size_t i=(size_t)y*W+x; float m=mag[i],m1=0,m2=0; switch(dir[i]){case 0:m1=mag[i-1];m2=mag[i+1];break;case 1:m1=mag[i-W-1];m2=mag[i+W+1];break;case 2:m1=mag[i-W];m2=mag[i+W];break;case 3:m1=mag[i-W+1];m2=mag[i+W-1];break;} float v=(m>=m1&&m>=m2)?m:0.f; edges[i]=(v>=80.f)?255:((v>=30.f)?128:0); }
            }
            #pragma omp master
            t3 = omp_get_wtime();
            int tid=omp_get_thread_num(), nt=omp_get_num_threads();
            int ih=H-2, base=ih/nt, rem=ih%nt;
            int ys=1+tid*base+(tid<rem?tid:rem), ye=ys+base+(tid<rem?1:0);
            size_t *ms=(ys<ye)?(stack+(size_t)(ys-1)*W):NULL;
            if (ys<ye) {
                size_t lt=0;
                for (int y=ys;y<ye;y++) for (int x=1;x<W-1;x++) if (edges[(size_t)y*W+x]==255) ms[lt++]=(size_t)y*W+x;
                while (lt>0) {
                    size_t c=ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                    for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                        for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                            size_t ni=(size_t)ny*W+nx; if (edges[ni]==128) { edges[ni]=255; ms[lt++]=ni; }
                        }
                    }
                }
            }
            #pragma omp barrier
            #pragma omp master
            t4 = omp_get_wtime();
            if (nt > 1) {
                int round=0;
                while (1) {
                    int r=round&1; size_t lt=0;
                    if (ys<ye) {
                        if (ys>1) { const uint8_t *cr=&edges[(size_t)ys*W], *ur=&edges[(size_t)(ys-1)*W]; for (int x=1;x<W-1;x++) if (cr[x]==128&&(ur[x-1]==255||ur[x]==255||ur[x+1]==255)) ms[lt++]=(size_t)ys*W+x; }
                        if (ye<H-1 && ye-ys>1) { const uint8_t *cr=&edges[(size_t)(ye-1)*W], *dr=&edges[(size_t)ye*W]; for (int x=1;x<W-1;x++) if (cr[x]==128&&(dr[x-1]==255||dr[x]==255||dr[x+1]==255)) ms[lt++]=(size_t)(ye-1)*W+x; }
                        if (lt>0) {
                            #pragma omp atomic
                            seam_active[r]++;
                        }
                    }
                    #pragma omp barrier
                    if (seam_active[r]==0) break;
                    if (tid==0) seam_active[(round+1)&1]=0;
                    if (lt>0) {
                        for (size_t i=0;i<lt;i++) edges[ms[i]]=255;
                        while (lt>0) {
                            size_t c=ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                            for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                                for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                    size_t ni=(size_t)ny*W+nx; if (edges[ni]==128) { edges[ni]=255; ms[lt++]=ni; }
                                }
                            }
                        }
                    }
                    #pragma omp barrier
                    round++;
                }
            }
            #pragma omp master
            t5 = omp_get_wtime();
            #pragma omp for schedule(static) nowait
            for (int y=1;y<H-1;y++) { uint8_t *row=&edges[(size_t)y*W];
                #pragma omp simd
                for (int x=1;x<W-1;x++) if (row[x]!=255) row[x]=0; }
        }
        t6 = omp_get_wtime();
        tot[rep]=t6-t0; g[rep]=t1-t0; s[rep]=t2-t1; nm[rep]=t3-t2; df[rep]=t4-t3; sm[rep]=t5-t4; cl[rep]=t6-t5;
        free(blurred); free(mag); free(dir); free(stack);
    }
    printf("STAGE_MED p=%d total=%.6f gauss=%.6f sobel=%.6f nms=%.6f dfs=%.6f seam=%.6f clean=%.6f\n",
           p, median_of(tot,7), median_of(g,7), median_of(s,7), median_of(nm,7), median_of(df,7), median_of(sm,7), median_of(cl,7));
}

int main(void) {
    int ps[] = {1, 2, 4, 6, 8, 12};
    /* Clean median stages on 4096x4096 */
    {
        int W=4096, H=4096; size_t N=(size_t)W*H;
        uint8_t *img=malloc(N), *ep=calloc(N,1);
        generate_test_image(img, W, H);
        canny_parallel_best(img, ep, W, H, 30.f, 80.f, 12);
        for (int i=0;i<6;i++) bench_stages_median(img, ep, W, H, ps[i]);
        free(img); free(ep);
    }
    /* Clean median Amdahl effect */
    {
        int sizes[] = {64, 100, 128, 256, 512, 1024, 2048, 4096};
        for (int s=0;s<8;s++) {
            int S=sizes[s]; size_t N=(size_t)S*S;
            uint8_t *img=malloc(N), *es=calloc(N,1), *ep=calloc(N,1);
            generate_test_image(img, S, S);
            int reps = (S <= 256) ? 15 : 7;
            double arr[15];
            canny_sequential(img, es, S, S, 30.f, 80.f);
            for (int r=0;r<reps;r++) arr[r]=canny_sequential(img, es, S, S, 30.f, 80.f);
            printf("AMDAHL_MED size=%d SEQ=%.6f", S, median_of(arr, reps));
            for (int i=0;i<6;i++) {
                for (int r=0;r<reps;r++) arr[r]=canny_parallel_best(img, ep, S, S, 30.f, 80.f, ps[i]);
                printf(" p%d=%.6f", ps[i], median_of(arr, reps));
            }
            printf("\n");
            if (S <= 128) {
                /* Compare with forced-parallel (no if clause) at p=2,4,6,8,12 */
                printf("NOIF_MED size=%d", S);
                for (int i=1;i<6;i++) {
                    for (int r=0;r<reps;r++) arr[r]=canny_no_if_small(img, ep, S, S, ps[i]);
                    printf(" p%d=%.6f", ps[i], median_of(arr, reps));
                }
                printf("\n");
            }
            free(img); free(es); free(ep);
        }
    }
    return 0;
}
