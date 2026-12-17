#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/* Link directly against canny_omp.c compiled with -Dmain=canny_cli_main */
extern void generate_test_image(uint8_t *img, int W, int H);
extern double canny_sequential(const uint8_t * __restrict__ img, uint8_t * __restrict__ edges,
                               int W, int H, float low_thresh, float high_thresh);
extern double canny_parallel_best(const uint8_t * __restrict__ img, uint8_t * __restrict__ edges,
                                  int W, int H, float low_thresh, float high_thresh, int num_threads);
extern int verify_edges(const uint8_t *ref, const uint8_t *cur, size_t total_pixels);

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

/* Helper: stage timing on 4096x4096 matching canny_omp.c exact math */
static void bench_stages(const uint8_t *img, uint8_t *edges, int W, int H, int p, int reps, double out[7]) {
    size_t N = (size_t)W * H;
    for (int i = 0; i < 7; i++) out[i] = 0.0;
    for (int rep = 0; rep < reps; rep++) {
        float *blurred = calloc(N, sizeof(float));
        float *mag     = calloc(N, sizeof(float));
        uint8_t *dir   = calloc(N, sizeof(uint8_t));
        size_t *stack  = malloc(N * sizeof(size_t));
        int seam_active[2] = {0, 0};
        omp_set_num_threads(p);
        double t0, t1, t2, t3, t4, t5, t6;
        t0 = omp_get_wtime();
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int y = 2; y < H - 2; y++) {
                const uint8_t *r0 = &img[(size_t)(y-2)*W], *r1 = &img[(size_t)(y-1)*W], *r2 = &img[(size_t)y*W], *r3 = &img[(size_t)(y+1)*W], *r4 = &img[(size_t)(y+2)*W];
                float *o = &blurred[(size_t)y*W];
                #pragma omp simd
                for (int x = 2; x < W - 2; x++) {
                    o[x] =
                        r0[x-2]*GAUSS_5X5[0][0] + r0[x-1]*GAUSS_5X5[0][1] + r0[x]*GAUSS_5X5[0][2] + r0[x+1]*GAUSS_5X5[0][3] + r0[x+2]*GAUSS_5X5[0][4] +
                        r1[x-2]*GAUSS_5X5[1][0] + r1[x-1]*GAUSS_5X5[1][1] + r1[x]*GAUSS_5X5[1][2] + r1[x+1]*GAUSS_5X5[1][3] + r1[x+2]*GAUSS_5X5[1][4] +
                        r2[x-2]*GAUSS_5X5[2][0] + r2[x-1]*GAUSS_5X5[2][1] + r2[x]*GAUSS_5X5[2][2] + r2[x+1]*GAUSS_5X5[2][3] + r2[x+2]*GAUSS_5X5[2][4] +
                        r3[x-2]*GAUSS_5X5[3][0] + r3[x-1]*GAUSS_5X5[3][1] + r3[x]*GAUSS_5X5[3][2] + r3[x+1]*GAUSS_5X5[3][3] + r3[x+2]*GAUSS_5X5[3][4] +
                        r4[x-2]*GAUSS_5X5[4][0] + r4[x-1]*GAUSS_5X5[4][1] + r4[x]*GAUSS_5X5[4][2] + r4[x+1]*GAUSS_5X5[4][3] + r4[x+2]*GAUSS_5X5[4][4];
                }
            }
            #pragma omp master
            t1 = omp_get_wtime();

            #pragma omp for schedule(static)
            for (int y = 1; y < H - 1; y++) {
                const float *pr = &blurred[(size_t)(y-1)*W], *cu = &blurred[(size_t)y*W], *nx = &blurred[(size_t)(y+1)*W];
                float *mr = &mag[(size_t)y*W]; uint8_t *dr = &dir[(size_t)y*W];
                #pragma omp simd
                for (int x = 1; x < W - 1; x++) {
                    float gx = -pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1];
                    float gy = -pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1];
                    mr[x] = sqrtf(gx*gx + gy*gy);
                    float ax = fabsf(gx), ay = fabsf(gy);
                    if (ay <= 0.41421356f * ax) dr[x] = 0;
                    else if (ay > 2.41421356f * ax) dr[x] = 2;
                    else if ((gx > 0 && gy > 0) || (gx < 0 && gy < 0)) dr[x] = 1;
                    else dr[x] = 3;
                }
            }
            #pragma omp master
            t2 = omp_get_wtime();

            #pragma omp for schedule(static)
            for (int y = 0; y < H; y++) {
                if (y == 0 || y == H - 1) { memset(&edges[(size_t)y*W], NO_EDGE, W); continue; }
                edges[(size_t)y*W] = NO_EDGE; edges[(size_t)y*W + W - 1] = NO_EDGE;
                for (int x = 1; x < W - 1; x++) {
                    size_t idx = (size_t)y*W + x;
                    float m = mag[idx], m1 = 0.f, m2 = 0.f;
                    switch (dir[idx]) {
                        case 0: m1 = mag[idx-1]; m2 = mag[idx+1]; break;
                        case 1: m1 = mag[idx-W-1]; m2 = mag[idx+W+1]; break;
                        case 2: m1 = mag[idx-W]; m2 = mag[idx+W]; break;
                        case 3: m1 = mag[idx-W+1]; m2 = mag[idx+W-1]; break;
                    }
                    float v = (m >= m1 && m >= m2) ? m : 0.f;
                    if (v >= 80.f) edges[idx] = STRONG_EDGE;
                    else if (v >= 30.f) edges[idx] = WEAK_EDGE;
                    else edges[idx] = NO_EDGE;
                }
            }
            #pragma omp master
            t3 = omp_get_wtime();

            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            int ih = H - 2, base = ih / nt, rem = ih % nt;
            int ys = 1 + tid * base + (tid < rem ? tid : rem);
            int ye = ys + base + (tid < rem ? 1 : 0);
            size_t *ms = (ys < ye) ? (stack + (size_t)(ys - 1) * W) : NULL;
            if (ys < ye) {
                size_t lt = 0;
                for (int y = ys; y < ye; y++) {
                    const uint8_t *row = &edges[(size_t)y*W];
                    for (int x = 1; x < W - 1; x++) if (row[x] == STRONG_EDGE) ms[lt++] = (size_t)y*W + x;
                }
                while (lt > 0) {
                    size_t curr = ms[--lt]; int cy = (int)(curr/W), cx = (int)(curr%W);
                    for (int dy=-1; dy<=1; dy++) {
                        int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                        for (int dx=-1; dx<=1; dx++) {
                            if (!dy && !dx) continue;
                            int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                            size_t ni=(size_t)ny*W+nx;
                            if (edges[ni]==WEAK_EDGE) { edges[ni]=STRONG_EDGE; ms[lt++]=ni; }
                        }
                    }
                }
            }
            #pragma omp barrier
            #pragma omp master
            t4 = omp_get_wtime();

            if (nt > 1) {
                int round = 0;
                while (1) {
                    int r = round & 1; size_t lt = 0;
                    if (ys < ye) {
                        if (ys > 1) {
                            const uint8_t *cr = &edges[(size_t)ys*W], *ur = &edges[(size_t)(ys-1)*W];
                            for (int x=1;x<W-1;x++) if (cr[x]==WEAK_EDGE && (ur[x-1]==STRONG_EDGE||ur[x]==STRONG_EDGE||ur[x+1]==STRONG_EDGE)) ms[lt++]=(size_t)ys*W+x;
                        }
                        if (ye < H - 1 && ye - ys > 1) {
                            const uint8_t *cr = &edges[(size_t)(ye-1)*W], *dr = &edges[(size_t)ye*W];
                            for (int x=1;x<W-1;x++) if (cr[x]==WEAK_EDGE && (dr[x-1]==STRONG_EDGE||dr[x]==STRONG_EDGE||dr[x+1]==STRONG_EDGE)) ms[lt++]=(size_t)(ye-1)*W+x;
                        }
                        if (lt > 0) {
                            #pragma omp atomic
                            seam_active[r]++;
                        }
                    }
                    #pragma omp barrier
                    if (seam_active[r] == 0) break;
                    if (tid == 0) seam_active[(round + 1) & 1] = 0;
                    if (lt > 0) {
                        for (size_t i=0;i<lt;i++) edges[ms[i]]=STRONG_EDGE;
                        while (lt > 0) {
                            size_t curr=ms[--lt]; int cy=(int)(curr/W), cx=(int)(curr%W);
                            for (int dy=-1;dy<=1;dy++) {
                                int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                                for (int dx=-1;dx<=1;dx++) {
                                    if (!dy&&!dx) continue;
                                    int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                    size_t ni=(size_t)ny*W+nx;
                                    if (edges[ni]==WEAK_EDGE) { edges[ni]=STRONG_EDGE; ms[lt++]=ni; }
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
            for (int y = 1; y < H - 1; y++) {
                uint8_t *row = &edges[(size_t)y*W];
                #pragma omp simd
                for (int x = 1; x < W - 1; x++) if (row[x] != STRONG_EDGE) row[x] = NO_EDGE;
            }
        }
        t6 = omp_get_wtime();
        out[0] += (t6 - t0); out[1] += (t1 - t0); out[2] += (t2 - t1);
        out[3] += (t3 - t2); out[4] += (t4 - t3); out[5] += (t5 - t4); out[6] += (t6 - t5);
        free(blurred); free(mag); free(dir); free(stack);
    }
    for (int i = 0; i < 7; i++) out[i] /= reps;
}

/* Helper: Loop scheduling benchmark (static vs static,1 vs dynamic,16 vs guided) on Stages 1-3+4a */
static double bench_schedule_mode(const uint8_t *img, uint8_t *edges, int W, int H, int p, int mode, int reps) {
    size_t N = (size_t)W * H;
    double tot = 0.0;
    for (int rep = 0; rep < reps; rep++) {
        float *blurred = calloc(N, sizeof(float));
        float *mag     = calloc(N, sizeof(float));
        uint8_t *dir   = calloc(N, sizeof(uint8_t));
        omp_set_num_threads(p);
        double t0 = omp_get_wtime();
        #pragma omp parallel
        {
            if (mode == 0) {
                #pragma omp for schedule(static)
                for (int y=2;y<H-2;y++) {
                    const uint8_t *r0=&img[(size_t)(y-2)*W],*r1=&img[(size_t)(y-1)*W],*r2=&img[(size_t)y*W],*r3=&img[(size_t)(y+1)*W],*r4=&img[(size_t)(y+2)*W]; float *o=&blurred[(size_t)y*W];
                    #pragma omp simd
                    for (int x=2;x<W-2;x++) o[x]=r0[x-2]*GAUSS_5X5[0][0]+r0[x-1]*GAUSS_5X5[0][1]+r0[x]*GAUSS_5X5[0][2]+r0[x+1]*GAUSS_5X5[0][3]+r0[x+2]*GAUSS_5X5[0][4]+r1[x-2]*GAUSS_5X5[1][0]+r1[x-1]*GAUSS_5X5[1][1]+r1[x]*GAUSS_5X5[1][2]+r1[x+1]*GAUSS_5X5[1][3]+r1[x+2]*GAUSS_5X5[1][4]+r2[x-2]*GAUSS_5X5[2][0]+r2[x-1]*GAUSS_5X5[2][1]+r2[x]*GAUSS_5X5[2][2]+r2[x+1]*GAUSS_5X5[2][3]+r2[x+2]*GAUSS_5X5[2][4]+r3[x-2]*GAUSS_5X5[3][0]+r3[x-1]*GAUSS_5X5[3][1]+r3[x]*GAUSS_5X5[3][2]+r3[x+1]*GAUSS_5X5[3][3]+r3[x+2]*GAUSS_5X5[3][4]+r4[x-2]*GAUSS_5X5[4][0]+r4[x-1]*GAUSS_5X5[4][1]+r4[x]*GAUSS_5X5[4][2]+r4[x+1]*GAUSS_5X5[4][3]+r4[x+2]*GAUSS_5X5[4][4];
                }
                #pragma omp for schedule(static)
                for (int y=1;y<H-1;y++) {
                    const float *pr=&blurred[(size_t)(y-1)*W],*cu=&blurred[(size_t)y*W],*nx=&blurred[(size_t)(y+1)*W]; float *mr=&mag[(size_t)y*W]; uint8_t *dr=&dir[(size_t)y*W];
                    #pragma omp simd
                    for (int x=1;x<W-1;x++) { float gx=-pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1]; float gy=-pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1]; mr[x]=sqrtf(gx*gx+gy*gy); float ax=fabsf(gx),ay=fabsf(gy); dr[x]=(ay<=0.41421356f*ax)?0:((ay>2.41421356f*ax)?2:(((gx>0&&gy>0)||(gx<0&&gy<0))?1:3)); }
                }
                #pragma omp for schedule(static) nowait
                for (int y=1;y<H-1;y++) {
                    for (int x=1;x<W-1;x++) { size_t i=(size_t)y*W+x; float m=mag[i],m1=0,m2=0; switch(dir[i]){case 0:m1=mag[i-1];m2=mag[i+1];break;case 1:m1=mag[i-W-1];m2=mag[i+W+1];break;case 2:m1=mag[i-W];m2=mag[i+W];break;case 3:m1=mag[i-W+1];m2=mag[i+W-1];break;} float v=(m>=m1&&m>=m2)?m:0.f; edges[i]=(v>=80.f)?255:((v>=30.f)?128:0); }
                }
            } else if (mode == 1) {
                #pragma omp for schedule(static, 1)
                for (int y=2;y<H-2;y++) {
                    const uint8_t *r0=&img[(size_t)(y-2)*W],*r1=&img[(size_t)(y-1)*W],*r2=&img[(size_t)y*W],*r3=&img[(size_t)(y+1)*W],*r4=&img[(size_t)(y+2)*W]; float *o=&blurred[(size_t)y*W];
                    #pragma omp simd
                    for (int x=2;x<W-2;x++) o[x]=r0[x-2]*GAUSS_5X5[0][0]+r0[x-1]*GAUSS_5X5[0][1]+r0[x]*GAUSS_5X5[0][2]+r0[x+1]*GAUSS_5X5[0][3]+r0[x+2]*GAUSS_5X5[0][4]+r1[x-2]*GAUSS_5X5[1][0]+r1[x-1]*GAUSS_5X5[1][1]+r1[x]*GAUSS_5X5[1][2]+r1[x+1]*GAUSS_5X5[1][3]+r1[x+2]*GAUSS_5X5[1][4]+r2[x-2]*GAUSS_5X5[2][0]+r2[x-1]*GAUSS_5X5[2][1]+r2[x]*GAUSS_5X5[2][2]+r2[x+1]*GAUSS_5X5[2][3]+r2[x+2]*GAUSS_5X5[2][4]+r3[x-2]*GAUSS_5X5[3][0]+r3[x-1]*GAUSS_5X5[3][1]+r3[x]*GAUSS_5X5[3][2]+r3[x+1]*GAUSS_5X5[3][3]+r3[x+2]*GAUSS_5X5[3][4]+r4[x-2]*GAUSS_5X5[4][0]+r4[x-1]*GAUSS_5X5[4][1]+r4[x]*GAUSS_5X5[4][2]+r4[x+1]*GAUSS_5X5[4][3]+r4[x+2]*GAUSS_5X5[4][4];
                }
                #pragma omp for schedule(static, 1)
                for (int y=1;y<H-1;y++) {
                    const float *pr=&blurred[(size_t)(y-1)*W],*cu=&blurred[(size_t)y*W],*nx=&blurred[(size_t)(y+1)*W]; float *mr=&mag[(size_t)y*W]; uint8_t *dr=&dir[(size_t)y*W];
                    #pragma omp simd
                    for (int x=1;x<W-1;x++) { float gx=-pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1]; float gy=-pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1]; mr[x]=sqrtf(gx*gx+gy*gy); float ax=fabsf(gx),ay=fabsf(gy); dr[x]=(ay<=0.41421356f*ax)?0:((ay>2.41421356f*ax)?2:(((gx>0&&gy>0)||(gx<0&&gy<0))?1:3)); }
                }
                #pragma omp for schedule(static, 1) nowait
                for (int y=1;y<H-1;y++) {
                    for (int x=1;x<W-1;x++) { size_t i=(size_t)y*W+x; float m=mag[i],m1=0,m2=0; switch(dir[i]){case 0:m1=mag[i-1];m2=mag[i+1];break;case 1:m1=mag[i-W-1];m2=mag[i+W+1];break;case 2:m1=mag[i-W];m2=mag[i+W];break;case 3:m1=mag[i-W+1];m2=mag[i+W-1];break;} float v=(m>=m1&&m>=m2)?m:0.f; edges[i]=(v>=80.f)?255:((v>=30.f)?128:0); }
                }
            } else if (mode == 2) {
                #pragma omp for schedule(dynamic, 16)
                for (int y=2;y<H-2;y++) {
                    const uint8_t *r0=&img[(size_t)(y-2)*W],*r1=&img[(size_t)(y-1)*W],*r2=&img[(size_t)y*W],*r3=&img[(size_t)(y+1)*W],*r4=&img[(size_t)(y+2)*W]; float *o=&blurred[(size_t)y*W];
                    #pragma omp simd
                    for (int x=2;x<W-2;x++) o[x]=r0[x-2]*GAUSS_5X5[0][0]+r0[x-1]*GAUSS_5X5[0][1]+r0[x]*GAUSS_5X5[0][2]+r0[x+1]*GAUSS_5X5[0][3]+r0[x+2]*GAUSS_5X5[0][4]+r1[x-2]*GAUSS_5X5[1][0]+r1[x-1]*GAUSS_5X5[1][1]+r1[x]*GAUSS_5X5[1][2]+r1[x+1]*GAUSS_5X5[1][3]+r1[x+2]*GAUSS_5X5[1][4]+r2[x-2]*GAUSS_5X5[2][0]+r2[x-1]*GAUSS_5X5[2][1]+r2[x]*GAUSS_5X5[2][2]+r2[x+1]*GAUSS_5X5[2][3]+r2[x+2]*GAUSS_5X5[2][4]+r3[x-2]*GAUSS_5X5[3][0]+r3[x-1]*GAUSS_5X5[3][1]+r3[x]*GAUSS_5X5[3][2]+r3[x+1]*GAUSS_5X5[3][3]+r3[x+2]*GAUSS_5X5[3][4]+r4[x-2]*GAUSS_5X5[4][0]+r4[x-1]*GAUSS_5X5[4][1]+r4[x]*GAUSS_5X5[4][2]+r4[x+1]*GAUSS_5X5[4][3]+r4[x+2]*GAUSS_5X5[4][4];
                }
                #pragma omp for schedule(dynamic, 16)
                for (int y=1;y<H-1;y++) {
                    const float *pr=&blurred[(size_t)(y-1)*W],*cu=&blurred[(size_t)y*W],*nx=&blurred[(size_t)(y+1)*W]; float *mr=&mag[(size_t)y*W]; uint8_t *dr=&dir[(size_t)y*W];
                    #pragma omp simd
                    for (int x=1;x<W-1;x++) { float gx=-pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1]; float gy=-pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1]; mr[x]=sqrtf(gx*gx+gy*gy); float ax=fabsf(gx),ay=fabsf(gy); dr[x]=(ay<=0.41421356f*ax)?0:((ay>2.41421356f*ax)?2:(((gx>0&&gy>0)||(gx<0&&gy<0))?1:3)); }
                }
                #pragma omp for schedule(dynamic, 16) nowait
                for (int y=1;y<H-1;y++) {
                    for (int x=1;x<W-1;x++) { size_t i=(size_t)y*W+x; float m=mag[i],m1=0,m2=0; switch(dir[i]){case 0:m1=mag[i-1];m2=mag[i+1];break;case 1:m1=mag[i-W-1];m2=mag[i+W+1];break;case 2:m1=mag[i-W];m2=mag[i+W];break;case 3:m1=mag[i-W+1];m2=mag[i+W-1];break;} float v=(m>=m1&&m>=m2)?m:0.f; edges[i]=(v>=80.f)?255:((v>=30.f)?128:0); }
                }
            } else {
                #pragma omp for schedule(guided)
                for (int y=2;y<H-2;y++) {
                    const uint8_t *r0=&img[(size_t)(y-2)*W],*r1=&img[(size_t)(y-1)*W],*r2=&img[(size_t)y*W],*r3=&img[(size_t)(y+1)*W],*r4=&img[(size_t)(y+2)*W]; float *o=&blurred[(size_t)y*W];
                    #pragma omp simd
                    for (int x=2;x<W-2;x++) o[x]=r0[x-2]*GAUSS_5X5[0][0]+r0[x-1]*GAUSS_5X5[0][1]+r0[x]*GAUSS_5X5[0][2]+r0[x+1]*GAUSS_5X5[0][3]+r0[x+2]*GAUSS_5X5[0][4]+r1[x-2]*GAUSS_5X5[1][0]+r1[x-1]*GAUSS_5X5[1][1]+r1[x]*GAUSS_5X5[1][2]+r1[x+1]*GAUSS_5X5[1][3]+r1[x+2]*GAUSS_5X5[1][4]+r2[x-2]*GAUSS_5X5[2][0]+r2[x-1]*GAUSS_5X5[2][1]+r2[x]*GAUSS_5X5[2][2]+r2[x+1]*GAUSS_5X5[2][3]+r2[x+2]*GAUSS_5X5[2][4]+r3[x-2]*GAUSS_5X5[3][0]+r3[x-1]*GAUSS_5X5[3][1]+r3[x]*GAUSS_5X5[3][2]+r3[x+1]*GAUSS_5X5[3][3]+r3[x+2]*GAUSS_5X5[3][4]+r4[x-2]*GAUSS_5X5[4][0]+r4[x-1]*GAUSS_5X5[4][1]+r4[x]*GAUSS_5X5[4][2]+r4[x+1]*GAUSS_5X5[4][3]+r4[x+2]*GAUSS_5X5[4][4];
                }
                #pragma omp for schedule(guided)
                for (int y=1;y<H-1;y++) {
                    const float *pr=&blurred[(size_t)(y-1)*W],*cu=&blurred[(size_t)y*W],*nx=&blurred[(size_t)(y+1)*W]; float *mr=&mag[(size_t)y*W]; uint8_t *dr=&dir[(size_t)y*W];
                    #pragma omp simd
                    for (int x=1;x<W-1;x++) { float gx=-pr[x-1]+pr[x+1]-2.f*cu[x-1]+2.f*cu[x+1]-nx[x-1]+nx[x+1]; float gy=-pr[x-1]-2.f*pr[x]-pr[x+1]+nx[x-1]+2.f*nx[x]+nx[x+1]; mr[x]=sqrtf(gx*gx+gy*gy); float ax=fabsf(gx),ay=fabsf(gy); dr[x]=(ay<=0.41421356f*ax)?0:((ay>2.41421356f*ax)?2:(((gx>0&&gy>0)||(gx<0&&gy<0))?1:3)); }
                }
                #pragma omp for schedule(guided) nowait
                for (int y=1;y<H-1;y++) {
                    for (int x=1;x<W-1;x++) { size_t i=(size_t)y*W+x; float m=mag[i],m1=0,m2=0; switch(dir[i]){case 0:m1=mag[i-1];m2=mag[i+1];break;case 1:m1=mag[i-W-1];m2=mag[i+W+1];break;case 2:m1=mag[i-W];m2=mag[i+W];break;case 3:m1=mag[i-W+1];m2=mag[i+W-1];break;} float v=(m>=m1&&m>=m2)?m:0.f; edges[i]=(v>=80.f)?255:((v>=30.f)?128:0); }
                }
            }
        }
        double t1 = omp_get_wtime();
        tot += (t1 - t0);
        free(blurred); free(mag); free(dir);
    }
    return tot / reps;
}

/* Helper: Stress-test Hysteresis comparing Sequential single-thread seam stitching vs Parallel Iterative Seam Stitching */
static void bench_seam_stress(int W, int H) {
    size_t N = (size_t)W * H;
    uint8_t *tpl = calloc(N, 1);
    uint8_t *ref = malloc(N);
    uint8_t *buf = malloc(N);
    size_t *stack = malloc(N * sizeof(size_t));

    /* Dense mesh of weak edge bands spanning the entire height H, with strong anchors ONLY in top 4 rows
     * -> Local DFS only fills band 0; bands 1..p-1 must be propagated across seams!
     * Also add dense horizontal crossbars inside every band so each band has heavy work (~25% of image pixels). */
    for (int y = 4; y < H - 4; y++) {
        for (int x = 4; x < W - 4; x++) {
            if ((x % 3 == 0) || (y % 4 == 0 && (x % 6 != 1))) {
                tpl[(size_t)y * W + x] = WEAK_EDGE;
            }
        }
    }
    for (int x = 4; x < W - 4; x += 3) {
        tpl[(size_t)4 * W + x] = STRONG_EDGE;
    }

    /* Reference sequential DFS */
    memcpy(ref, tpl, N);
    double t_seq0 = omp_get_wtime();
    size_t top = 0;
    for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (ref[(size_t)y*W+x]==STRONG_EDGE) stack[top++]=(size_t)y*W+x;
    while (top > 0) {
        size_t c = stack[--top]; int cy=(int)(c/W), cx=(int)(c%W);
        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<=0||ny>=H-1) continue;
            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                size_t ni=(size_t)ny*W+nx; if (ref[ni]==WEAK_EDGE) { ref[ni]=STRONG_EDGE; stack[top++]=ni; }
            }
        }
    }
    for (size_t i=0;i<N;i++) if (ref[i]!=STRONG_EDGE) ref[i]=NO_EDGE;
    double t_seq = omp_get_wtime() - t_seq0;
    printf("SEAM_STRESS_SEQ %.5f\n", t_seq);

    int ps[] = {2, 4, 6, 8, 12};
    for (int ci = 0; ci < 5; ci++) {
        int p = ps[ci];
        double t_single = 0.0, t_par_iter = 0.0;
        int ok1 = 1, ok2 = 1;
        int reps = 5;
        for (int rep = 0; rep < reps; rep++) {
            /* Variant A: Local DFS + #pragma omp single seam stitching */
            memcpy(buf, tpl, N);
            omp_set_num_threads(p);
            double ta = omp_get_wtime();
            #pragma omp parallel
            {
                int tid = omp_get_thread_num(), nt = omp_get_num_threads();
                int ih = H - 2, base = ih / nt, rem = ih % nt;
                int ys = 1 + tid*base + (tid<rem?tid:rem);
                int ye = ys + base + (tid<rem?1:0);
                size_t *ms = (ys < ye) ? (stack + (size_t)(ys - 1)*W) : NULL;
                if (ys < ye) {
                    size_t lt = 0;
                    for (int y=ys;y<ye;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]==STRONG_EDGE) ms[lt++]=(size_t)y*W+x;
                    while (lt > 0) {
                        size_t c = ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; ms[lt++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp barrier
                #pragma omp single
                {
                    size_t st = 0;
                    for (int t = 0; t < nt - 1; t++) {
                        int seam_y = 1 + (t + 1)*base + ((t + 1) < rem ? (t + 1) : rem);
                        if (seam_y <= 1 || seam_y >= H - 1) continue;
                        for (int x = 1; x < W - 1; x++) {
                            if (buf[(size_t)(seam_y-1)*W+x] == STRONG_EDGE)
                                for (int dx=-1;dx<=1;dx++) { int nx=x+dx; if (nx>0&&nx<W-1&&buf[(size_t)seam_y*W+nx]==WEAK_EDGE) { buf[(size_t)seam_y*W+nx]=STRONG_EDGE; stack[st++]=(size_t)seam_y*W+nx; } }
                            if (buf[(size_t)seam_y*W+x] == STRONG_EDGE)
                                for (int dx=-1;dx<=1;dx++) { int nx=x+dx; if (nx>0&&nx<W-1&&buf[(size_t)(seam_y-1)*W+nx]==WEAK_EDGE) { buf[(size_t)(seam_y-1)*W+nx]=STRONG_EDGE; stack[st++]=(size_t)(seam_y-1)*W+nx; } }
                        }
                    }
                    while (st > 0) {
                        size_t c = stack[--st]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<=0||ny>=H-1) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; stack[st++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp for schedule(static) nowait
                for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]!=STRONG_EDGE) buf[(size_t)y*W+x]=NO_EDGE;
            }
            t_single += (omp_get_wtime() - ta);
            if (!verify_edges(ref, buf, N)) ok1 = 0;

            /* Variant B: Parallel Iterative Seam Stitching (as in canny_omp.c) */
            memcpy(buf, tpl, N);
            int seam_active[2] = {0, 0};
            double tb = omp_get_wtime();
            #pragma omp parallel
            {
                int tid = omp_get_thread_num(), nt = omp_get_num_threads();
                int ih = H - 2, base = ih / nt, rem = ih % nt;
                int ys = 1 + tid*base + (tid<rem?tid:rem);
                int ye = ys + base + (tid<rem?1:0);
                size_t *ms = (ys < ye) ? (stack + (size_t)(ys - 1)*W) : NULL;
                if (ys < ye) {
                    size_t lt = 0;
                    for (int y=ys;y<ye;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]==STRONG_EDGE) ms[lt++]=(size_t)y*W+x;
                    while (lt > 0) {
                        size_t c = ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; ms[lt++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp barrier
                int round = 0;
                while (1) {
                    int r = round & 1; size_t lt = 0;
                    if (ys < ye) {
                        if (ys > 1) {
                            const uint8_t *cr=&buf[(size_t)ys*W], *ur=&buf[(size_t)(ys-1)*W];
                            for (int x=1;x<W-1;x++) if (cr[x]==WEAK_EDGE && (ur[x-1]==STRONG_EDGE||ur[x]==STRONG_EDGE||ur[x+1]==STRONG_EDGE)) ms[lt++]=(size_t)ys*W+x;
                        }
                        if (ye < H - 1 && ye - ys > 1) {
                            const uint8_t *cr=&buf[(size_t)(ye-1)*W], *dr=&buf[(size_t)ye*W];
                            for (int x=1;x<W-1;x++) if (cr[x]==WEAK_EDGE && (dr[x-1]==STRONG_EDGE||dr[x]==STRONG_EDGE||dr[x+1]==STRONG_EDGE)) ms[lt++]=(size_t)(ye-1)*W+x;
                        }
                        if (lt > 0) {
                            #pragma omp atomic
                            seam_active[r]++;
                        }
                    }
                    #pragma omp barrier
                    if (seam_active[r] == 0) break;
                    if (tid == 0) seam_active[(round + 1) & 1] = 0;
                    if (lt > 0) {
                        for (size_t i=0;i<lt;i++) buf[ms[i]]=STRONG_EDGE;
                        while (lt > 0) {
                            size_t c = ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                            for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                                for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                    size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; ms[lt++]=ni; }
                                }
                            }
                        }
                    }
                    #pragma omp barrier
                    round++;
                }
                #pragma omp for schedule(static) nowait
                for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]!=STRONG_EDGE) buf[(size_t)y*W+x]=NO_EDGE;
            }
            t_par_iter += (omp_get_wtime() - tb);
            if (!verify_edges(ref, buf, N)) ok2 = 0;
        }
        printf("SEAM_STRESS p=%d single=%.5f par_iter=%.5f ok=%d/%d\n", p, t_single/reps, t_par_iter/reps, ok1, ok2);
    }
    free(tpl); free(ref); free(buf); free(stack);
}

/* Also stress-test with strong anchors scattered in EVERY OTHER band (bands 0, 2, 4, ...) so multiple bands propagate in parallel on Round 1! */
static void bench_seam_stress_multi_seed(int W, int H) {
    size_t N = (size_t)W * H;
    uint8_t *tpl = calloc(N, 1);
    uint8_t *ref = malloc(N);
    uint8_t *buf = malloc(N);
    size_t *stack = malloc(N * sizeof(size_t));

    /* Dense weak mesh everywhere EXCEPT thin gaps every 256 rows so local DFS stays confined to sub-strips;
     * strong anchors placed ONLY on rows right above each thread boundary! */
    for (int y = 4; y < H - 4; y++) {
        for (int x = 4; x < W - 4; x++) {
            if ((x % 2 == 0) || (y % 3 == 0)) tpl[(size_t)y * W + x] = WEAK_EDGE;
        }
    }
    /* Create strong seed clusters at y = 2, and every ~700 rows? Actually test p-independent horizontal weak stripes */
    /* Better: put 1 vertical barrier per horizontal block of 64 cols, with alternating strong seeds at top/bottom of different blocks ->
     * many independent long weak regions crossing seams in parallel! */
    memset(tpl, 0, N);
    for (int y = 2; y < H - 2; y++) {
        for (int x = 2; x < W - 2; x++) {
            if (x % 32 != 0 && ((x % 2 == 0) || (y % 3 == 0))) {
                tpl[(size_t)y * W + x] = WEAK_EDGE;
            }
        }
    }
    /* Strong anchors on row y=2 for even columns, and row y=H-3 for odd columns -> all columns cross seams from both top and bottom! */
    for (int bx = 0; bx < (W - 4) / 32; bx++) {
        int x0 = 2 + bx * 32 + 2;
        if (bx % 2 == 0) tpl[(size_t)2 * W + x0] = STRONG_EDGE;
        else             tpl[(size_t)(H - 3) * W + x0] = STRONG_EDGE;
    }

    memcpy(ref, tpl, N);
    double t_seq0 = omp_get_wtime();
    size_t top = 0;
    for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (ref[(size_t)y*W+x]==STRONG_EDGE) stack[top++]=(size_t)y*W+x;
    while (top > 0) {
        size_t c = stack[--top]; int cy=(int)(c/W), cx=(int)(c%W);
        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<=0||ny>=H-1) continue;
            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                size_t ni=(size_t)ny*W+nx; if (ref[ni]==WEAK_EDGE) { ref[ni]=STRONG_EDGE; stack[top++]=ni; }
            }
        }
    }
    for (size_t i=0;i<N;i++) if (ref[i]!=STRONG_EDGE) ref[i]=NO_EDGE;
    double t_seq = omp_get_wtime() - t_seq0;
    printf("SEAM_MULTI_SEQ %.5f\n", t_seq);

    int ps[] = {2, 4, 6, 8, 12};
    for (int ci = 0; ci < 5; ci++) {
        int p = ps[ci];
        double t_single = 0.0, t_par_iter = 0.0;
        int ok1 = 1, ok2 = 1;
        int reps = 5;
        for (int rep = 0; rep < reps; rep++) {
            memcpy(buf, tpl, N);
            omp_set_num_threads(p);
            double ta = omp_get_wtime();
            #pragma omp parallel
            {
                int tid = omp_get_thread_num(), nt = omp_get_num_threads();
                int ih = H - 2, base = ih / nt, rem = ih % nt;
                int ys = 1 + tid*base + (tid<rem?tid:rem);
                int ye = ys + base + (tid<rem?1:0);
                size_t *ms = (ys < ye) ? (stack + (size_t)(ys - 1)*W) : NULL;
                if (ys < ye) {
                    size_t lt = 0;
                    for (int y=ys;y<ye;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]==STRONG_EDGE) ms[lt++]=(size_t)y*W+x;
                    while (lt > 0) {
                        size_t c = ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; ms[lt++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp barrier
                #pragma omp single
                {
                    size_t st = 0;
                    for (int t = 0; t < nt - 1; t++) {
                        int seam_y = 1 + (t + 1)*base + ((t + 1) < rem ? (t + 1) : rem);
                        if (seam_y <= 1 || seam_y >= H - 1) continue;
                        for (int x = 1; x < W - 1; x++) {
                            if (buf[(size_t)(seam_y-1)*W+x] == STRONG_EDGE)
                                for (int dx=-1;dx<=1;dx++) { int nx=x+dx; if (nx>0&&nx<W-1&&buf[(size_t)seam_y*W+nx]==WEAK_EDGE) { buf[(size_t)seam_y*W+nx]=STRONG_EDGE; stack[st++]=(size_t)seam_y*W+nx; } }
                            if (buf[(size_t)seam_y*W+x] == STRONG_EDGE)
                                for (int dx=-1;dx<=1;dx++) { int nx=x+dx; if (nx>0&&nx<W-1&&buf[(size_t)(seam_y-1)*W+nx]==WEAK_EDGE) { buf[(size_t)(seam_y-1)*W+nx]=STRONG_EDGE; stack[st++]=(size_t)(seam_y-1)*W+nx; } }
                        }
                    }
                    while (st > 0) {
                        size_t c = stack[--st]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<=0||ny>=H-1) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; stack[st++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp for schedule(static) nowait
                for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]!=STRONG_EDGE) buf[(size_t)y*W+x]=NO_EDGE;
            }
            t_single += (omp_get_wtime() - ta);
            if (!verify_edges(ref, buf, N)) ok1 = 0;

            memcpy(buf, tpl, N);
            int seam_active[2] = {0, 0};
            double tb = omp_get_wtime();
            #pragma omp parallel
            {
                int tid = omp_get_thread_num(), nt = omp_get_num_threads();
                int ih = H - 2, base = ih / nt, rem = ih % nt;
                int ys = 1 + tid*base + (tid<rem?tid:rem);
                int ye = ys + base + (tid<rem?1:0);
                size_t *ms = (ys < ye) ? (stack + (size_t)(ys - 1)*W) : NULL;
                if (ys < ye) {
                    size_t lt = 0;
                    for (int y=ys;y<ye;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]==STRONG_EDGE) ms[lt++]=(size_t)y*W+x;
                    while (lt > 0) {
                        size_t c = ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                        for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                            for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; ms[lt++]=ni; }
                            }
                        }
                    }
                }
                #pragma omp barrier
                int round = 0;
                while (1) {
                    int r = round & 1; size_t lt = 0;
                    if (ys < ye) {
                        if (ys > 1) {
                            const uint8_t *cr=&buf[(size_t)ys*W], *ur=&buf[(size_t)(ys-1)*W];
                            for (int x=1;x<W-1;x++) if (cr[x]==WEAK_EDGE && (ur[x-1]==STRONG_EDGE||ur[x]==STRONG_EDGE||ur[x+1]==STRONG_EDGE)) ms[lt++]=(size_t)ys*W+x;
                        }
                        if (ye < H - 1 && ye - ys > 1) {
                            const uint8_t *cr=&buf[(size_t)(ye-1)*W], *dr=&buf[(size_t)ye*W];
                            for (int x=1;x<W-1;x++) if (cr[x]==WEAK_EDGE && (dr[x-1]==STRONG_EDGE||dr[x]==STRONG_EDGE||dr[x+1]==STRONG_EDGE)) ms[lt++]=(size_t)(ye-1)*W+x;
                        }
                        if (lt > 0) {
                            #pragma omp atomic
                            seam_active[r]++;
                        }
                    }
                    #pragma omp barrier
                    if (seam_active[r] == 0) break;
                    if (tid == 0) seam_active[(round + 1) & 1] = 0;
                    if (lt > 0) {
                        for (size_t i=0;i<lt;i++) buf[ms[i]]=STRONG_EDGE;
                        while (lt > 0) {
                            size_t c = ms[--lt]; int cy=(int)(c/W), cx=(int)(c%W);
                            for (int dy=-1;dy<=1;dy++) { int ny=cy+dy; if (ny<ys||ny>=ye) continue;
                                for (int dx=-1;dx<=1;dx++) { if (!dy&&!dx) continue; int nx=cx+dx; if (nx<=0||nx>=W-1) continue;
                                    size_t ni=(size_t)ny*W+nx; if (buf[ni]==WEAK_EDGE) { buf[ni]=STRONG_EDGE; ms[lt++]=ni; }
                                }
                            }
                        }
                    }
                    #pragma omp barrier
                    round++;
                }
                #pragma omp for schedule(static) nowait
                for (int y=1;y<H-1;y++) for (int x=1;x<W-1;x++) if (buf[(size_t)y*W+x]!=STRONG_EDGE) buf[(size_t)y*W+x]=NO_EDGE;
            }
            t_par_iter += (omp_get_wtime() - tb);
            if (!verify_edges(ref, buf, N)) ok2 = 0;
        }
        printf("SEAM_MULTI p=%d single=%.5f par_iter=%.5f ok=%d/%d\n", p, t_single/reps, t_par_iter/reps, ok1, ok2);
    }
    free(tpl); free(ref); free(buf); free(stack);
}

int main(void) {
    float low = 30.0f, high = 80.0f;
    int ps[] = {1, 2, 4, 6, 8, 12};

    /* 1. Strong scaling on 4096x4096 (warm-up + 5 reps) */
    {
        int W = 4096, H = 4096;
        size_t N = (size_t)W * H;
        uint8_t *img = malloc(N), *es = calloc(N, 1), *ep = calloc(N, 1);
        generate_test_image(img, W, H);
        /* Warm up CPU + OpenMP thread pool */
        canny_sequential(img, es, W, H, low, high);
        canny_parallel_best(img, ep, W, H, low, high, 12);

        double t_seq = 0.0;
        int reps = 5;
        for (int r = 0; r < reps; r++) t_seq += canny_sequential(img, es, W, H, low, high);
        t_seq /= reps;
        printf("STRONG_4096 SEQ %.6f\n", t_seq);

        for (int i = 0; i < 6; i++) {
            int p = ps[i];
            double sum = 0.0, times[5];
            int ok = 1;
            for (int r = 0; r < reps; r++) {
                times[r] = canny_parallel_best(img, ep, W, H, low, high, p);
                sum += times[r];
                if (!verify_edges(es, ep, N)) ok = 0;
            }
            double mean = sum / reps, var = 0.0;
            for (int r = 0; r < reps; r++) var += (times[r] - mean) * (times[r] - mean);
            double sd = sqrt(var / reps);
            double sp = t_seq / mean;
            double eff = (sp / p) * 100.0;
            double kf = (p > 1) ? (((1.0 / sp) - (1.0 / p)) / (1.0 - (1.0 / p))) : 0.0;
            printf("STRONG_4096 p=%d mean=%.6f sd=%.6f sp=%.4f eff=%.2f kf=%.4f ok=%d\n",
                   p, mean, sd, sp, eff, kf, ok);
        }

        /* 3. Stage breakdown on 4096x4096 (5 reps) */
        for (int i = 0; i < 6; i++) {
            double st[7];
            bench_stages(img, ep, W, H, ps[i], 5, st);
            printf("STAGE_4096 p=%d total=%.6f gauss=%.6f sobel=%.6f nms=%.6f dfs=%.6f seam=%.6f clean=%.6f\n",
                   ps[i], st[0], st[1], st[2], st[3], st[4], st[5], st[6]);
        }

        /* 4. Loop scheduling comparison on 4096x4096 (5 reps) */
        const char *mnames[] = {"static", "static_1", "dynamic_16", "guided"};
        for (int m = 0; m < 4; m++) {
            for (int i = 1; i < 6; i++) {
                double t = bench_schedule_mode(img, ep, W, H, ps[i], m, 5);
                printf("SCHED_4096 mode=%s p=%d mean=%.6f\n", mnames[m], ps[i], t);
            }
        }
        free(img); free(es); free(ep);
    }

    /* 2. Amdahl effect across image sizes */
    {
        int sizes[] = {64, 100, 128, 256, 512, 1024, 2048, 4096};
        for (int s = 0; s < 8; s++) {
            int S = sizes[s];
            size_t N = (size_t)S * S;
            uint8_t *img = malloc(N), *es = calloc(N, 1), *ep = calloc(N, 1);
            generate_test_image(img, S, S);
            int reps = (S <= 128) ? 50 : ((S <= 512) ? 15 : 5);
            /* warm up */
            canny_sequential(img, es, S, S, low, high);
            double ts = 0.0;
            for (int r = 0; r < reps; r++) ts += canny_sequential(img, es, S, S, low, high);
            ts /= reps;
            printf("AMDAHL size=%d SEQ=%.6f", S, ts);
            for (int i = 0; i < 6; i++) {
                int p = ps[i];
                double tp = 0.0;
                for (int r = 0; r < reps; r++) tp += canny_parallel_best(img, ep, S, S, low, high, p);
                tp /= reps;
                printf(" p%d=%.6f", p, tp);
            }
            printf("\n");
            free(img); free(es); free(ep);
        }
    }

    /* 5. Seam stitching stress tests */
    bench_seam_stress(4096, 4096);
    bench_seam_stress_multi_seed(4096, 4096);
    return 0;
}
