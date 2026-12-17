#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define STRONG_EDGE 255
#define WEAK_EDGE   128
#define NO_EDGE     0

/* Nguong kich hoat song song: menh de if tranh cham hon tuan tu voi anh nho */
#define PARALLEL_PIXEL_THRESHOLD ((size_t)16384)

static const float GAUSS_5X5[5][5] = {
    { 2.0f/159,  4.0f/159,  5.0f/159,  4.0f/159, 2.0f/159 },
    { 4.0f/159,  9.0f/159, 12.0f/159,  9.0f/159, 4.0f/159 },
    { 5.0f/159, 12.0f/159, 15.0f/159, 12.0f/159, 5.0f/159 },
    { 4.0f/159,  9.0f/159, 12.0f/159,  9.0f/159, 4.0f/159 },
    { 2.0f/159,  4.0f/159,  5.0f/159,  4.0f/159, 2.0f/159 }
};

/* ============================================================================
 * TIEN ICH: SINH ANH MAU DO PHAN GIAI CAO & XUAT FILE PGM
 * ============================================================================ */
void generate_test_image(uint8_t *img, int W, int H) {
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            img[(size_t)y * W + x] = (uint8_t)(20 + (40 * x) / W + (30 * y) / H);
        }
    }

    int x1 = W / 6, y1 = H / 6, x2 = (W * 5) / 6, y2 = (H * 5) / 6;
    for (int y = y1; y < y2; y++) {
        for (int x = x1; x < x2; x++) {
            img[(size_t)y * W + x] = 140;
        }
    }

    int cx = W / 2, cy = H / 2;
    int r_outer = (W < H ? W : H) / 3;
    int r_inner = r_outer / 2;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            long dx = x - cx, dy = y - cy;
            long d2 = dx * dx + dy * dy;
            if (d2 <= (long)r_outer * r_outer) img[(size_t)y * W + x] = 220;
            if (d2 <= (long)r_inner * r_inner) img[(size_t)y * W + x] = 60;
        }
    }

    srand(42);
    for (size_t i = 0; i < (size_t)W * H; i++) {
        int noise = (rand() % 15) - 7;
        int val = (int)img[i] + noise;
        img[i] = (uint8_t)(val < 0 ? 0 : (val > 255 ? 255 : val));
    }
}

void save_pgm(const char *filename, const uint8_t *img, int W, int H) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) return;
    fprintf(fp, "P5\n%d %d\n255\n", W, H);
    fwrite(img, 1, (size_t)W * H, fp);
    fclose(fp);
}

/* ============================================================================
 * CAC HAM XU LY DUNG CHUNG CHO MOT HANG / MOT DAI (KHONG TRUNG LAP LOGIC)
 * Bao dam tuan tu & song song xuat phat tu cung thuat toan toi uu nhat
 * ============================================================================ */
static inline void gaussian_blur_row(const uint8_t * __restrict__ img,
                                     float * __restrict__ blurred,
                                     int W, int y) {
    const uint8_t *r0 = &img[(size_t)(y - 2) * W];
    const uint8_t *r1 = &img[(size_t)(y - 1) * W];
    const uint8_t *r2 = &img[(size_t)y * W];
    const uint8_t *r3 = &img[(size_t)(y + 1) * W];
    const uint8_t *r4 = &img[(size_t)(y + 2) * W];
    float *out_row    = &blurred[(size_t)y * W];

    #pragma omp simd
    for (int x = 2; x < W - 2; x++) {
        float sum =
            r0[x-2]*GAUSS_5X5[0][0] + r0[x-1]*GAUSS_5X5[0][1] + r0[x]*GAUSS_5X5[0][2] + r0[x+1]*GAUSS_5X5[0][3] + r0[x+2]*GAUSS_5X5[0][4] +
            r1[x-2]*GAUSS_5X5[1][0] + r1[x-1]*GAUSS_5X5[1][1] + r1[x]*GAUSS_5X5[1][2] + r1[x+1]*GAUSS_5X5[1][3] + r1[x+2]*GAUSS_5X5[1][4] +
            r2[x-2]*GAUSS_5X5[2][0] + r2[x-1]*GAUSS_5X5[2][1] + r2[x]*GAUSS_5X5[2][2] + r2[x+1]*GAUSS_5X5[2][3] + r2[x+2]*GAUSS_5X5[2][4] +
            r3[x-2]*GAUSS_5X5[3][0] + r3[x-1]*GAUSS_5X5[3][1] + r3[x]*GAUSS_5X5[3][2] + r3[x+1]*GAUSS_5X5[3][3] + r3[x+2]*GAUSS_5X5[3][4] +
            r4[x-2]*GAUSS_5X5[4][0] + r4[x-1]*GAUSS_5X5[4][1] + r4[x]*GAUSS_5X5[4][2] + r4[x+1]*GAUSS_5X5[4][3] + r4[x+2]*GAUSS_5X5[4][4];
        out_row[x] = sum;
    }
}

static inline void sobel_gradient_row(const float * __restrict__ blurred,
                                      float * __restrict__ mag,
                                      uint8_t * __restrict__ dir,
                                      int W, int y) {
    const float *prev = &blurred[(size_t)(y - 1) * W];
    const float *curr = &blurred[(size_t)y * W];
    const float *next = &blurred[(size_t)(y + 1) * W];
    float *mag_row    = &mag[(size_t)y * W];
    uint8_t *dir_row  = &dir[(size_t)y * W];

    #pragma omp simd
    for (int x = 1; x < W - 1; x++) {
        float gx = -prev[x - 1] + prev[x + 1]
                   -2.0f * curr[x - 1] + 2.0f * curr[x + 1]
                   -next[x - 1] + next[x + 1];

        float gy = -prev[x - 1] - 2.0f * prev[x] - prev[x + 1]
                   +next[x - 1] + 2.0f * next[x] + next[x + 1];

        mag_row[x] = sqrtf(gx * gx + gy * gy);

        float ax = fabsf(gx), ay = fabsf(gy);
        if (ay <= 0.41421356f * ax) dir_row[x] = 0;
        else if (ay > 2.41421356f * ax) dir_row[x] = 2;
        else if ((gx > 0 && gy > 0) || (gx < 0 && gy < 0)) dir_row[x] = 1;
        else dir_row[x] = 3;
    }
}

static inline void nms_threshold_row(const float * __restrict__ mag,
                                     const uint8_t * __restrict__ dir,
                                     uint8_t * __restrict__ edges,
                                     int W, int H, int y,
                                     float low_thresh, float high_thresh) {
    if (y == 0 || y == H - 1) {
        memset(&edges[(size_t)y * W], NO_EDGE, (size_t)W);
        return;
    }
    edges[(size_t)y * W] = NO_EDGE;
    edges[(size_t)y * W + (W - 1)] = NO_EDGE;

    for (int x = 1; x < W - 1; x++) {
        size_t idx = (size_t)y * W + x;
        float m = mag[idx], m1 = 0.0f, m2 = 0.0f;

        switch (dir[idx]) {
            case 0: m1 = mag[idx - 1];     m2 = mag[idx + 1];     break;
            case 1: m1 = mag[idx - W - 1]; m2 = mag[idx + W + 1]; break;
            case 2: m1 = mag[idx - W];     m2 = mag[idx + W];     break;
            case 3: m1 = mag[idx - W + 1]; m2 = mag[idx + W - 1]; break;
        }

        float nms_val = (m >= m1 && m >= m2) ? m : 0.0f;
        if (nms_val >= high_thresh) edges[idx] = STRONG_EDGE;
        else if (nms_val >= low_thresh) edges[idx] = WEAK_EDGE;
        else edges[idx] = NO_EDGE;
    }
}

static inline void dfs_propagate_band(uint8_t * __restrict__ edges,
                                      size_t * __restrict__ local_stack,
                                      size_t local_top,
                                      int W, int y_start, int y_end) {
    while (local_top > 0) {
        size_t curr = local_stack[--local_top];
        int cy = (int)(curr / (size_t)W);
        int cx = (int)(curr % (size_t)W);
        for (int dy = -1; dy <= 1; dy++) {
            int ny = cy + dy;
            if (ny < y_start || ny >= y_end) continue;
            for (int dx = -1; dx <= 1; dx++) {
                if (dy == 0 && dx == 0) continue;
                int nx = cx + dx;
                if (nx <= 0 || nx >= W - 1) continue;
                size_t nidx = (size_t)ny * W + nx;
                if (edges[nidx] == WEAK_EDGE) {
                    edges[nidx] = STRONG_EDGE;
                    local_stack[local_top++] = nidx;
                }
            }
        }
    }
}

/* Thu thap cac diem bien yeu tren hang bien y tiep xuc voi STRONG_EDGE o hang nbr_y (chi doc) */
static inline size_t collect_seam_seeds_pair(const uint8_t * __restrict__ edges,
                                             size_t * __restrict__ local_stack,
                                             size_t local_top,
                                             int W, int y, int nbr_y) {
    const uint8_t *cur_row = &edges[(size_t)y * W];
    const uint8_t *nbr_row = &edges[(size_t)nbr_y * W];
    for (int x = 1; x < W - 1; x++) {
        if (cur_row[x] == WEAK_EDGE) {
            if (nbr_row[x - 1] == STRONG_EDGE ||
                nbr_row[x]     == STRONG_EDGE ||
                nbr_row[x + 1] == STRONG_EDGE) {
                local_stack[local_top++] = (size_t)y * W + x;
            }
        }
    }
    return local_top;
}

/* ============================================================================
 * PHIEN BAN GOC TOI UU TUAN TU (BEST SEQUENTIAL BASELINE) - Lam moc chuan T1
 * Ap dung cung Loop Fusion (bo mang nms[]) & toi uu con tro hang de do Speedup cong bang
 * ============================================================================ */
double canny_sequential(const uint8_t * __restrict__ img,
                        uint8_t * __restrict__ edges,
                        int W, int H, float low_thresh, float high_thresh) {
    if (W <= 0 || H <= 0) return 0.0;
    size_t total_pixels = (size_t)W * H;
    if (W < 5 || H < 5) {
        memset(edges, NO_EDGE, total_pixels);
        return 0.0;
    }

    float *blurred = (float *)calloc(total_pixels, sizeof(float));
    float *mag     = (float *)calloc(total_pixels, sizeof(float));
    uint8_t *dir   = (uint8_t *)calloc(total_pixels, sizeof(uint8_t));
    size_t *stack  = (size_t *)malloc(total_pixels * sizeof(size_t));
    if (!blurred || !mag || !dir || !stack) {
        free(blurred); free(mag); free(dir); free(stack);
        return -1.0;
    }

    double t_start = omp_get_wtime();

    /* 1. Lam mo Gaussian 5x5 */
    for (int y = 2; y < H - 2; y++) {
        gaussian_blur_row(img, blurred, W, y);
    }

    /* 2. Tinh Gradient Sobel */
    for (int y = 1; y < H - 1; y++) {
        sobel_gradient_row(blurred, mag, dir, W, y);
    }

    /* 3 + 4a (Loop Fusion): Gop NMS + Phan nguong kep, loai bo mang nms[] */
    for (int y = 0; y < H; y++) {
        nms_threshold_row(mag, dir, edges, W, H, y, low_thresh, high_thresh);
    }

    /* 4b. Noi bien tre (DFS stack toan anh) */
    size_t top = 0;
    for (int y = 1; y < H - 1; y++) {
        const uint8_t *row = &edges[(size_t)y * W];
        for (int x = 1; x < W - 1; x++) {
            if (row[x] == STRONG_EDGE) stack[top++] = (size_t)y * W + x;
        }
    }
    dfs_propagate_band(edges, stack, top, W, 1, H - 1);

    for (int y = 1; y < H - 1; y++) {
        uint8_t *row = &edges[(size_t)y * W];
        #pragma omp simd
        for (int x = 1; x < W - 1; x++) {
            if (row[x] != STRONG_EDGE) row[x] = NO_EDGE;
        }
    }

    double t_end = omp_get_wtime();
    free(blurred); free(mag); free(dir); free(stack);
    return t_end - t_start;
}

/* ============================================================================
 * PHIEN BAN SONG SONG TOI UU (FULL-PIPELINE OPENMP + PARALLEL SEAM STITCHING)
 * ============================================================================ */
double canny_parallel_best(const uint8_t * __restrict__ img,
                           uint8_t * __restrict__ edges,
                           int W, int H, float low_thresh, float high_thresh, int num_threads) {
    if (W <= 0 || H <= 0) return 0.0;
    size_t total_pixels = (size_t)W * H;
    if (W < 5 || H < 5) {
        memset(edges, NO_EDGE, total_pixels);
        return 0.0;
    }

    float *blurred = (float *)calloc(total_pixels, sizeof(float));
    float *mag     = (float *)calloc(total_pixels, sizeof(float));
    uint8_t *dir   = (uint8_t *)calloc(total_pixels, sizeof(uint8_t));
    size_t *stack  = (size_t *)malloc(total_pixels * sizeof(size_t));
    if (!blurred || !mag || !dir || !stack) {
        free(blurred); free(mag); free(dir); free(stack);
        return -1.0;
    }

    int seam_active[2] = {0, 0};
    omp_set_num_threads(num_threads);
    double t_start = omp_get_wtime();

    /* Chi Fork 1 lan duy nhat; chi song song khi anh du lon (menh de if) */
    #pragma omp parallel if(total_pixels > PARALLEL_PIXEL_THRESHOLD)
    {
        /* --------------------------------------------------------------------
         * GIAI DOAN 1: Lam mo Gaussian 5x5 (Domain Decomposition + Locality)
         * -------------------------------------------------------------------- */
        #pragma omp for schedule(static)
        for (int y = 2; y < H - 2; y++) {
            gaussian_blur_row(img, blurred, W, y);
        }

        /* --------------------------------------------------------------------
         * GIAI DOAN 2: Tinh Gradient Sobel (Do lon & Huong)
         * -------------------------------------------------------------------- */
        #pragma omp for schedule(static)
        for (int y = 1; y < H - 1; y++) {
            sobel_gradient_row(blurred, mag, dir, W, y);
        }

        /* --------------------------------------------------------------------
         * GIAI DOAN 3 + 4a (LOOP FUSION): Gop NMS + Phan nguong kep
         * -------------------------------------------------------------------- */
        #pragma omp for schedule(static)
        for (int y = 0; y < H; y++) {
            nms_threshold_row(mag, dir, edges, W, H, y, low_thresh, high_thresh);
        }

        /* --------------------------------------------------------------------
         * GIAI DOAN 4b: Noi bien tre song song (Local DFS + Parallel Seam Stitching)
         * Chia can bang theo schedule(static); moi luong giu my_stack rieng -> 0 lock
         * -------------------------------------------------------------------- */
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        int interior_h = H - 2;
        int base = interior_h / nthreads;
        int rem  = interior_h % nthreads;
        int y_start = 1 + tid * base + (tid < rem ? tid : rem);
        int y_end   = y_start + base + (tid < rem ? 1 : 0);

        size_t *my_stack = (y_start < y_end) ? (stack + (size_t)(y_start - 1) * W) : NULL;

        if (y_start < y_end) {
            size_t local_top = 0;
            for (int y = y_start; y < y_end; y++) {
                const uint8_t *row = &edges[(size_t)y * W];
                for (int x = 1; x < W - 1; x++) {
                    if (row[x] == STRONG_EDGE) {
                        my_stack[local_top++] = (size_t)y * W + x;
                    }
                }
            }
            dfs_propagate_band(edges, my_stack, local_top, W, y_start, y_end);
        }

        #pragma omp barrier

        /* Khau noi cac duong bien cat ngang ranh gioi giua cac dai luong (Song song theo vong) */
        if (nthreads > 1) {
            int round = 0;
            while (1) {
                int r = round & 1;
                size_t local_top = 0;

                if (y_start < y_end) {
                    int has_top_nbr = (y_start > 1);
                    int has_bot_nbr = (y_end < H - 1);

                    /* Pha A (chi doc): thu thap seed tren ranh gioi dai cua chinh minh */
                    if (y_end - y_start == 1) {
                        int y = y_start;
                        const uint8_t *cur = &edges[(size_t)y * W];
                        const uint8_t *up  = has_top_nbr ? &edges[(size_t)(y - 1) * W] : NULL;
                        const uint8_t *dn  = has_bot_nbr ? &edges[(size_t)(y + 1) * W] : NULL;
                        for (int x = 1; x < W - 1; x++) {
                            if (cur[x] != WEAK_EDGE) continue;
                            int touch = 0;
                            if (up && (up[x - 1] == STRONG_EDGE || up[x] == STRONG_EDGE || up[x + 1] == STRONG_EDGE)) {
                                touch = 1;
                            }
                            if (!touch && dn && (dn[x - 1] == STRONG_EDGE || dn[x] == STRONG_EDGE || dn[x + 1] == STRONG_EDGE)) {
                                touch = 1;
                            }
                            if (touch) my_stack[local_top++] = (size_t)y * W + x;
                        }
                    } else {
                        if (has_top_nbr) {
                            local_top = collect_seam_seeds_pair(edges, my_stack, local_top, W, y_start, y_start - 1);
                        }
                        if (has_bot_nbr) {
                            local_top = collect_seam_seeds_pair(edges, my_stack, local_top, W, y_end - 1, y_end);
                        }
                    }

                    if (local_top > 0) {
                        #pragma omp atomic
                        seam_active[r]++;
                    }
                }

                #pragma omp barrier
                if (seam_active[r] == 0) break;

                if (tid == 0) seam_active[(round + 1) & 1] = 0;

                /* Pha B (chi ghi trong dai [y_start, y_end)): lan truyen DFS song song */
                if (local_top > 0) {
                    for (size_t i = 0; i < local_top; i++) {
                        edges[my_stack[i]] = STRONG_EDGE;
                    }
                    dfs_propagate_band(edges, my_stack, local_top, W, y_start, y_end);
                }

                #pragma omp barrier
                round++;
            }
        }

        /* Don dep cac diem bien yeu con sot lai song song; nowait bo 1 barrier thua */
        #pragma omp for schedule(static) nowait
        for (int y = 1; y < H - 1; y++) {
            uint8_t *row = &edges[(size_t)y * W];
            #pragma omp simd
            for (int x = 1; x < W - 1; x++) {
                if (row[x] != STRONG_EDGE) row[x] = NO_EDGE;
            }
        }
    }

    double t_end = omp_get_wtime();
    free(blurred); free(mag); free(dir); free(stack);
    return t_end - t_start;
}

/* ============================================================================
 * KIEM TRA CHINH XAC & XUAT BANG SO LIEU BAO CAO
 * ============================================================================ */
int verify_edges(const uint8_t *ref, const uint8_t *cur, size_t total_pixels) {
    for (size_t i = 0; i < total_pixels; i++) {
        if (ref[i] != cur[i]) return 0;
    }
    return 1;
}

int main(int argc, char *argv[]) {
    int W = (argc > 1) ? atoi(argv[1]) : 4096;
    int H = (argc > 2) ? atoi(argv[2]) : 4096;
    if (W <= 0 || H <= 0) {
        fprintf(stderr, "Kich thuoc anh khong hop le: %d x %d\n", W, H);
        return 1;
    }

    float low_thresh  = 30.0f;
    float high_thresh = 80.0f;

    size_t total_pixels = (size_t)W * H;
    int max_procs = omp_get_num_procs();

    printf("==================================================================================\n");
    printf("SO SANH HIEU NANG CANNY EDGE DETECTION: TUAN TU VS SONG SONG TOI UU (OPENMP)\n");
    printf("He thong      : %d logical processors\n", max_procs);
    printf("Kich thuoc anh: %d x %d pixels (%.2f Megapixels)\n", W, H, total_pixels / 1e6);
    printf("==================================================================================\n\n");

    uint8_t *img       = (uint8_t *)malloc(total_pixels);
    uint8_t *edges_seq = (uint8_t *)malloc(total_pixels);
    uint8_t *edges_par = (uint8_t *)malloc(total_pixels);
    if (!img || !edges_seq || !edges_par) {
        fprintf(stderr, "Loi cap phat bo nho!\n");
        free(img); free(edges_seq); free(edges_par);
        return 1;
    }

    /* Pre-fault cac buffer dau ra truoc khi bam gio de cong bang giua cac moc thread */
    memset(edges_seq, 0, total_pixels);
    memset(edges_par, 0, total_pixels);

    generate_test_image(img, W, H);
    save_pgm("canny_input.pgm", img, W, H);

    /* Chay ban goc tuan tu (da toi uu tuong duong de so sanh cong bang) */
    double t_seq = canny_sequential(img, edges_seq, W, H, low_thresh, high_thresh);
    if (t_seq < 0.0) {
        fprintf(stderr, "Loi cap phat bo nho trong canny_sequential!\n");
        free(img); free(edges_seq); free(edges_par);
        return 1;
    }
    save_pgm("canny_output_seq.pgm", edges_seq, W, H);

    printf("[Ban chuan - Best Sequential] Thoi gian chay T1 = %.4f giay\n\n", t_seq);

    printf("+---------+---------------+-----------+------------+------------+--------+\n");
    printf("| Threads | Parallel (s)  | Speedup   | Efficiency | Karp-Flatt | Status |\n");
    printf("+---------+---------------+-----------+------------+------------+--------+\n");

    int thread_configs[6];
    int num_configs = 0;
    int candidates[] = {1, 2, 4, 6, 8};
    for (int i = 0; i < 5; i++) {
        if (candidates[i] == 6 && max_procs < 6) continue;
        thread_configs[num_configs++] = candidates[i];
    }
    if (max_procs > 8) {
        thread_configs[num_configs++] = max_procs;
    }

    for (int c = 0; c < num_configs; c++) {
        int p = thread_configs[c];
        double t_par = canny_parallel_best(img, edges_par, W, H, low_thresh, high_thresh, p);
        if (t_par < 0.0) {
            fprintf(stderr, "Loi cap phat bo nho trong canny_parallel_best (p=%d)!\n", p);
            free(img); free(edges_seq); free(edges_par);
            return 1;
        }
        int ok = verify_edges(edges_seq, edges_par, total_pixels);

        double speedup = t_seq / t_par;
        double efficiency = (speedup / p) * 100.0;

        if (p == 1) {
            printf("| %7d | %13.4f | %8.2fx | %9.2f%% |        N/A | %-6s |\n",
                   p, t_par, speedup, efficiency, ok ? "PASS" : "FAIL");
        } else {
            double karp_flatt = ((1.0 / speedup) - (1.0 / p)) / (1.0 - (1.0 / p));
            printf("| %7d | %13.4f | %8.2fx | %9.2f%% | %10.4f | %-6s |\n",
                   p, t_par, speedup, efficiency, karp_flatt, ok ? "PASS" : "FAIL");
        }
    }
    printf("+---------+---------------+-----------+------------+------------+--------+\n");

    save_pgm("canny_output_par.pgm", edges_par, W, H);
    printf("\nDa luu anh ket qua: canny_input.pgm, canny_output_seq.pgm, canny_output_par.pgm\n");

    free(img); free(edges_seq); free(edges_par);
    return 0;
}
