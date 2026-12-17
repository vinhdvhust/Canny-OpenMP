#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
extern void generate_test_image(uint8_t *img, int W, int H);
extern double canny_sequential(const uint8_t *img, uint8_t *edges, int W, int H, float l, float h);
extern double canny_parallel_best(const uint8_t *img, uint8_t *edges, int W, int H, float l, float h, int p);
int main(int argc, char **argv) {
    int S = atoi(argv[1]), p = atoi(argv[2]), force_no_if = atoi(argv[3]);
    size_t N = (size_t)S * S;
    uint8_t *img = malloc(N), *e = calloc(N, 1);
    generate_test_image(img, S, S);
    if (force_no_if) {
        omp_set_num_threads(p);
        double t0 = omp_get_wtime();
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int y = 0; y < S; y++) e[(size_t)y * S] = img[(size_t)y * S];
        }
        double t1 = omp_get_wtime();
        printf("COLD_FORK_OVERHEAD size=%d p=%d time_ms=%.3f\n", S, p, (t1 - t0) * 1e3);
    } else {
        double ts = canny_sequential(img, e, S, S, 30.f, 80.f);
        double tp = canny_parallel_best(img, e, S, S, 30.f, 80.f, p);
        printf("COLD_WITH_IF size=%d p=%d seq_ms=%.3f par_ms=%.3f\n", S, p, ts * 1e3, tp * 1e3);
    }
    free(img); free(e);
    return 0;
}
