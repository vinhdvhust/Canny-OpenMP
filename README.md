# Canny Edge Detection (OpenMP)

## Cấu trúc

- `script/canny_omp.c`: Mã nguồn C/OpenMP chính (tuần tự + song song).
- `benchmark/`: Mã đo hiệu năng (`bench_all.c`, `bench_clean.c`, `cold_if_test.c`), script vẽ hình (`plot_figures.py`), kết quả đo (`results/`) và hình ảnh (`figures/`).

## Yêu cầu

- `gcc` (hỗ trợ OpenMP)
- Python 3 với `numpy`, `matplotlib` (chỉ cần nếu muốn vẽ lại biểu đồ)

## 1. Biên dịch và chạy chương trình chính

```bash
gcc -O3 -fopenmp script/canny_omp.c -o canny_omp -lm

./canny_omp              # Mặc định 4096 x 4096
./canny_omp 1024 1024    # Kích thước tùy chọn W x H
./canny_omp 100 100      # Ảnh nhỏ (<= 16384 px, kiểm thử mệnh đề if)
```

Chương trình in bảng `Speedup / Efficiency / Karp-Flatt / PASS` và lưu 3 tệp `canny_input.pgm`, `canny_output_seq.pgm`, `canny_output_par.pgm` tại thư mục hiện hành.

## 2. Chạy bộ đo hiệu năng mở rộng

```bash
gcc -O3 -fopenmp -Dmain=canny_cli_main -c script/canny_omp.c -o canny_omp.o

gcc -O3 -fopenmp benchmark/bench_all.c    canny_omp.o -o bench_all    -lm
gcc -O3 -fopenmp benchmark/bench_clean.c  canny_omp.o -o bench_clean  -lm
gcc -O3 -fopenmp benchmark/cold_if_test.c canny_omp.o -o cold_if_test -lm

./bench_all
./bench_clean
./cold_if_test 64 8 1
```

## 3. Vẽ lại hình ảnh và biểu đồ

```bash
python3 benchmark/plot_figures.py --pgm-dir . --out-dir benchmark/figures
```
