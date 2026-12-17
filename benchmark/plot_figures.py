#!/usr/bin/env python3
"""
Sinh toàn bộ 6 hình ảnh dùng trong báo cáo và slide (300 DPI):
  1. canny_visual.png         (từ canny_input.pgm và canny_output_par.pgm)
  2. fig_speedup_amdahl.png   (Strong Scaling 4096x4096 vs Amdahl & Karp-Flatt)
  3. fig_efficiency_kf.png    (Hiệu suất E(p) và chỉ số Karp-Flatt e)
  4. fig_amdahl_effect.png    (Hiệu ứng Amdahl trên đa kích thước ảnh)
  5. fig_stage_breakdown.png  (Phân bổ thời gian 6 công đoạn)
  6. fig_sched_seam.png       (So sánh lập lịch schedule & stress-test Seam Stitching)

Cách chạy từ thư mục gốc repository:
  python3 benchmark/plot_figures.py
  python3 benchmark/plot_figures.py --pgm-dir . --out-dir benchmark/figures
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def read_pgm_p5(path: Path) -> np.ndarray:
    """Đọc ảnh mức xám nhị phân PGM (P5)."""
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P5":
            raise ValueError(f"Unsupported PGM magic {magic!r} in {path}")
        tokens = []
        while len(tokens) < 3:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF in PGM header: {path}")
            line = line.split(b"#", 1)[0].strip()
            if line:
                tokens.extend(line.split())
        w, h, _maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
        raw = np.frombuffer(f.read(w * h), dtype=np.uint8)
        return raw.reshape((h, w))


def plot_canny_visual(pgm_dir: Path, out_dir: Path) -> bool:
    inp_path = pgm_dir / "canny_input.pgm"
    par_path = pgm_dir / "canny_output_par.pgm"
    if not (inp_path.exists() and par_path.exists()):
        print(
            f"[SKIP] Không tìm thấy {inp_path.name} / {par_path.name} tại {pgm_dir}. "
            "Chạy ./canny_omp trước để sinh ảnh PGM rồi chạy lại script nếu muốn vẽ lại canny_visual.png."
        )
        return False

    img = read_pgm_p5(inp_path)
    edges = read_pgm_p5(par_path)
    h, w = img.shape

    # Vùng phóng to 600x600 quanh điểm tiếp xúc đỉnh hình tròn ngoài và cạnh trên hình chữ nhật
    crop_size = min(600, h // 2, w // 2)
    y_contact = h // 6
    x_center = w // 2
    y0 = max(0, y_contact - crop_size // 4)
    x0 = max(0, x_center - crop_size // 2)
    zoom = edges[y0 : y0 + crop_size, x0 : x0 + crop_size]

    # Hạ mẫu bằng max-pooling cho ảnh tổng quan (b) để đường biên mảnh 1px hiển thị rõ nét
    stride = max(1, min(h, w) // 512)
    edges_disp = edges[: (h // stride) * stride, : (w // stride) * stride].reshape(
        h // stride, stride, w // stride, stride
    ).max(axis=(1, 3))

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"(a) Ảnh đầu vào ({w} × {h})")
    axes[0].axis("off")

    axes[1].imshow(edges_disp, cmap="gray", vmin=0, vmax=255, extent=[0, w, h, 0])
    axes[1].set_title("(b) Bản đồ biên Canny (OpenMP)")
    rect = patches.Rectangle(
        (x0, y0), crop_size, crop_size, linewidth=2.0, edgecolor="#e63946", facecolor="none"
    )
    axes[1].add_patch(rect)
    axes[1].axis("off")

    axes[2].imshow(zoom, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"(c) Phóng to vùng biên ({crop_size} × {crop_size})")
    axes[2].axis("off")

    plt.tight_layout(w_pad=1.2)
    out_path = out_dir / "canny_visual.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã lưu {out_path}")
    return True


def plot_performance_figures(out_dir: Path) -> None:
    p_vals = np.array([1, 2, 4, 6, 8, 12], dtype=float)
    p_dense = np.linspace(1, 12, 200)

    # -------------------------------------------------------------------------
    # 1. Strong Scaling: Speedup vs Ideal, Amdahl, and Karp-Flatt (bench_all_idle.txt)
    # -------------------------------------------------------------------------
    t_seq = 0.519805
    t_par = np.array([0.525803, 0.260322, 0.132527, 0.092032, 0.091306, 0.079476])
    sp = t_seq / t_par
    eff = (sp / p_vals) * 100.0
    kf_p = p_vals[1:]
    kf_sp = sp[1:]
    kf_e = ((1.0 / kf_sp) - (1.0 / kf_p)) / (1.0 - (1.0 / kf_p))

    f_est = kf_e[0]  # 0.0016 từ p = 2
    sp_amdahl = 1.0 / (f_est + (1.0 - f_est) / p_dense)
    slope_e = (kf_e[1] - kf_e[0]) / (4.0 - 2.0)
    e_extrap = np.maximum(0.0, kf_e[0] + slope_e * (p_dense - 2.0))
    sp_kf_pred = p_dense / (e_extrap * (p_dense - 1.0) + 1.0)

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot(p_dense, p_dense, "--", color="#6c757d", lw=1.4, label="Tăng tốc lý tưởng ($\\psi = p$)")
    ax.plot(p_dense, sp_amdahl, "-.", color="#2a9d8f", lw=1.7, label=f"Cận trên Amdahl ($f = {f_est:.4f}$)")
    ax.plot(p_dense, sp_kf_pred, ":", color="#e76f51", lw=2.1, label="Dự đoán Karp–Flatt (ngoại suy từ $p=2,4$)")
    ax.plot(p_vals, sp, "o-", color="#1d3557", lw=2.3, ms=7, label="Thực nghiệm OpenMP (4096 × 4096)")
    ax.axvline(6, color="#d62828", linestyle="--", lw=1.2, alpha=0.75)
    ax.text(6.18, 1.1, "6 nhân vật lý\n(ngưỡng SMT)", color="#d62828", fontsize=8.8)

    offsets_sp = {1: (4, -17), 2: (14, -15), 4: (16, -15), 6: (-12, -21), 8: (0, -18), 12: (-4, -18)}
    for x, y in zip(p_vals, sp):
        ox, oy = offsets_sp[int(x)]
        ax.annotate(
            f"{y:.2f}x", (x, y), xytext=(ox, oy),
            textcoords="offset points", ha="center", fontsize=9, fontweight="bold", color="#1d3557",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
        )

    ax.set_xlabel("Số luồng thực thi ($p$)")
    ax.set_ylabel("Độ tăng tốc Speedup ($\\psi = T_1 / T_p$)")
    ax.set_title("Độ tăng tốc thực nghiệm so với mô hình Amdahl và Karp–Flatt (4096 × 4096)")
    ax.set_xticks([1, 2, 4, 6, 8, 12])
    ax.set_ylim(0, 12.6)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_speedup_amdahl.png", bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------------------
    # 2. Efficiency & Karp-Flatt Metric dual panel
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    ax1.plot(p_vals, eff, "s-", color="#1d3557", lw=2.2, ms=6.5, label="Hiệu suất thực nghiệm")
    ax1.axhline(100.0, color="#6c757d", ls="--", lw=1.2, label="Lý tưởng (100%)")
    ax1.axvline(6, color="#d62828", ls="--", lw=1.1, alpha=0.7)
    eff_off = {1: (4, -16), 2: (10, 9), 4: (0, 9), 6: (-8, -16), 8: (14, 8), 12: (-4, 9)}
    for x, y in zip(p_vals, eff):
        ox, oy = eff_off[int(x)]
        ax1.annotate(
            f"{y:.1f}%", (x, y), xytext=(ox, oy), textcoords="offset points", ha="center",
            fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
    ax1.set_title("(a) Hiệu suất song song $E(p) = \\psi / p$")
    ax1.set_xlabel("Số luồng ($p$)")
    ax1.set_ylabel("Hiệu suất (%)")
    ax1.set_xticks([1, 2, 4, 6, 8, 12])
    ax1.set_ylim(40, 114)
    ax1.legend(loc="lower left")

    ax2.plot(kf_p, kf_e, "D-", color="#e76f51", lw=2.2, ms=6.5, label="Chỉ số Karp–Flatt ($e$)")
    ax2.axvline(6, color="#d62828", ls="--", lw=1.1, alpha=0.7)
    ax2.axvspan(6, 12.4, color="#d62828", alpha=0.07, label="Vùng SMT (vượt 6 nhân vật lý)")
    kf_off = {2: (8, 9), 4: (0, 9), 6: (-12, 9), 8: (-10, 9), 12: (-14, 9)}
    for x, y in zip(kf_p, kf_e):
        ox, oy = kf_off[int(x)]
        ax2.annotate(
            f"{y:.4f}", (x, y), xytext=(ox, oy), textcoords="offset points", ha="center",
            fontsize=8.5, fontweight="bold", color="#b53d1e",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
    ax2.set_title("(b) Chỉ số Karp–Flatt $e$ theo số luồng ($p > 1$)")
    ax2.set_xlabel("Số luồng ($p$)")
    ax2.set_ylabel("Phân số tuần tự thực nghiệm ($e$)")
    ax2.set_xticks([2, 4, 6, 8, 12])
    ax2.set_xlim(1.3, 12.8)
    ax2.set_ylim(-0.004, 0.095)
    ax2.legend(loc="upper left")

    plt.tight_layout(w_pad=2.0)
    plt.savefig(out_dir / "fig_efficiency_kf.png", bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------------------
    # 3. Amdahl Effect across image sizes (bench_clean_idle.txt)
    # -------------------------------------------------------------------------
    amdahl_data = {
        "100×100 (tắt song song bởi if)": (0.000274, [0.000284, 0.000281, 0.000255, 0.000254, 0.000237, 0.000233]),
        "256×256 (0.07 MP, vừa L2/L3)":   (0.001738, [0.001754, 0.000887, 0.000463, 0.000302, 0.000315, 0.000212]),
        "512×512 (0.26 MP, vừa L3)":      (0.006995, [0.007083, 0.003729, 0.001834, 0.001271, 0.001256, 0.000941]),
        "1024×1024 (1.05 MP)":            (0.028227, [0.028488, 0.014415, 0.007498, 0.005172, 0.005092, 0.004979]),
        "2048×2048 (4.19 MP)":            (0.127872, [0.128904, 0.064774, 0.033978, 0.029805, 0.023368, 0.022852]),
        "4096×4096 (16.78 MP)":           (0.510738, [0.516762, 0.262504, 0.132026, 0.097853, 0.100748, 0.087671]),
    }
    colors = ["#6c757d", "#2a9d8f", "#264653", "#e9c46a", "#f4a261", "#1d3557"]
    markers = ["x", "^", "v", "s", "D", "o"]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(p_dense, p_dense, "--", color="#adb5bd", lw=1.2, label="Tuyến tính lý tưởng ($\\psi = p$)")
    for (label, (tseq, tpars)), col, mk in zip(amdahl_data.items(), colors, markers):
        sp_sz = tseq / np.array(tpars)
        lw = 2.4 if "4096" in label or "100×100" in label else 1.7
        ax.plot(p_vals, sp_sz, marker=mk, color=col, lw=lw, ms=6, label=label)

    ax.axvline(6, color="#d62828", ls="--", lw=1.1, alpha=0.65)
    ax.text(6.15, 0.45, "6 nhân vật lý", color="#d62828", fontsize=8.5)
    ax.set_xlabel("Số luồng ($p$)")
    ax.set_ylabel("Độ tăng tốc Speedup ($\\psi$)")
    ax.set_title("Hiệu ứng Amdahl và ảnh hưởng của dung lượng Cache theo kích thước ảnh")
    ax.set_xticks([1, 2, 4, 6, 8, 12])
    ax.set_ylim(0, 9.6)
    ax.legend(loc="upper left", fontsize=8.4, frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_amdahl_effect.png", bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------------------
    # 4. Stage Breakdown Stacked Bar Chart (bench_all_idle.txt)
    # -------------------------------------------------------------------------
    stages = {
        "Gaussian 5×5":      np.array([0.099030, 0.052583, 0.025647, 0.019263, 0.019782, 0.017481]) * 1e3,
        "Sobel 3×3":         np.array([0.232861, 0.118579, 0.061249, 0.044329, 0.039465, 0.030800]) * 1e3,
        "NMS + Threshold":   np.array([0.158016, 0.080414, 0.041168, 0.028764, 0.027119, 0.020518]) * 1e3,
        "Local DFS + Seam":  (np.array([0.015249, 0.007740, 0.004139, 0.003025, 0.003659, 0.002693]) +
                              np.array([0.000000, 0.000003, 0.000006, 0.000005, 0.000007, 0.000008])) * 1e3,
        "Dọn dẹp (Cleanup)": np.array([0.006657, 0.003755, 0.001927, 0.001680, 0.002043, 0.001216]) * 1e3,
    }
    scols = ["#457b9d", "#1d3557", "#2a9d8f", "#f4a261", "#e76f51"]
    x_idx = np.arange(len(p_vals))

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    bottom = np.zeros(len(p_vals))
    for (name, vals), col in zip(stages.items(), scols):
        ax.bar(x_idx, vals, bottom=bottom, width=0.56, label=name, color=col, edgecolor="white", lw=0.6)
        bottom += vals

    for i, tot in enumerate(bottom):
        ax.text(i, tot + 10, f"{tot:.1f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"p = {int(p)}" for p in p_vals])
    ax.set_ylabel("Thời gian thực thi (ms)")
    ax.set_title("Phân bổ thời gian từng giai đoạn Canny theo số luồng (4096 × 4096)")
    ax.set_ylim(0, 580)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_stage_breakdown.png", bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------------------
    # 5. Dual-panel: Loop Scheduling + Seam Stitching Stress Test
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    ps_s = np.array([2, 4, 6, 8, 12])
    sched_static  = np.array([0.240169, 0.123384, 0.087961, 0.083664, 0.075030]) * 1e3
    sched_static1 = np.array([0.243846, 0.133762, 0.088897, 0.086974, 0.077905]) * 1e3
    sched_dyn16   = np.array([0.251982, 0.128107, 0.094482, 0.079148, 0.067281]) * 1e3
    sched_guided  = np.array([0.254483, 0.127505, 0.090366, 0.086796, 0.062580]) * 1e3

    ax1.plot(ps_s, sched_static,  "o-",  color="#1d3557", lw=2.1, ms=6, label="static (mặc định)")
    ax1.plot(ps_s, sched_static1, "s--", color="#6c757d", lw=1.7, ms=5.5, label="static, 1 (xen kẽ)")
    ax1.plot(ps_s, sched_dyn16,   "D-",  color="#2a9d8f", lw=2.1, ms=6, label="dynamic, 16")
    ax1.plot(ps_s, sched_guided,  "^-.", color="#e76f51", lw=1.8, ms=6, label="guided")
    ax1.set_title("(a) So sánh chế độ lập lịch vòng lặp (4096 × 4096)")
    ax1.set_xlabel("Số luồng ($p$)")
    ax1.set_ylabel("Thời gian Giai đoạn 1–3+4a (ms)")
    ax1.set_xticks([2, 4, 6, 8, 12])
    ax1.legend(loc="upper right", fontsize=8.5)

    seam_seq    = 0.34235 * 1e3
    seam_single = np.array([0.25338, 0.33624, 0.36969, 0.40323, 0.40564]) * 1e3
    seam_par    = np.array([0.18156, 0.11381, 0.10815, 0.12687, 0.14042]) * 1e3

    w = 0.35
    xi = np.arange(len(ps_s))
    ax2.bar(xi - w / 2, seam_single, width=w, color="#e76f51", label="Nối biên tuần tự (#pragma omp single)")
    ax2.bar(xi + w / 2, seam_par,    width=w, color="#2a9d8f", label="Nối biên song song lặp (Parallel Iterative)")
    ax2.axhline(seam_seq, color="#1d3557", ls="--", lw=1.5, label=f"DFS tuần tự gốc ({seam_seq + 1e-6:.1f} ms)")
    for i in range(len(ps_s)):
        y_lbl = seam_single[i] - 24 if i == 1 else seam_single[i] + 8
        col_lbl = "white" if i == 1 else "#b53d1e"
        ax2.text(
            xi[i] - w / 2, y_lbl, f"{seam_single[i]:.0f}", ha="center",
            fontsize=8, fontweight="bold" if i == 1 else "normal", color=col_lbl,
        )
        ax2.text(
            xi[i] + w / 2, seam_par[i] + 8, f"{seam_par[i]:.0f}", ha="center",
            fontsize=8, fontweight="bold", color="#1b6b61",
        )

    ax2.set_title("(b) Stress-test nối biên đa ranh giới (4096 × 4096)")
    ax2.set_xlabel("Số luồng ($p$)")
    ax2.set_ylabel("Thời gian pha Hysteresis (ms)")
    ax2.set_xticks(xi)
    ax2.set_xticklabels([f"p = {p}" for p in ps_s])
    ax2.set_ylim(0, 500)
    ax2.legend(loc="upper left", fontsize=8.0)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(out_dir / "fig_sched_seam.png", bbox_inches="tight")
    plt.close()

    print(f"[OK] Đã lưu 5 biểu đồ hiệu năng vào {out_dir}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Sinh 6 hình ảnh cho báo cáo và slide Canny OpenMP.")
    parser.add_argument("--pgm-dir", type=Path, default=repo_root, help="Thư mục chứa canny_input.pgm & canny_output_par.pgm")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "benchmark" / "figures", help="Thư mục xuất hình PNG")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })

    plot_canny_visual(args.pgm_dir, args.out_dir)
    plot_performance_figures(args.out_dir)


if __name__ == "__main__":
    main()
