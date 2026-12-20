"""1v1 一般和雷达主从博弈（Stackelberg Game）实验结果绘图脚本。

默认从 ``local_runs/formal/stackelberg_game/`` 读取 ``radar_leader`` 与（可选的）
``jammer_leader`` 两组实验结果，生成 3 张高清对比图至 ``local_runs/figures/``：
1. ``stackelberg_bimatrix_and_commitment.png``：双支付矩阵热力图与 Leader 最优承诺分布；
2. ``stackelberg_vs_simultaneous.png``：同矩阵 5 求解器横向对比与双边先手承诺红利；
3. ``stackelberg_psro_and_audit.png``：Stackelberg PSRO 演化轨迹与 1000 回合承诺稳健性审计。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.common.reporting import write_json


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _plot_bimatrix_and_commitment(
    primary_dir: Path, out_path: Path, *, dpi: int
) -> Path:
    manifest = _load_json(primary_dir / "manifest.json")
    rows = _load_csv_rows(primary_dir / "bimatrix_crossplay.csv")
    leader = str(manifest["leader"])
    j_ids: list[str] = list(manifest["final_population"]["jammer"])
    r_ids: list[str] = list(manifest["final_population"]["radar"])

    m_j = np.zeros((len(j_ids), len(r_ids)), dtype=np.float64)
    m_r = np.zeros((len(j_ids), len(r_ids)), dtype=np.float64)
    j_idx = {k: i for i, k in enumerate(j_ids)}
    r_idx = {k: j for j, k in enumerate(r_ids)}
    for row in rows:
        i = j_idx[row["jammer_id"]]
        j = r_idx[row["radar_id"]]
        m_j[i, j] = float(row["jammer_mean_return"])
        m_r[i, j] = float(row["radar_mean_return"])

    sse = manifest["final_sse"]
    leader_weights = sse["leader_weights"]
    induced_f = str(sse["induced_follower_id"])

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), constrained_layout=True)

    for ax, mat, title in (
        (axes[0], m_j, "蓝方（干扰机）收益矩阵 $M_J$"),
        (axes[1], m_r, "红方（雷达）收益矩阵 $M_R$"),
    ):
        im = ax.imshow(mat, cmap="RdBu_r", aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(r_ids)))
        ax.set_xticklabels(r_ids, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(j_ids)))
        ax.set_yticklabels(j_ids, fontsize=8)
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        mid = 0.5 * (vmin + vmax)
        span = max(vmax - vmin, 1e-6)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if abs(val - mid) > 0.35 * span else "black"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 右图：Leader 承诺策略分布 + 标注被诱导出的 Follower 纯响应
    l_ids = r_ids if leader == "radar" else j_ids
    probs = [float(leader_weights.get(pid, 0.0)) for pid in l_ids]
    color = "#d62728" if leader == "radar" else "#1f77b4"
    leader_cn = "红方雷达 (Leader)" if leader == "radar" else "蓝方干扰机 (Leader)"
    axes[2].bar(range(len(l_ids)), probs, color=color, alpha=0.88)
    axes[2].set_xticks(range(len(l_ids)))
    axes[2].set_xticklabels(l_ids, rotation=45, ha="right", fontsize=8.5)
    axes[2].set_ylim(0.0, max(0.25, max(probs) * 1.25))
    axes[2].set_ylabel("承诺混合概率")
    axes[2].set_title(
        f"{leader_cn} SSE 承诺分布\n(诱导 Follower 选 {induced_f})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)
    for idx, p in enumerate(probs):
        if p > 0.01:
            axes[2].text(idx, p + 0.015, f"{p:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(
        f"主从博弈（Strong Stackelberg Equilibrium，{leader_cn}）双矩阵与最优先手承诺",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[STK_PLOTS] wrote {out_path}")
    return out_path


def _plot_vs_simultaneous(
    primary_dir: Path, out_path: Path, *, dpi: int
) -> Path:
    comp = _load_json(primary_dir / "solver_comparison.json")
    solvers = [
        ("alpha_rank", "α-Rank"),
        ("cce_lp", "CCE-LP"),
        ("cce_rm", "Regret\nMatching"),
        ("sse_jammer_leader", "SSE\n(蓝方先手)"),
        ("sse_radar_leader", "SSE\n(红方先手)"),
    ]
    labels = [s[1] for s in solvers]
    j_vals = [float(comp[k]["jammer_value"]) for k, _ in solvers]
    r_vals = [float(comp[k]["radar_value"]) for k, _ in solvers]
    w_vals = [float(comp[k]["social_welfare"]) for k, _ in solvers]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # 左图：5 求解器期望收益与社会福利对比
    x = np.arange(len(labels))
    width = 0.26
    axes[0].bar(x - width, j_vals, width, label="蓝方收益 J", color="#1f77b4")
    axes[0].bar(x, r_vals, width, label="红方收益 R", color="#d62728")
    axes[0].bar(x + width, w_vals, width, label="社会福利 W=J+R", color="#9467bd")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("期望回报")
    axes[0].set_title("同一双矩阵下：同时博弈 vs 主从博弈收益对比", fontsize=11, fontweight="bold")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    # 右图：双边先手承诺红利（First-Mover Advantage）
    gain_labels = [
        "蓝方先手\nvs CCE-LP",
        "蓝方先手\nvs α-Rank",
        "红方先手\nvs CCE-LP",
        "红方先手\nvs α-Rank",
    ]
    gains = [
        float(comp["sse_jammer_leader"]["first_mover_gain_vs_cce"]),
        float(comp["sse_jammer_leader"]["first_mover_gain_vs_alpha_rank"]),
        float(comp["sse_radar_leader"]["first_mover_gain_vs_cce"]),
        float(comp["sse_radar_leader"]["first_mover_gain_vs_alpha_rank"]),
    ]
    colors = ["#1f77b4", "#6baed6", "#d62728", "#fb6a4a"]
    xg = np.arange(len(gain_labels))
    axes[1].bar(xg, gains, width=0.52, color=colors)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(gain_labels, fontsize=9)
    axes[1].set_ylabel("Leader 额外收益增益")
    axes[1].set_title("一般和博弈先手承诺红利（First-Mover Advantage）", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    span = max(0.02, max(abs(g) for g in gains))
    axes[1].set_ylim(min(0.0, min(gains)) - 0.18 * span, max(0.0, max(gains)) + 0.25 * span)
    for idx, g in enumerate(gains):
        va = "bottom" if g >= 0 else "top"
        offset = 0.03 * span if g >= 0 else -0.03 * span
        axes[1].text(idx, g + offset, f"{g:+.4f}", ha="center", va=va, fontsize=8.5)

    fig.suptitle("主从均衡（SSE）与同时博弈元求解器（α-Rank / CCE）横向对比", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[STK_PLOTS] wrote {out_path}")
    return out_path


def _plot_psro_and_audit(
    radar_dir: Path | None,
    jammer_dir: Path | None,
    out_path: Path,
    *,
    dpi: int,
) -> Path:
    runs: list[tuple[str, Path]] = []
    if radar_dir and (radar_dir / "manifest.json").is_file():
        runs.append(("红方先手 (Radar Leader)", radar_dir))
    if jammer_dir and (jammer_dir / "manifest.json").is_file():
        runs.append(("蓝方先手 (Jammer Leader)", jammer_dir))
    if not runs:
        raise FileNotFoundError("No valid Stackelberg run directory found")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # 左图：Leader / Follower 期望收益演化
    for idx, (label, rdir) in enumerate(runs):
        hist = _load_csv_rows(rdir / "psro_history.csv")
        iters = [int(r["iteration"]) for r in hist]
        ls = "-" if idx == 0 else "--"
        axes[0].plot(
            iters,
            [float(r["jammer_value"]) for r in hist],
            marker="o",
            linestyle=ls,
            label=f"{label} 蓝方 J",
        )
        axes[0].plot(
            iters,
            [float(r["radar_value"]) for r in hist],
            marker="s",
            linestyle=ls,
            label=f"{label} 红方 R",
        )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Stackelberg PSRO 迭代轮次")
    axes[0].set_ylabel("SSE 期望回报")
    axes[0].set_title("Stackelberg PPO-PSRO 均衡演化轨迹", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # 右图：1000 回合承诺稳健性与外部 Follower 遗憾审计
    x = np.arange(len(runs))
    width = 0.24
    sse_l = []
    ext_l = []
    f_reg = []
    for _, rdir in runs:
        audit = _load_json(rdir / "commitment_audit.json")
        sse_l.append(float(audit["sse_leader_return_audit"]))
        ext_l.append(float(audit["leader_realized_under_external_follower"]))
        f_reg.append(float(audit["follower_external_regret"]))

    axes[1].bar(x - width, sse_l, width, label="SSE 承诺理论 Leader 收益", color="#1f77b4")
    axes[1].bar(x, ext_l, width, label="外部探针攻击下实测 Leader 收益", color="#ff7f0e")
    axes[1].bar(x + width, f_reg, width, label="外部 Follower 探针遗憾", color="#2ca02c")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r[0] for r in runs], fontsize=9)
    axes[1].set_ylabel("回报 / 外部遗憾")
    axes[1].set_title("1000 回合先手承诺稳健性与外部 Follower 审计", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    fig.suptitle("Stackelberg PPO-PSRO 演化与独立闭环承诺审计", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[STK_PLOTS] wrote {out_path}")
    return out_path


def generate_stackelberg_plots(
    *,
    radar_dir: Path | None = None,
    jammer_dir: Path | None = None,
    output_dir: Path = Path("local_runs/figures"),
    dpi: int = 200,
) -> dict[str, object]:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = (
        radar_dir
        if (radar_dir is not None and (radar_dir / "manifest.json").is_file())
        else jammer_dir
    )
    if primary is None or not (primary / "manifest.json").is_file():
        raise FileNotFoundError("At least one valid Stackelberg run directory is required")

    generated = [
        str(
            _plot_bimatrix_and_commitment(
                primary, output_dir / "stackelberg_bimatrix_and_commitment.png", dpi=dpi
            )
        ),
        str(
            _plot_vs_simultaneous(
                primary, output_dir / "stackelberg_vs_simultaneous.png", dpi=dpi
            )
        ),
        str(
            _plot_psro_and_audit(
                radar_dir, jammer_dir, output_dir / "stackelberg_psro_and_audit.png", dpi=dpi
            )
        ),
    ]
    manifest = {
        "radar_dir": str(radar_dir) if radar_dir else None,
        "jammer_dir": str(jammer_dir) if jammer_dir else None,
        "generated_files": generated,
    }
    write_json(output_dir / "stackelberg_plot_manifest.json", manifest)
    print(f"[STK_PLOTS] generated {len(generated)} figures -> {output_dir}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成 1v1 一般和主从博弈（Stackelberg）对比图")
    parser.add_argument(
        "--radar-dir",
        type=Path,
        default=Path("local_runs/formal/stackelberg_game/radar_leader"),
    )
    parser.add_argument(
        "--jammer-dir",
        type=Path,
        default=Path("local_runs/formal/stackelberg_game/jammer_leader"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("local_runs/figures"))
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    radar_dir = args.radar_dir if args.radar_dir and args.radar_dir.is_dir() else None
    jammer_dir = args.jammer_dir if args.jammer_dir and args.jammer_dir.is_dir() else None
    generate_stackelberg_plots(
        radar_dir=radar_dir,
        jammer_dir=jammer_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
