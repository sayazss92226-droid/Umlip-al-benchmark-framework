"""Generate publication-ready summary figures in docs/figures/ from completed benchmark runs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
FIG_DIR = REPO_ROOT / "docs" / "figures"


def _load_curve(run_name: str, track: str) -> list[dict]:
    path = RUNS_DIR / run_name / track / "learning_curve.json"
    return json.loads(path.read_text(encoding="utf-8"))


def plot_matrix_learning_curves() -> Path:
    """Plot the 2x2 learning curves across Cu, Si, 3C-SiC, and MgO for all 4 selector tracks."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
        }
    )

    panels = [
        (
            "Cu (FCC Metallic, Init -> 46 Frames)",
            {
                "WindowFPS (max)": "benchmark_large_teacher",
                "QuantileFPS (mean)": "benchmark_cu_quantile_fps_mean",
                "StratifiedQuantileFPS (mean)": "benchmark_cu_stratified_quantile_fps_mean",
            },
            ["benchmark_large_teacher"],
            "Best AL: 14.00 vs 19.82 meV/A (-29.4%)\nQuantile hits R4 Random at N=26",
        ),
        (
            "Si (sp3 Covalent, Init -> 48 Frames)",
            {
                "WindowFPS (max)": "benchmark_si_covalent_tuned",
                "QuantileFPS (mean)": "benchmark_si_covalent_quantile_fps_mean",
                "StratifiedQuantileFPS (mean)": "benchmark_si_covalent_stratified_quantile_fps_mean",
            },
            ["benchmark_si_covalent_tuned"],
            "R1 gap: 63.24 vs 81.95 (-22.8%)\nConverges to L=0 floor (~40.2 meV/A)",
        ),
        (
            "3C-SiC (Polar Covalent, Init -> 48 Frames)",
            {
                "WindowFPS (max)": "benchmark_sic_polar_covalent",
                "QuantileFPS (mean)": "benchmark_sic_quantile_fps_mean",
                "StratifiedQuantileFPS (mean)": "benchmark_sic_stratified_quantile_fps_mean",
            },
            [
                "benchmark_sic_polar_covalent",
                "benchmark_sic_quantile_fps_mean",
                "benchmark_sic_stratified_quantile_fps_mean",
            ],
            "Stratified wins R1-R4 (174.76, -7.8%)\nEliminates R4 C-vacancy forgetting",
        ),
        (
            "MgO (Rock-Salt Ionic, Init -> 48 Frames)",
            {
                "WindowFPS (max)": "benchmark_mgo_ionic_window_fps",
                "QuantileFPS (mean)": "benchmark_mgo_ionic_quantile_fps_mean",
                "StratifiedQuantileFPS (mean)": "benchmark_mgo_ionic_stratified_quantile_fps_mean",
            },
            [
                "benchmark_mgo_ionic_window_fps",
                "benchmark_mgo_ionic_quantile_fps_mean",
                "benchmark_mgo_ionic_stratified_quantile_fps_mean",
            ],
            "Stratified wins R1-R4 (150.76, -30.2%)\nBeats R4 Random already at N=18",
        ),
    ]

    styles = {
        "WindowFPS (max)": {"color": "#2b6cb0", "marker": "o", "lw": 2.0, "ls": "-"},
        "QuantileFPS (mean)": {"color": "#dd6b20", "marker": "^", "lw": 2.1, "ls": "-"},
        "StratifiedQuantileFPS (mean)": {"color": "#c53030", "marker": "D", "lw": 2.5, "ls": "-"},
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=300)
    axes_flat = axes.ravel()

    for ax, (title, runs_map, rnd_runs, note) in zip(axes_flat, panels, strict=True):
        # Random curve (mean + min/max envelope if multiple paired baselines exist)
        rnd_curves = [_load_curve(r, "random") for r in rnd_runs]
        x_rnd = [int(p["n_labeled_total"]) for p in rnd_curves[0]]
        y_mat = np.array([[float(p["force_rmse_mev_ang"]) for p in c] for c in rnd_curves])
        y_mean = np.mean(y_mat, axis=0)
        if len(rnd_curves) > 1:
            ax.fill_between(
                x_rnd,
                np.min(y_mat, axis=0),
                np.max(y_mat, axis=0),
                color="#718096",
                alpha=0.16,
                label="Random (min-max range)",
            )
            ax.plot(
                x_rnd,
                y_mean,
                color="#4a5568",
                linestyle="--",
                marker="s",
                linewidth=2.0,
                markersize=5,
                label="Random (mean)",
            )
        else:
            ax.plot(
                x_rnd,
                y_mean,
                color="#4a5568",
                linestyle="--",
                marker="s",
                linewidth=2.0,
                markersize=5,
                label="Random",
            )

        for label, run_name in runs_map.items():
            curve = _load_curve(run_name, "window_fps")
            x = [int(p["n_labeled_total"]) for p in curve]
            y = [float(p["force_rmse_mev_ang"]) for p in curve]
            st = styles[label]
            ax.plot(
                x,
                y,
                label=label,
                color=st["color"],
                marker=st["marker"],
                linewidth=st["lw"],
                linestyle=st["ls"],
                markersize=5.5,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel("Cumulative Labeled Training Frames (N)")
        ax.set_ylabel("Frozen OOD Force RMSE (meV/Ang)")
        ax.set_xticks(x_rnd)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)

        ax.text(
            0.97,
            0.57,
            note,
            transform=ax.transAxes,
            fontsize=8.5,
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0"},
        )

    fig.suptitle(
        "4x4 Benchmark Learning Curves Across Four Chemical Bonding Regimes (RTX 5080, Teacher=MACE-L, Student=MACE-S)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out = FIG_DIR / "matrix_learning_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def _selected_family_counts(run_name: str, track: str, families: list[str]) -> list[int]:
    counts: Counter[str] = Counter()
    for rd in range(1, 5):
        nl = RUNS_DIR / run_name / track / f"round_{rd:02d}" / "newly_labeled.extxyz"
        for frame in read(nl, index=":"):
            ct = str(frame.info.get("config_type", ""))
            fam = ct.split("_md_")[0] if "_md_" in ct else ct
            counts[fam] += 1
    return [counts[f] for f in families]


def _r4_family_force_rmse(run_name: str, track: str, families: list[str]) -> list[float]:
    curve = _load_curve(run_name, track)
    pc = curve[-1]["per_config_type"]
    vals: list[float] = []
    for fam in families:
        matched = [
            float(v["force_rmse_mev_ang"])
            for k, v in pc.items()
            if k.startswith(f"{fam}_md_")
        ]
        vals.append(float(np.mean(matched)))
    return vals


def plot_mechanism_monopoly_vs_stratified() -> Path:
    """Plot 2x2 mechanism breakdown: selected budget share vs R4 per-family Force RMSE on 3C-SiC & MgO."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), dpi=300)

    specs = [
        {
            "title_top": "3C-SiC: Selected Budget Split (40 Frames across R1-R4)",
            "title_bot": "3C-SiC: Round 4 Frozen-Test Force RMSE by Config Family",
            "families": ["sic_bulk", "sic_slab110", "sic_v_c", "sic_v_si"],
            "fam_labels": ["Bulk", "Slab (110)", "C-Vacancy", "Si-Vacancy"],
            "fam_colors": ["#4299e1", "#48bb78", "#ed8936", "#e53e3e"],
            "sel_tracks": [
                ("Random", "benchmark_sic_stratified_quantile_fps_mean", "random"),
                ("Window\n(max)", "benchmark_sic_polar_covalent", "window_fps"),
                ("Quantile\n(max)", "benchmark_sic_quantile_fps", "window_fps"),
                ("Quantile\n(mean)", "benchmark_sic_quantile_fps_mean", "window_fps"),
                ("Stratified\n(mean)", "benchmark_sic_stratified_quantile_fps_mean", "window_fps"),
            ],
            "err_tracks": [
                ("Random (paired)", "benchmark_sic_stratified_quantile_fps_mean", "random", "#718096"),
                ("QuantileFPS (mean)", "benchmark_sic_quantile_fps_mean", "window_fps", "#dd6b20"),
                ("StratifiedQuantileFPS (mean)", "benchmark_sic_stratified_quantile_fps_mean", "window_fps", "#c53030"),
            ],
        },
        {
            "title_top": "MgO: Selected Budget Split (40 Frames across R1-R4)",
            "title_bot": "MgO: Round 4 Frozen-Test Force RMSE by Config Family",
            "families": ["mgo_bulk", "mgo_slab100", "mgo_v_mg", "mgo_v_o"],
            "fam_labels": ["Bulk", "Slab (100)", "Mg-Vacancy", "O-Vacancy"],
            "fam_colors": ["#4299e1", "#48bb78", "#ed8936", "#e53e3e"],
            "sel_tracks": [
                ("Random", "benchmark_mgo_ionic_stratified_quantile_fps_mean", "random"),
                ("Window\n(max)", "benchmark_mgo_ionic_window_fps", "window_fps"),
                ("Quantile\n(max)", "benchmark_mgo_ionic_quantile_fps", "window_fps"),
                ("Quantile\n(mean)", "benchmark_mgo_ionic_quantile_fps_mean", "window_fps"),
                ("Stratified\n(mean)", "benchmark_mgo_ionic_stratified_quantile_fps_mean", "window_fps"),
            ],
            "err_tracks": [
                ("Random (paired)", "benchmark_mgo_ionic_stratified_quantile_fps_mean", "random", "#718096"),
                ("QuantileFPS (mean)", "benchmark_mgo_ionic_quantile_fps_mean", "window_fps", "#dd6b20"),
                ("StratifiedQuantileFPS (mean)", "benchmark_mgo_ionic_stratified_quantile_fps_mean", "window_fps", "#c53030"),
            ],
        },
    ]

    for col_idx, sp in enumerate(specs):
        ax_top = axes[0, col_idx]
        x_labels = [t[0] for t in sp["sel_tracks"]]
        mat = np.array(
            [
                _selected_family_counts(run_name, track, sp["families"])
                for _, run_name, track in sp["sel_tracks"]
            ],
            dtype=np.float64,
        )
        pct = mat / np.sum(mat, axis=1, keepdims=True) * 100.0
        bottom = np.zeros(len(x_labels))
        x_pos = np.arange(len(x_labels))

        for f_idx, (flabel, fcolor) in enumerate(zip(sp["fam_labels"], sp["fam_colors"], strict=True)):
            vals = pct[:, f_idx]
            ax_top.bar(
                x_pos,
                vals,
                bottom=bottom,
                width=0.58,
                color=fcolor,
                edgecolor="white",
                linewidth=0.8,
                label=flabel,
            )
            for xi, v, b, raw_cnt in zip(x_pos, vals, bottom, mat[:, f_idx], strict=True):
                if v >= 12.0:
                    ax_top.text(
                        xi,
                        b + v * 0.5,
                        f"{int(raw_cnt)}\n({v:.0f}%)",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=7.8,
                        fontweight="bold",
                    )
            bottom += vals

        ax_top.axhline(40.0, color="#1a202c", linestyle=":", linewidth=1.1, alpha=0.75)
        ax_top.set_title(sp["title_top"], pad=8)
        ax_top.set_xticks(x_pos)
        ax_top.set_xticklabels(x_labels)
        ax_top.set_ylabel("Budget Share (%)")
        ax_top.set_ylim(0, 108)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False)

        ax_bot = axes[1, col_idx]
        n_fams = len(sp["families"])
        n_bars = len(sp["err_tracks"])
        width = 0.25
        base_x = np.arange(n_fams)

        for b_idx, (tlabel, run_name, track, color) in enumerate(sp["err_tracks"]):
            errs = _r4_family_force_rmse(run_name, track, sp["families"])
            offset = (b_idx - (n_bars - 1) / 2.0) * width
            bars = ax_bot.bar(
                base_x + offset,
                errs,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                label=tlabel,
            )
            for bar, val in zip(bars, errs, strict=True):
                ax_bot.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 4.0,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

        ax_bot.set_title(sp["title_bot"], pad=8)
        ax_bot.set_xticks(base_x)
        ax_bot.set_xticklabels(sp["fam_labels"])
        ax_bot.set_ylabel("Mean Force RMSE across Test Temps (meV/Ang)")
        ax_bot.set_ylim(0, max(ax_bot.get_ylim()[1] * 1.15, 360 if col_idx == 0 else 470))
        ax_bot.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Defect Budget Monopoly vs. Stratified Floor+Cap Quota on Polar Covalent (3C-SiC) and Ionic (MgO) Pools",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out = FIG_DIR / "mechanism_monopoly_vs_stratified.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    fig1 = plot_matrix_learning_curves()
    fig2 = plot_mechanism_monopoly_vs_stratified()
    print(f"Generated: {fig1}")
    print(f"Generated: {fig2}")


if __name__ == "__main__":
    main()
