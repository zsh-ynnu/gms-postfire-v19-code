"""Figures for the follow-up: EVI trajectories, severity-stratified net effects and
the extended 10-year NPP window."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RUN = Path(__file__).resolve().parents[1]
FIG = RUN / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TYPE = {2: "EBF", 4: "DBF", 5: "MF"}
COLORS = {"EBF": "#1f77b4", "DBF": "#d62728", "MF": "#2ca02c"}


def evi_figure() -> None:
    d = pd.read_csv(RUN / "09_p4_optical/optical_npp_agreement.csv")
    d = d[d.stage == "Y+1"]
    # rebuild the yearly series from the panel
    p = pd.read_csv(RUN / "09_p4_optical/optical_anomaly_panel.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, t in zip(axes, (2, 4, 5)):
        for status, ls, label in ((1, "-", "burned"), (0, "--", "unburned")):
            sub = p[(p.forest_type_pre == t) & (p.fire_status == status)].dropna(subset=["evi_pre"])
            if sub.empty:
                continue
            ys = [100 * sub[f"evi_{k}"].mean() / sub.evi_pre.mean() for k in range(1, 6)]
            ax.plot(range(1, 6), ys, ls, marker="o", color=COLORS[TYPE[t]], label=label)
        ax.axhline(100, color="grey", lw=0.8)
        ax.set_title(TYPE[t])
        ax.set_xlabel("years since fire")
        ax.set_ylabel("Landsat EVI relative to Y-1 (%)")
        ax.legend(fontsize=7)
    fig.suptitle("Same-season Landsat EVI after fire (307 events + matched controls)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_evi_trajectory.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def severity_figure() -> None:
    d = pd.read_csv(RUN / "07_p2_fire_severity/severity_stratified_net.csv")
    d = d[d.world == "2100_ssp585"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(3)
    for i, (t, g) in enumerate(d.groupby("type")):
        g = g.set_index("severity_class").reindex(["low", "mid", "high"])
        y = g.net_effect.to_numpy()
        lo = y - g.lo.to_numpy()
        hi = g.hi.to_numpy() - y
        ax.errorbar(x + (i - 1) * 0.22, y, yerr=[lo, hi], fmt="o", capsize=3,
                    color=COLORS[t], label=t)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["low", "mid", "high"])
    ax.set_xlabel("fire severity tertile (dNBR)")
    ax.set_ylabel("net effect, 2100 ssp585 (pp)")
    ax.set_title("Severity-dependent climate response")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_severity_net.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def long_window_figure() -> None:
    d = pd.read_csv(RUN / "06_p1_validation/long_window_trajectory.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for t, g in d.groupby("type"):
        ax.plot(g.offset, g.mean_npp, marker="o", color=COLORS[t], label=t)
    ax.axvline(-1, color="grey", ls=":", lw=0.8)
    ax.axvline(0, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("years relative to fire")
    ax.set_ylabel("observed NPP (kg C m$^{-2}$ yr$^{-1}$)")
    ax.set_title("Early cohort, extended window (no repeat fire in 10 years)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_long_window.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    evi_figure()
    severity_figure()
    long_window_figure()
    print("figures written to", FIG, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
