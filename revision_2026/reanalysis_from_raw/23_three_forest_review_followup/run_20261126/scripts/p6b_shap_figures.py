"""P6b — SHAP figures: grouped importance, top-variable ranking, swarm and dependence."""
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
OUT = RUN / "12_shap"
FIG = RUN / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TEMP = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10", "bio11"]
PREC = ["bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
TERRAIN = ["elev", "slope", "tri", "aspect"]
SOIL = ["dtb", "ph", "cfvo", "sand", "silt", "tn", "clay", "soc"]
GROUP = {**{v: "temperature" for v in TEMP}, **{v: "precipitation" for v in PREC},
         **{v: "terrain" for v in TERRAIN}, **{v: "soil" for v in SOIL}}
TYPES = ["EBF", "DBF", "MF"]
WORLDS = ["baseline", "2060_ssp126", "2060_ssp370", "2060_ssp585",
          "2100_ssp126", "2100_ssp370", "2100_ssp585"]
COLORS = {"temperature": "#d62728", "precipitation": "#1f77b4",
          "terrain": "#2ca02c", "soil": "#ff7f0e"}


def grouped_importance(imp: pd.DataFrame) -> pd.DataFrame:
    d = imp[imp.target == "rri5"].copy()
    d["group"] = d.variable.map(GROUP)
    g = d.groupby(["world", "type", "group"]).mean_abs_shap.sum().reset_index()
    tot = g.groupby(["world", "type"]).mean_abs_shap.transform("sum")
    g["share"] = g.mean_abs_shap / tot
    g.to_csv(OUT / "shap_group_share.csv", index=False, encoding="utf-8-sig")
    return g


def main() -> int:
    imp = pd.read_csv(OUT / "shap_importance_rf.csv")
    g = grouped_importance(imp)

    # figure 1: group share heatmap per type
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, t in zip(axes, TYPES):
        sub = g[g.type == t].pivot(index="group", columns="world", values="share").reindex(
            ["temperature", "precipitation", "terrain", "soil"])[WORLDS]
        im = ax.imshow(sub.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(WORLDS)))
        ax.set_xticklabels([w.replace("_", "\n") for w in WORLDS], fontsize=6)
        ax.set_yticks(range(4))
        ax.set_yticklabels(sub.index, fontsize=8)
        ax.set_title(t)
        for i in range(sub.shape[0]):
            for j in range(sub.shape[1]):
                ax.text(j, i, f"{sub.iloc[i, j]:.2f}", ha="center", va="center",
                        color="white" if sub.iloc[i, j] < 0.5 else "black", fontsize=6)
    fig.colorbar(im, ax=axes, shrink=0.7, label="share of mean |SHAP|")
    fig.suptitle("SHAP attribution of modelled RRI5 by predictor group", y=1.02)
    fig.savefig(FIG / "fig_shap_group_share.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # figure 2: top-10 variables baseline vs 2100 ssp585
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=False)
    for ax, t in zip(axes, TYPES):
        sub = imp[(imp.type == t) & (imp.target == "rri5") &
                  (imp.world.isin(["baseline", "2100_ssp585"]))]
        top = (sub[sub.world == "baseline"].sort_values("mean_abs_shap", ascending=False)
               .head(10).variable.tolist())
        base = sub[sub.world == "baseline"].set_index("variable").mean_abs_shap.reindex(top)
        fut = sub[sub.world == "2100_ssp585"].set_index("variable").mean_abs_shap.reindex(top)
        y = np.arange(len(top))
        ax.barh(y - 0.2, base.values, height=0.4, color="#4c72b0", label="baseline")
        ax.barh(y + 0.2, fut.values, height=0.4, color="#c44e52", label="2100 ssp585")
        ax.set_yticks(y)
        ax.set_yticklabels(top, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(t)
        ax.set_xlabel("mean |SHAP| (pp)")
        ax.legend(fontsize=7)
    fig.suptitle("Top-10 predictors of modelled RRI5: baseline vs 2100 ssp585")
    fig.tight_layout()
    fig.savefig(FIG / "fig_shap_top_variables.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # figure 3: bee swarm for baseline, EBF and MF
    swarm = pd.read_csv(OUT / "shap_swarm_sample.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=False)
    for ax, t in zip(axes, TYPES):
        sub = swarm[(swarm.type == t) & (swarm.target == "rri5") & (swarm.world == "baseline")]
        if sub.empty:
            continue
        order = (sub.groupby("variable").shap.apply(lambda s: np.abs(s).mean())
                 .sort_values(ascending=False).index.tolist()[:10])
        for i, v in enumerate(order):
            s = sub[sub.variable == v]
            val = s.value.to_numpy()
            val = (val - np.nanmin(val)) / max(np.nanmax(val) - np.nanmin(val), 1e-9)
            y = np.full(len(s), i) + np.random.default_rng(1).normal(0, 0.06, len(s))
            ax.scatter(s.shap, y, c=val, cmap="coolwarm", s=2, alpha=0.6, vmin=0, vmax=1)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(t)
        ax.set_xlabel("SHAP value (pp)")
    fig.suptitle("SHAP swarm, baseline climate (colour = standardised predictor value)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_shap_swarm.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("figures written", flush=True)

    # text summary
    lines = ["# SHAP 重要性汇总（RRI5）\n"]
    for t in TYPES:
        sub = g[g.type == t].pivot(index="group", columns="world", values="share")[WORLDS]
        lines.append(f"\n## {t}\n")
        lines.append("| group | " + " | ".join(WORLDS) + " |")
        lines.append("|" + "---|" * (len(WORLDS) + 1))
        for grp in sub.index:
            lines.append("| " + str(grp) + " | " +
                         " | ".join(f"{v:.2f}" for v in sub.loc[grp].values) + " |")
    (OUT / "shap_summary_tables.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
