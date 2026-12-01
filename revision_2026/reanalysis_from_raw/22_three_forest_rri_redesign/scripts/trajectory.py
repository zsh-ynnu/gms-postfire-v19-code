"""Observed post-fire NPP trajectories and the historical validation figure.

Works on any training table with the shared schema (point or grid), so the same
code documents the EBF fallback and the three-type grid run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
TRAIN = RUN / "04_train"
STAT = RUN / "07_stats"
FIG = RUN / "08_figures"
OFFSETS = [-1, 1, 2, 3, 4, 5]
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF", 8: "other"}


def block_bootstrap_ci(frame: pd.DataFrame, value: str, by: str, reps: int = 2000,
                       seed: int = 20261126) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    blocks = frame[by].dropna().unique()
    if len(blocks) < 2:
        return (np.nan, np.nan)
    means = []
    groups = {b: frame.loc[frame[by] == b, value].to_numpy() for b in blocks}
    for _ in range(reps):
        pick = rng.choice(blocks, size=len(blocks), replace=True)
        vals = np.concatenate([groups[b] for b in pick])
        means.append(np.nanmean(vals))
    return float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="train_chelsa1km")
    ap.add_argument("--label", default="1km")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    STAT.mkdir(parents=True, exist_ok=True)

    pq = TRAIN / f"{args.stem}.parquet"
    dt = pd.read_parquet(pq) if pq.exists() else pd.read_csv(TRAIN / f"{args.stem}.csv")
    dt = dt[dt.fire_status.isin([0, 1])]

    # absolute and relative trajectories per forest type and fire status
    rows = []
    for (t, status), g in dt.groupby(["forest_type_pre", "fire_status"]):
        for off in OFFSETS:
            sub = g[g.offset == off]
            if sub.empty:
                continue
            lo, hi = block_bootstrap_ci(sub, "observed_npp", "fold_id")
            rows.append(dict(forest_type=int(t), fire_status=int(status), offset=off,
                             n=int(len(sub)), mean=float(sub.observed_npp.mean()),
                             lo=lo, hi=hi))
    traj = pd.DataFrame(rows)
    traj["type_name"] = traj.forest_type.map(TYPE_NAME)
    traj.to_csv(STAT / f"observed_trajectory_{args.label}.csv", index=False)

    rel = traj.pivot_table(index=["forest_type", "offset"], columns="fire_status",
                           values="mean").reset_index()
    rel.columns = ["forest_type", "offset", "unburned", "burned"]
    rel["rri_burned"] = 100 * rel.burned / rel.loc[rel.offset == -1].set_index("forest_type").burned.reindex(rel.forest_type).to_numpy()
    rel["rri_unburned"] = 100 * rel.unburned / rel.loc[rel.offset == -1].set_index("forest_type").unburned.reindex(rel.forest_type).to_numpy()
    rel.to_csv(STAT / f"observed_rri_{args.label}.csv", index=False)

    types = sorted(traj.forest_type.unique())
    fig, axes = plt.subplots(1, len(types), figsize=(3.6 * len(types), 3.4), squeeze=False)
    for ax, t in zip(axes[0], types):
        for status, color, label in ((1, "#d62728", "burned"), (0, "#1f77b4", "matched unburned")):
            sub = traj[(traj.forest_type == t) & (traj.fire_status == status)]
            if sub.empty:
                continue
            ax.plot(sub.offset, sub["mean"], marker="o", color=color, label=label)
            ax.fill_between(sub.offset, sub.lo, sub.hi, color=color, alpha=0.2)
        ax.axvline(-1, color="grey", lw=0.8, ls=":")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(TYPE_NAME.get(t, str(t)))
        ax.set_xlabel("years relative to fire (Y)")
        ax.set_ylabel("observed NPP (kg C m$^{-2}$ yr$^{-1}$)")
        ax.legend(fontsize=7)
    fig.suptitle(f"Observed NPP trajectories ({args.label}) with 95 % block-bootstrap bands")
    fig.tight_layout()
    fig.savefig(FIG / f"fig_observed_trajectory_{args.label}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"fig_observed_trajectory_{args.label}.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = dict(stem=args.stem, label=args.label,
                   types={TYPE_NAME.get(int(t), str(t)): int(n) for t, n in
                          dt[dt.offset == -1].groupby("forest_type_pre").size().items()},
                   relative=rel.to_dict(orient="records"))
    (STAT / f"trajectory_summary_{args.label}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(traj.to_string(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
