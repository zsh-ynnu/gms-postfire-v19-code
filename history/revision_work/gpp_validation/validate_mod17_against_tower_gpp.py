from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TOWER = Path("revision_work/gpp_validation/tower_gpp_annual_from_japanflux_yy.csv")


def metrics(df: pd.DataFrame) -> dict:
    obs = df["gpp_tower_gC_m2_yr"].astype(float)
    pred = df["gpp_mod17_gC_m2_yr"].astype(float)
    diff = pred - obs
    n = len(df)
    r = obs.corr(pred) if n > 1 else np.nan
    return {
        "n": n,
        "r": r,
        "R2": r * r if pd.notna(r) else np.nan,
        "RMSE_gC_m2_yr": float(np.sqrt(np.mean(diff**2))) if n else np.nan,
        "MAE_gC_m2_yr": float(np.mean(np.abs(diff))) if n else np.nan,
        "Bias_MOD17_minus_tower_gC_m2_yr": float(np.mean(diff)) if n else np.nan,
        "PBIAS_percent": float(100 * diff.sum() / obs.sum()) if n and obs.sum() != 0 else np.nan,
        "tower_mean_gC_m2_yr": float(obs.mean()) if n else np.nan,
        "mod17_mean_gC_m2_yr": float(pred.mean()) if n else np.nan,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod17", required=True, help="CSV exported from gee_extract_mod17_gpp_for_downloaded_sites.js")
    parser.add_argument("--tower", default=str(DEFAULT_TOWER), help="Tower annual GPP CSV generated from JapanFlux2024 YY files")
    parser.add_argument("--out_dir", default="revision_work/gpp_validation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tower = pd.read_csv(args.tower)
    tower = tower.rename(columns={"gpp_tower_gC_m2_yr_from_yy": "gpp_tower_gC_m2_yr"})
    tower = tower[["site", "year", "gpp_column", "gpp_tower_gC_m2_yr", "note"]].dropna(
        subset=["site", "year", "gpp_tower_gC_m2_yr"]
    )
    tower["year"] = tower["year"].astype(int)

    mod17 = pd.read_csv(args.mod17)
    mod17_cols = {c.lower(): c for c in mod17.columns}
    if "gpp_mod17_gc_m2_yr" not in mod17_cols:
        raise ValueError(f"Could not find gpp_mod17_gC_m2_yr column in {args.mod17}")
    mod17 = mod17.rename(columns={mod17_cols["gpp_mod17_gc_m2_yr"]: "gpp_mod17_gC_m2_yr"})
    mod17["year"] = mod17["year"].astype(int)

    merged = tower.merge(mod17, on=["site", "year"], how="inner")
    merged = merged.dropna(subset=["gpp_mod17_gC_m2_yr", "gpp_tower_gC_m2_yr"])
    merged.to_csv(out_dir / "mod17_vs_tower_gpp_matched_site_years.csv", index=False, encoding="utf-8-sig")

    rows = []
    group_cols = ["extraction"]
    if "forest_validation_use" in merged.columns:
        group_cols = ["extraction", "forest_validation_use"]
    for keys, grp in merged.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(metrics(grp))
        rows.append(row)

    for extraction, grp in merged.groupby("extraction", dropna=False):
        row = {"extraction": extraction, "forest_validation_use": "ALL"}
        row.update(metrics(grp))
        rows.append(row)

    for (extraction, site), grp in merged.groupby(["extraction", "site"], dropna=False):
        row = {"extraction": extraction, "forest_validation_use": f"SITE_{site}"}
        row.update(metrics(grp))
        rows.append(row)

    primary = merged[
        (merged.get("in_gms", 0) == 1)
        & (merged.get("forest_validation_use", "").astype(str).str.contains("primary", na=False))
    ]
    if not primary.empty:
        for extraction, grp in primary.groupby("extraction", dropna=False):
            row = {"extraction": extraction, "forest_validation_use": "PRIMARY_GMS_FOREST_ONLY"}
            row.update(metrics(grp))
            rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "mod17_vs_tower_gpp_validation_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(f"\nMatched rows: {len(merged)}")


if __name__ == "__main__":
    main()
