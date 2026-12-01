"""P2 — fire-detection funnel, dNBR event panel, forest-type agreement and a
severity-stratified look at the paired net effect.

Local data only:
  * 02_events/candidates_all.csv (per-candidate status and evidence)
  * 05_processed/dnbr_point_level.csv (per-sample usable dNBR, author convention)
  * 04_p0_pairs/paired_events_v2.csv (event-level burned/control RRI per run)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
G1K = RUN22 / "03_grids" / "grid1k"
PAIRS = RUN / "04_p0_pairs"
OUT = RUN / "07_p2_fire_severity"
OUT.mkdir(parents=True, exist_ok=True)
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
COUNTRIES = {1: "BGD", 2: "CHN", 3: "IND", 4: "KHM", 5: "LAO", 6: "MMR", 7: "THA", 8: "VNM"}


def funnel() -> pd.DataFrame:
    cand = pd.read_csv(RUN22 / "02_events" / "candidates_all.csv", low_memory=False)
    with rasterio.open(G1K / "1km_country.tif") as ds:
        adm = ds.read(1)
    cand["country"] = [COUNTRIES.get(int(adm[r, c]), "other")
                       for r, c in zip(cand.cell_row, cand.cell_col)]
    rows = []
    for (cohort, country), g in cand.groupby(["cohort", "country"]):
        rows.append(dict(cohort=cohort, country=country, candidates=len(g),
                         mcd64a1_confirmed=int((g.fire_year > 0).sum()),
                         type_target=int(g.type_prev.isin([2, 4, 5]).sum()),
                         no_repeat_fire=int((~g.repeat_burn.astype(bool) & (g.fire_year > 0)).sum()),
                         npp_window_ok=int((g.npp_window_ok.astype(bool)).sum()),
                         main=int((g.status == "main").sum()),
                         below_forest=int((g.status == "below_forest").sum()),
                         below_type=int((g.status == "below_type").sum()),
                         below_burn=int((g.status == "below_burn").sum()),
                         below_npp_cov=int((g.status == "below_npp_cov").sum()),
                         repeat_fire=int((g.status == "repeat_fire").sum()),
                         unresolved=int((g.status.str.startswith(("unresolved", "late"))).sum())))
    out = pd.DataFrame(rows).sort_values(["cohort", "country"])
    out.to_csv(OUT / "fire_detection_flow.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    return out


def dnbr_panel() -> pd.DataFrame:
    reg = pd.read_csv(RUN22 / "02_events" / "event_registry.csv")
    dnbr = pd.read_csv(RAW / "05_processed" / "dnbr_point_level.csv")
    dnbr = dnbr[dnbr.usable.astype(bool)].copy()
    # severity uses pre minus post, so the sign is reversed from the author field
    dnbr["severity"] = -dnbr["dnbr"]
    per_sample = dnbr.groupby("sample_id").severity.mean()
    rows = []
    for rec in reg.itertuples():
        ids = str(rec.sample_ids).split(";") if isinstance(rec.sample_ids, str) else []
        vals = [per_sample.get(i) for i in ids if i in per_sample.index]
        vals = [v for v in vals if np.isfinite(v)]
        rows.append(dict(event_id=rec.event_id, cohort=rec.cohort, fire_year=int(rec.fire_year),
                         forest_type_pre=int(rec.forest_type_pre),
                         n_samples=len(ids), n_severity=len(vals),
                         severity=float(np.mean(vals)) if vals else np.nan))
    panel = pd.DataFrame(rows)
    panel.to_parquet(OUT / "dnbr_event_panel.parquet", index=False)
    panel.to_csv(OUT / "dnbr_event_panel.csv", index=False, encoding="utf-8-sig")
    have = panel.dropna(subset=["severity"])
    print(f"events with severity: {len(have)}/{len(panel)}", flush=True)
    print(have.groupby(["cohort", "forest_type_pre"]).severity.describe()[["count", "mean", "50%"]]
          .round(3).to_string(), flush=True)
    return panel


def type_agreement() -> pd.DataFrame:
    cand = pd.read_csv(RUN22 / "02_events" / "candidates_all.csv", low_memory=False)
    sub = cand[cand.author_type_code.notna() & cand.type_prev.isin([2, 4, 5])].copy()
    sub["match"] = sub.author_type_code.astype(int) == sub.type_prev.astype(int)
    out = (sub.groupby(["cohort", "type_prev"]).match
           .agg(n="size", agree="sum").reset_index())
    out["agreement_pct"] = 100 * out.agree / out.n
    out["type_name"] = out.type_prev.map(TYPE_NAME)
    out.to_csv(OUT / "forest_type_agreement.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    return out


def severity_stratified(panel: pd.DataFrame) -> pd.DataFrame:
    pairs = pd.read_csv(PAIRS / "paired_events_v2.csv")
    df = pairs.merge(panel[["event_id", "severity"]], on="event_id", how="left")
    rows = []
    for t in (2, 4, 5):
        sub = df[(df.forest_type_pre == t)].dropna(subset=["severity"])
        if len(sub) < 30:
            continue
        q1, q2 = sub.severity.quantile([1 / 3, 2 / 3])
        sub = sub.assign(sev_class=np.where(sub.severity <= q1, "low",
                                            np.where(sub.severity <= q2, "mid", "high")))
        for cls, g in sub.groupby("sev_class"):
            for w in ("2060_ssp126", "2060_ssp370", "2060_ssp585",
                      "2100_ssp126", "2100_ssp370", "2100_ssp585"):
                col = f"net_{w}"
                if col not in g:
                    continue
                rows.append(dict(type=TYPE_NAME[t], severity_class=cls, world=w,
                                 n_events=int(len(g)), net_effect=float(g[col].mean()),
                                 mean_severity=float(g.severity.mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "severity_stratified_net.csv", index=False, encoding="utf-8-sig")
    print(out[out.world == "2100_ssp585"].to_string(index=False), flush=True)
    return out


def main() -> int:
    funnel()
    panel = dnbr_panel()
    type_agreement()
    severity_stratified(panel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
