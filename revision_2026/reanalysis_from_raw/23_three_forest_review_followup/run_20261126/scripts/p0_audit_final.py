"""P0.1c — final leakage audit: RUN22 vs component folds vs within-fold matching."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
OUT = RUN / "01_p0_folds"


def load_events(fold_col: str) -> pd.DataFrame:
    ev = pd.read_csv(RUN22 / "02_events" / "event_registry.csv")
    if fold_col == "fold_id":
        folds = pd.read_csv(RUN22 / "02_events" / "fold_assignment.csv")[["event_id", "fold_id"]]
    else:
        folds = pd.read_csv(OUT / "fold_assignment_v2.csv")[["event_id", "fold_id_v2"]]
        folds = folds.rename(columns={"fold_id_v2": "fold_id"})
    ev = ev.merge(folds, on="event_id", how="left").rename(columns={"fold_id": "fold"})
    a5, _, c5, _, e5, f5 = gk.GRID500["transform"]
    ev["pix_key"] = (np.floor((ev.lat - f5) / e5).astype(int).astype(str) + "_" +
                     np.floor((ev.lon - c5) / a5).astype(int).astype(str))
    ev["cell_key"] = ev.cell_row.astype(str) + "_" + ev.cell_col.astype(str)
    return ev


def audit(ev: pd.DataFrame, ctrl: pd.DataFrame) -> dict:
    ctrl = ctrl.copy()
    ctrl["cell_key"] = ctrl.cell_row.astype(str) + "_" + ctrl.cell_col.astype(str)
    ctrl["fold"] = ctrl.event_id.map(dict(zip(ev.event_id, ev.fold)))
    allsites = pd.concat([ev[["cell_key", "fold"]], ctrl[["cell_key", "fold"]]])
    cell_multi = int((allsites.groupby("cell_key").fold.nunique() > 1).sum())
    pix_multi = int((ev.groupby("pix_key").fold.nunique() > 1).sum())
    fire_multi = int((ev.groupby("fire_event_id").fold.nunique() > 1).sum())
    shared = ctrl.groupby("cell_key").fold.nunique()
    cy = ctrl.assign(k=ctrl.cell_key + "|" + ctrl.fire_year.astype(str)).groupby("k").fold.nunique()
    return dict(events=int(len(ev)),
                cells_total=int(allsites.cell_key.nunique()),
                cells_multi_fold=cell_multi,
                native_pixels_multi_fold=pix_multi,
                fire_events_multi_fold=fire_multi,
                control_cells_shared_across_folds=int((shared > 1).sum()),
                control_cell_year_combos_cross_fold=int((cy > 1).sum()),
                controls=int(len(ctrl)))


def main() -> int:
    rows = []
    # scheme 1: RUN22 folds + RUN22 controls
    ev1 = load_events("fold_id")
    c1 = pd.read_csv(RUN22 / "02_events" / "control_matches.csv")
    a1 = audit(ev1, c1)
    rows.append(dict(scheme="RUN22", **a1))
    # scheme 2: component folds + RUN22 controls
    ev2 = load_events("fold_id_v2")
    a2 = audit(ev2, c1)
    rows.append(dict(scheme="component_folds", **a2))
    # scheme 3: component folds + within-fold matching
    c3 = pd.read_csv(OUT / "control_matches_v2.csv")
    a3 = audit(ev2, c3)
    rows.append(dict(scheme="within_fold_matching", **a3))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fold_leakage_audit.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    (OUT / "fold_leakage_audit.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
