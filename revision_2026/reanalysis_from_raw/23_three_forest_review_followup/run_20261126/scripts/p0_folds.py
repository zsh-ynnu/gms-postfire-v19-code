"""P0.1 — audit fold leakage and rebuild folds from physical keys.

Physical keys that must never straddle a training/holdout boundary:
  * the 1 km cell (control reuse, duplicate observations)
  * the native 500 m pixel (MODIS MOD17 pixel)
  * the fire event (whole fire stays in one fold)

The script first audits the RUN22 assignment, then builds connected components
over those keys, merges 1-degree blocks that a component spans, and assigns the
block groups to five folds balancing the three forest types.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]   # 23_three_forest_review_followup/run_20261126
RAW = RUN.parent.parent                     # reanalysis_from_raw
RUN22 = RAW / "22_three_forest_rri_redesign"
OUT = RUN / "01_p0_folds"
OUT.mkdir(parents=True, exist_ok=True)
N_FOLDS = 5
SEED = 20261126
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(RUN22 / "02_events" / "event_registry.csv")
    folds = pd.read_csv(RUN22 / "02_events" / "fold_assignment.csv")
    ev = ev.merge(folds[["event_id", "fold_id", "block_lon", "block_lat"]], on="event_id", how="left")
    # native pixel: the MOD17 pixel of the sampled point
    a5, _, c5, _, e5, f5 = gk.GRID500["transform"]
    ev["pix_row"] = np.floor((ev.lat - f5) / e5).astype(int)
    ev["pix_col"] = np.floor((ev.lon - c5) / a5).astype(int)
    ev["cell_key"] = ev.cell_row.astype(str) + "_" + ev.cell_col.astype(str)
    ev["pix_key"] = ev.pix_row.astype(str) + "_" + ev.pix_col.astype(str)
    return ev


def load_controls() -> pd.DataFrame:
    c = pd.read_csv(RUN22 / "02_events" / "control_matches.csv")
    c["cell_key"] = c.cell_row.astype(str) + "_" + c.cell_col.astype(str)
    return c


def audit(ev: pd.DataFrame, ctrl: pd.DataFrame, fold_of: dict) -> dict:
    """Leakage metrics for a given event -> fold mapping."""
    ev = ev.copy()
    ev["fold"] = ev.event_id.map(fold_of)
    ctrl = ctrl.copy()
    ctrl["fold"] = ctrl.event_id.map(fold_of)

    def multi(frame, key):
        g = frame.dropna(subset=["fold"]).groupby(key).fold.nunique()
        return int((g > 1).sum()), int(len(g))

    cells_multi, cells_total = multi(pd.concat([
        ev[["cell_key", "fold"]], ctrl[["cell_key", "fold"]]]), "cell_key")
    pix_multi, pix_total = multi(ev[["pix_key", "fold"]], "pix_key")
    fire_multi, fire_total = multi(ev[["fire_event_id", "fold"]], "fire_event_id")

    # controls shared by events that sit in different folds
    shared = ctrl.groupby("cell_key").fold.nunique()
    shared_multi = int((shared > 1).sum())
    # control cell used by events of several folds and several reference years
    ctrl_year = ctrl.assign(key=ctrl.cell_key + "|" + ctrl.fire_year.astype(str))
    yg = ctrl_year.groupby("key").fold.nunique()
    year_multi = int((yg > 1).sum())

    # events whose own cell or pixel is also used by another fold
    ev_cell_folds = pd.concat([ev[["cell_key", "fold"]], ctrl[["cell_key", "fold"]]]) \
        .dropna().groupby("cell_key").fold.nunique()
    ev["cell_folds"] = ev.cell_key.map(ev_cell_folds)
    ev_pix_folds = ev.dropna(subset=["fold"]).groupby("pix_key").fold.nunique()
    ev["pix_folds"] = ev.pix_key.map(ev_pix_folds)

    return dict(
        events=int(len(ev)),
        folds=int(ev.fold.nunique()),
        cells_total=cells_total, cells_multi_fold=cells_multi,
        native_pixels_total=pix_total, native_pixels_multi_fold=pix_multi,
        fire_events_total=fire_total, fire_events_multi_fold=fire_multi,
        control_cells_shared_across_folds=shared_multi,
        control_cell_year_combos_cross_fold=year_multi,
        events_sharing_cell_across_folds=int((ev.cell_folds > 1).sum()),
        events_sharing_native_pixel_across_folds=int((ev.pix_folds > 1).sum()),
    )


def build_components(ev: pd.DataFrame, ctrl: pd.DataFrame) -> tuple[DSU, pd.DataFrame]:
    """Union events that share a 1 km cell, native pixel or fire event."""
    sites = []
    for rec in ev.itertuples():
        sites.append(dict(kind="event", site_id=rec.event_id, event_id=rec.event_id,
                          cell_key=rec.cell_key, pix_key=rec.pix_key,
                          fire_event_id=rec.fire_event_id))
    for rec in ctrl.itertuples():
        sites.append(dict(kind="control", site_id=f"{rec.event_id}#{rec.cell_key}",
                          event_id=rec.event_id, cell_key=rec.cell_key, pix_key=None,
                          fire_event_id=None))
    sites = pd.DataFrame(sites)
    dsu = DSU(len(sites))
    for key in ("cell_key", "pix_key", "fire_event_id"):
        sub = sites.dropna(subset=[key])
        for _, idx in sub.groupby(key).indices.items():
            first = idx[0]
            for other in idx[1:]:
                dsu.union(first, other)
    comp = np.array([dsu.find(i) for i in range(len(sites))])
    sites["component"] = comp
    # a component that contains controls is anchored on its events
    ev_comp = sites[sites.kind == "event"][["event_id", "component"]]
    comp_of_event = dict(zip(ev_comp.event_id, ev_comp.component))
    # components are numbered by their smallest event id for reproducibility
    rank = (ev_comp.groupby("component").event_id.min().sort_values()
            .reset_index().reset_index().set_index("component")["index"])
    comp_id = {c: int(rank[c]) for c in rank.index}
    ev["component"] = ev.event_id.map(comp_of_event).map(comp_id)
    return dsu, ev


def assign_folds(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge block groups spanned by a component, then deal folds per type."""
    comp_blocks = ev.groupby("component").apply(
        lambda g: sorted(set(zip(g.block_lon.astype(int), g.block_lat.astype(int)))),
        include_groups=False)
    # union blocks that any component spans
    block_index = {}
    for blocks in comp_blocks:
        for b in blocks:
            block_index.setdefault(b, len(block_index))
    dsu = DSU(len(block_index))
    for blocks in comp_blocks:
        if len(blocks) > 1:
            first = block_index[blocks[0]]
            for b in blocks[1:]:
                dsu.union(first, block_index[b])
    group_of_block = {b: dsu.find(i) for b, i in block_index.items()}
    ev["block_group"] = [group_of_block[(int(a), int(b))]
                         for a, b in zip(ev.block_lon, ev.block_lat)]

    groups = ev.groupby("block_group").agg(
        n=("event_id", "size"),
        EBF=("forest_type_pre", lambda s: int((s == 2).sum())),
        DBF=("forest_type_pre", lambda s: int((s == 4).sum())),
        MF=("forest_type_pre", lambda s: int((s == 5).sum())),
        lon=("lon", "mean"), lat=("lat", "mean")).reset_index()
    rng = np.random.default_rng(SEED)
    groups = groups.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    fold_load = {f: {2: 0, 4: 0, 5: 0} for f in range(1, N_FOLDS + 1)}
    fold_of_group = {}
    for rec in groups.itertuples():
        best, best_score = None, None
        for f in range(1, N_FOLDS + 1):
            score = sum(fold_load[f][t] + getattr(rec, TYPE_NAME[t]) for t in (2, 4, 5))
            if best_score is None or score < best_score:
                best, best_score = f, score
        fold_of_group[rec.block_group] = best
        for t in (2, 4, 5):
            fold_load[best][t] += getattr(rec, TYPE_NAME[t])
    ev["fold_id_v2"] = ev.block_group.map(fold_of_group)
    balance = pd.DataFrame([dict(fold=f, **{TYPE_NAME[t]: fold_load[f][t] for t in (2, 4, 5)},
                                 total=sum(fold_load[f].values()))
                            for f in range(1, N_FOLDS + 1)])
    return ev, balance


def main() -> int:
    ev = load_events()
    ctrl = load_controls()
    old_fold = dict(zip(ev.event_id, ev.fold_id))
    before = audit(ev, ctrl, old_fold)
    print("RUN22 assignment:", json.dumps(before, indent=2), flush=True)

    dsu, ev2 = build_components(ev, ctrl)
    ev2, balance = assign_folds(ev2)
    new_fold = dict(zip(ev2.event_id, ev2.fold_id_v2))
    after = audit(ev, ctrl, new_fold)
    print("component-based assignment (controls still the old ones):",
          json.dumps(after, indent=2), flush=True)

    ev2[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row", "cell_col",
         "pix_row", "pix_col", "fire_event_id", "block_lon", "block_lat", "block_group",
         "fold_id", "fold_id_v2", "component"]].to_csv(
        OUT / "fold_assignment_v2.csv", index=False, encoding="utf-8-sig")
    balance.to_csv(OUT / "fold_balance_v2.csv", index=False, encoding="utf-8-sig")

    audit_rows = []
    for label, d in (("RUN22", before), ("component_v2", after)):
        for k, v in d.items():
            audit_rows.append(dict(scheme=label, metric=k, value=v))
    pd.DataFrame(audit_rows).to_csv(OUT / "fold_leakage_audit.csv", index=False,
                                    encoding="utf-8-sig")
    print(balance.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
