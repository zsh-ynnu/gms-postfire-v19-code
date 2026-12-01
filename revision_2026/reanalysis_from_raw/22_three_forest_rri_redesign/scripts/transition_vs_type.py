"""Cross-tabulate the paper's forest-transition types (SF/DF/NF) with forest types.

The manuscript classifies the landscape by 2001->2040 land-cover transitions
(stable, degraded, new, persistent non-forest); this project classifies fires by
IGBP forest type (EBF/DBF/MF).  The two are different axes, and this script
documents how they co-occur on the 1 km map support and on the fire events.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
RAW = RUN.parent
AREA = RAW.parent.parent / "history" / "data" / "data" / "Forest_area"
OUT = RUN / "03_grids"
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
TRANSITIONS = {
    "SF": AREA / "stable_forest" / "StableForest_future585.shp",
    "DF": AREA / "degraded_forest" / "DegradedForest_future585.shp",
    "NF": AREA / "new_forest" / "NewForest_future585.shp",
}
DF_BASELINE = AREA / "degraded_forest" / "DegradForest_baseline.shp"


def rasterise(path: Path) -> np.ndarray:
    g = gpd.read_file(path)
    shapes = [(geom, 1) for geom in g.geometry if geom is not None]
    return rasterize(shapes, out_shape=(gk.GRID1K["height"], gk.GRID1K["width"]),
                     transform=Affine(*gk.GRID1K["transform"]), fill=0, dtype="uint8")


def main() -> int:
    trans = {k: rasterise(v) for k, v in TRANSITIONS.items()}
    trans["DFb"] = rasterise(DF_BASELINE)
    print("mask areas (1 km cells): " +
          ", ".join(f"{k}={int(v.sum()):,}" for k, v in trans.items()), flush=True)
    print("pairwise overlaps: SF&DF={:,} SF&NF={:,} DF&NF={:,}".format(
        int((trans["SF"] & trans["DF"]).sum()), int((trans["SF"] & trans["NF"]).sum()),
        int((trans["DF"] & trans["NF"]).sum())), flush=True)
    stack = np.stack([trans["SF"], trans["DF"], trans["NF"]])
    code = np.argmax(stack, axis=0) + 1          # 1=SF 2=DF 3=NF
    any_forest = stack.sum(axis=0) > 0
    code = np.where(any_forest, code, 0)
    name = {0: "其他(非三类)", 1: "SF 稳定", 2: "DF 退化(未来层)", 3: "NF 新增"}
    # variant with the baseline degraded-forest layer
    code_b = code.copy()
    code_b[trans["DFb"] > 0] = 2
    name_b = {0: "其他(非三类)", 1: "SF 稳定", 2: "DF 退化(基线层)", 3: "NF 新增"}

    # ---- map support -----------------------------------------------------
    cells = pd.read_parquet(OUT / "map_cells_1k.parquet")
    cells["transition"] = code[cells.cell_row.to_numpy(), cells.cell_col.to_numpy()]
    tab = pd.crosstab(cells.forest_type_pre.map(TYPE_NAME), cells.transition.map(name))
    pct = (tab.div(tab.sum(axis=1), axis=0) * 100).round(1)
    print("=== 1 km 制图支撑：林型 × 过渡类型（单元数） ===")
    print(tab.to_string())
    print("\n=== 行百分比（%）===")
    print(pct.to_string())
    tab.to_csv(RUN / "07_stats" / "type_x_transition_mapcells_counts.csv", encoding="utf-8-sig")
    pct.to_csv(RUN / "07_stats" / "type_x_transition_mapcells_pct.csv", encoding="utf-8-sig")

    # ---- fire events -----------------------------------------------------
    ev = pd.read_csv(RUN / "02_events" / "event_registry.csv")
    ev["transition"] = code[ev.cell_row.to_numpy(), ev.cell_col.to_numpy()]
    tab2 = pd.crosstab(ev.forest_type_pre.map(TYPE_NAME), ev.transition.map(name))
    pct2 = (tab2.div(tab2.sum(axis=1), axis=0) * 100).round(1)
    print("\n=== 过火事件：林型 × 过渡类型（事件数） ===")
    print(tab2.to_string())
    print("\n=== 行百分比（%）===")
    print(pct2.to_string())
    tab2.to_csv(RUN / "07_stats" / "type_x_transition_events_counts.csv", encoding="utf-8-sig")
    pct2.to_csv(RUN / "07_stats" / "type_x_transition_events_pct.csv", encoding="utf-8-sig")
    cells["transition_b"] = code_b[cells.cell_row.to_numpy(), cells.cell_col.to_numpy()]
    ev["transition_b"] = code_b[ev.cell_row.to_numpy(), ev.cell_col.to_numpy()]
    tab_b = pd.crosstab(cells.forest_type_pre.map(TYPE_NAME), cells.transition_b.map(name_b))
    pct_b = (tab_b.div(tab_b.sum(axis=1), axis=0) * 100).round(1)
    tab2_b = pd.crosstab(ev.forest_type_pre.map(TYPE_NAME), ev.transition_b.map(name_b))
    pct2_b = (tab2_b.div(tab2_b.sum(axis=1), axis=0) * 100).round(1)
    print("\n=== 变体：DF 用 DegradForest_baseline.shp（制图支撑，%）===")
    print(pct_b.to_string())
    print("\n=== 变体：DF 用 DegradForest_baseline.shp（过火事件，%）===")
    print(pct2_b.to_string())
    tab_b.to_csv(RUN / "07_stats" / "type_x_transitionB_mapcells_counts.csv", encoding="utf-8-sig")
    pct_b.to_csv(RUN / "07_stats" / "type_x_transitionB_mapcells_pct.csv", encoding="utf-8-sig")
    tab2_b.to_csv(RUN / "07_stats" / "type_x_transitionB_events_counts.csv", encoding="utf-8-sig")
    pct2_b.to_csv(RUN / "07_stats" / "type_x_transitionB_events_pct.csv", encoding="utf-8-sig")
    print("\n（主表：SF/DF/NF 取 future585 三套图层；变体：DF 改用 DegradForest_baseline.shp）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
