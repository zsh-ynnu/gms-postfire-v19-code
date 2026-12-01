# Post-fire productivity recovery in the Greater Mekong Subregion

Source code for the v19 revision of *Spatial and forest-type differences in post-fire productivity recovery under future climates in the Greater Mekong Subregion*.

The main workflow estimates pre- and post-fire NPP with two locked random forests. It compares 1981–2010, 2041–2070 and 2071–2100 under the same fire setting and, for future periods, SSP1-2.6, SSP3-7.0 and SSP5-8.5. The primary regional comparison uses 1,044,231 common cells. The site-level analysis compares 1,157 historical burned events and contemporaneous controls. The expanded 2003–2017 event inventory is used in Fig. 2 and the ancillary checks. The production forecasts use the locked model trained on the harmonized historical cohorts.

## Contents

| Path below `revision_2026/` | Purpose |
| --- | --- |
| `reanalysis_from_raw/22_three_forest_rri_redesign/` | CHELSA and Earth Engine retrieval, grid construction, event registry, reusable model and scenario functions |
| `reanalysis_from_raw/23_three_forest_review_followup/run_20261126/` | Final folds, rematching, training, validation, fixed-event predictions, severity, climate, Landsat, uncertainty and SHAP |
| `v9_work/` | Regional prediction, area-weighted changes, and strata by historical burn detection |
| `v10_work/`, `deliverables_v10/source_data/`, `deliverables_v10/figures/` | Table and plotting inputs, R statistical graphs and Python maps |
| `reanalysis_from_raw/24_expanded_fire_events/` | Expanded inventory for Fig. 2 and separate sensitivity and validation analyses |

The directory layout is retained so script-relative data paths resolve consistently. `source_manifest.json` gives the original source SHA-256 and records release-specific edits. Those edits remove machine-specific paths and the original Earth Engine project and asset identifiers, expose the optional figure layout checks, and clarify final model and validation status in the design configuration. The numerical model definitions, filters, weights and estimands are unchanged. The repository contains research scripts and configuration examples. It depends on the data and archived intermediates listed in [RUNBOOK.md](RUNBOOK.md).

## Environment

Use Python 3.12 and install `requirements.txt`. For R figures, install `ggplot2`, `patchwork`, `ragg`, `jsonlite` and `svglite`. Arial was used for the versioned statistical figures, with Helvetica used in PDF export where registered by the script. Install the intended font before comparing output geometry.

From the repository root, put the repository root and shared model utilities on `PYTHONPATH`. For example, in Bash:

```bash
export PYTHONPATH="$PWD:$PWD/revision_2026/reanalysis_from_raw/22_three_forest_rri_redesign/scripts${PYTHONPATH:+:$PYTHONPATH}"
```

In PowerShell:

```powershell
$baseScripts = Join-Path $PWD 'revision_2026/reanalysis_from_raw/22_three_forest_rri_redesign/scripts'
$env:PYTHONPATH = "$PWD;$baseScripts"
```

For Earth Engine, authenticate with your own account and provide an authorized project via `GMS_EE_PROJECT`. Static predictors require the JSON mapping specified in `GMS_STATIC_ASSET_CONFIG`. Use `config/static_assets.example.json` as a template and keep the filled copy outside version control. Leave `GMS_PANEL_AUDIT_DIR` unset to generate figures without the optional external panel-layout audit.

## Publication metadata

Archive the exact code release and separately identify the data snapshot used to reproduce it. Add the final repository and dataset identifiers to the manuscript once they exist. `CITATION.cff` gives the paper title and authors for the code deposit. The authors should confirm the code license before public release. Any licensed third-party inputs should continue to be cited and obtained under their original terms.

## Checks performed on the source release

- Regenerated Figs. 3, 5 and 7 using the archived input CSVs. The regenerated PNG pixels matched the source figures embedded in the v19 manuscript.
- Rebuilt the spatial fold assignment. The output SHA-256 matched the locked run's `fold_assignment_v2.csv`.
- Re-ran the archived flux-site comparison from its original annual inputs. The summary statistics agreed with the archived output.
- Parsed the Python, R and Earth Engine JavaScript sources. The full raw-data-to-publication pipeline and authenticated Earth Engine export were not rerun for this release.
