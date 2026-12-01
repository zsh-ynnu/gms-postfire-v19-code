# Reproduction guide

Commands are run from the repository root. The abbreviations below refer to paths under `revision_2026/reanalysis_from_raw/`: `base` is `22_three_forest_rri_redesign` and `follow` is `23_three_forest_review_followup/run_20261126`. Data and models should come from the same locked run when reproducing published values. All stages write outputs into their own subdirectories. Use a separate working copy for regenerated runs.

## Inputs and access

| Input | Placement or provider |
| --- | --- |
| MODIS annual NPP, land cover and burned area | Set `GMS_EE_PROJECT`; `base/scripts/gee_stacks.py` retrieves MOD17A3HGF.061, MCD12Q1.061 and MCD64A1.061 stacks into `base/11_gee/` (2001–2022). The binary burn-year and forest-support aggregation code consumes the original stack bands. |
| CHELSA v2.1 baseline and CMIP6 | `base/scripts/chelsa_fetch.py` identifies, retrieves and stacks the public layers in `base/01_climate/`. Use the actual scenario layers in `stacks/`, and individual GCM windows in `windows/`. The five GCMs are GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0 and UKESM1-0-LL. The main projections average the five models per variable before RF prediction. |
| Terrain and soil | Supply the 12 study layers on the same support, via the configured Earth Engine assets or the archived `base/11_gee/static_500m.tif`. The repository cannot infer or grant access to equivalent private assets. Preserve predictor units and bands. |
| Regional geometry | Study boundary `history/data/data/GMS/MKarea.shp` with sidecars, GADM 4.1 national GeoJSONs in `revision_2026/reanalysis_from_raw/03_raw_downloads/boundaries/`, and `16_counterfactual_spatial_heterogeneity/07_maps_python/arrays/study_boundary.geojson` under the reanalysis root for plotting. Some administrative summaries also use subnational GADM files. |
| Historical candidates | Early candidate cache `20_rf3_native_review/cache/p2_early_candidate24003_xls.csv` and harmonized active-fire sample registry `02_sample_master/sample_registry_country.csv` under the reanalysis root. These author-generated input rosters are required by `build_events.py`. |
| Legacy reference mask | `RRI0010.tif` under `history/data/`. The regional script uses its valid-data footprint for spatial support. The historical pre-fire NPP denominator in the v19 calculations is from the locked v19 model. |
| Locked model and training provenance | `follow/03_p0_scale/models_1km_v2.joblib`, `models_500m_v2.joblib`, `follow/02_p0_support/train_1km_v2.parquet`, `train_500m_v2.parquet`, and `follow/outputs/locked_model_manifest.json`. Reproduction from a provided snapshot requires the matching model/hash pair. Retraining creates a new model and a new manifest. |
| Landsat and MCD43A4 | The relevant Earth Engine extraction scripts query public collections, using harmonized event coordinates and folds from the locked run. The archived Copernicus NPP and flux-site GPP comparisons have separate scripts under `history/revision_work/`. The original product inputs and site observations must be obtained separately. |

Expected external inputs also include archived comparison intermediates where a script compares the final analysis with an earlier one. `p0_deliverables.py`, for example, reads `base/07_stats/paired_net_by_event_1km.csv` and `base/05_models/scale_decision_table.csv` for the change ledger. To reproduce that ledger, use those archived tables from the corresponding run. The regional mask and older comparison tables are separate dependencies from the climate scenarios.

## Execution order

1. In `base/scripts/`, use `chelsa_fetch.py --help` to choose the `build-sources`, `fetch-sources` and `build-stacks` stages, passing `--root` where required. Run `gee_stacks.py` with the required products, followed by `build_1k_stacks.py` and `build_events.py`. Keep the two historical candidate files and boundary in place before building the event registry. Generate the initial fold/control records with `match_controls.py`, or use the locked archived tables. The follow-up leakage audit needs those initial comparison records.
2. In `follow/scripts/`, run `p0_folds.py`, `p0_rematch.py` and `p0_audit_final.py` for fold assignment, rematching and leakage checks. Run `p0_common_support.py` to construct forest-masked NPP, `p0_build_training.py` to create both training tables and `p0_fit.py` to fit the two models at each scale. Run `p0_pairs.py` and `p0_deliverables.py` for the paired comparison, map cells and locked-model manifest. The main fit is the scikit-learn implementation used by `p0_fit.py`.
3. Run the independent supplementary branches when their inputs exist. `p1_validation.py` and `p1b_extended.py` handle validation and window/denominator sensitivities. Run `p2_fire_severity.py`, the Earth Engine extraction `p2b_dnbr_gee.py`, then `p2c_severity.py` for severity. Run `p3_climate.py` for climate support and perturbation. Run `p4_evi_gee.py` and `p4b_agreement.py` for optical evidence. Run `p5_uncertainty.py` for fixed-sample refits and single-GCM runs and `p6_shap.py` for surrogate fitting and attribution. `figures_followup.py` and `p6b_shap_figures.py` produce supporting plots.
4. Run `revision_2026/v9_work/regional_rri_v9.py`, `regional/burn_history_rri.py` and `regional/burn_history_decline_geography.py` for regional estimates. Run `revision_2026/v10_work/compute_revision_stats.py` and `deliverables_v10/source_data/v14_regional_npp.py` for plotting inputs. `deliverables_v10/source_data/` is the staging directory for manuscript inputs. Run `v13_diagnostics.py`, then `stage_figure_inputs.py` to copy the archived regional and paired RRI inputs and prepare the two-column severity chart input. Regional and paired-event outputs answer different questions and have different denominators.
5. For the expanded inventory, run `24_expanded_fire_events/rebuild_events.py`. Fig. 2 consumes its `outputs/sampled_events.parquet`. The validation and annual weather scripts in that directory support the separate expansion check and do not replace the formal v19 projections.

## Figure provenance

| v19 exhibit | Source or entry point |
| --- | --- |
| Fig. 1 | Final layout is an edited artwork embedded in v19. `v10_work/maps_and_diagrams.py` and `draw_v15_geography.py` preserve the earlier programmatic workflow diagram, not the exact edited artwork. |
| Fig. 2 | `Figure 2 expanded fire events.py`, using the expanded inventory and the formal common-forest grid as base. |
| Figs. 3, 5, 7 | `draw_v18_statistics.R`, using `grid_climate.csv`, `v14_regional_npp.csv` and `rri_final_comparison.csv` in `deliverables_v10/source_data/`. |
| Fig. 4 | `v13_diagnostics.py` for event geography, `draw_v15_geography.py` for fire locations, `draw_v16_statistics.R` for the severity panel, and `draw_v16_maps.py` for assembly. The assembly entry point also renders older climate/NPP panels and therefore expects `v16_map_inputs.py` outputs. |
| Fig. 6 | Common-grid maps in `v10_work/maps_and_diagrams.py` (earlier `Figure 5.pdf`), regional chart in `draw_v15_statistics.R`, and assembly in `draw_v15_geography.py`. |
| Fig. 8 | `p6_shap.py` and `draw_v15_statistics.R`; select the `shap` chart. |
| Figs. A1–A2 | The trajectory and historical fire-detection split are in `v10_work/rri_statistics_figures.R` and `v10_work/maps_and_diagrams.py`. Earlier output filenames are `Figure 6` and `Figure 7`, respectively. |
| Figs. A3–A6 | `v17_map_inputs.py` and `draw_v17_supplement.py`. |

Example for the three final R statistical figures after placing the staged CSVs:

```bash
Rscript revision_2026/deliverables_v10/figures/draw_v18_statistics.R revision_2026/deliverables_v10/figures
```

For an aggregated consistency check, the published area-weighted historical RRI is 97.92% and the six future values range from 98.20% to 98.58%. The share of the common forest area with a negative paired change ranges from 46.5% to 49.8%. These reference values apply to the fixed-grid analysis.


## Archived product comparisons

The independent 2014–2017 MOD17–Copernicus NPP comparison uses `history/revision_work/npp_validation/gee_uniform_grid_MOD17_NPP_2014_2017.js` in the Earth Engine Code Editor. Set its boundary asset to the authorized study boundary. Export the named CSV, then run `validate_uniform_gee_mod17_against_copernicus.py` after obtaining the corresponding Copernicus annual NPP grids. The archived `download_copernicus_npp_api.py` records how those grids were obtained. Current authentication and service compatibility require the provider's supported interface.

For the versioned tower GPP comparison, `history/revision_work/gpp_validation/gee_extract_mod17_gpp_for_downloaded_sites.js` exports the MOD17 time series for the listed flux sites. Supply the licensed annual tower series and the Earth Engine export to `validate_mod17_against_tower_gpp.py` using its `--tower` and `--mod17` options. This is a GPP comparison. Use the published dataset versions and access terms for the original NPP and flux observations.

