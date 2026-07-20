# Output Provenance

Generated products used by `Research_paper/paper.tex`.

## Tables

CSV tables are grouped under `outputs/tables/` by analysis stage. The full table-by-table provenance is in `outputs/tables/README.md`.

- `tables/ingest/` - parsed IGRA/AERONET products from `scripts/analysis/process_near_space.py`.
- `tables/validation/` - ERA5/MERRA-2/CALIOP validation, robustness, change-analysis, CALIOP vertical-regime, CALIOP Level 2 curtain, latent-regime, event-ensemble and PM prediction-validation products from `scripts/analysis/validation_analysis.py`, `scripts/analysis/regime_change_analysis.py`, `scripts/analysis/vertical_regime_diagnostics.py`, `scripts/analysis/caliop_l2_daily_curtain_analysis.py`, `scripts/analysis/latent_regime_model.py`, `scripts/analysis/event_ensemble_diagnostics.py`, `scripts/analysis/pm_prediction_validation.py` plus first-pass seasonal summaries from `scripts/analysis/atmospheric_analysis.py`.
- `tables/regimes/` - aerosol-regime products from `scripts/analysis/aerosol_regime_analysis.py` and first-pass atmospheric summaries.
- `tables/impacts/` - OpenAQ, GHSL population-weighted PM, World Bank mortality scenarios, GBD-or-WHO/GEMM epidemiology diagnostics, MERRA-2 deposition, MODIS snow/albedo, pixel snow-darkening, CERES flux, vertical-profile heating sensitivity, snow-impurity emulator and completed libRadtran/SNICAR radiative-transfer products.
- `tables/trajectories/` - ERA5 trajectory, READY/HYSPLIT case-study trajectories, source-attribution target-month, proxy footprint, perturbation-ensemble residence and full HYSPLIT/FLEXPART/CTM manifest/status products.

## Charts

| Figure | Created by | Comes from |
|---|---|---|
| `stability_line.png` | `scripts/figures/make_validation_figures.py` | `tables/validation/reanalysis_validation_monthly.csv` |
| `era5_igra_stability_validation.png` | `scripts/figures/make_validation_figures.py` | IGRA and ERA5 stability columns |
| `aeronet_size_modes_timeseries.png` | `scripts/figures/make_validation_figures.py` | AERONET fine/coarse AOD columns |
| `merra2_aeronet_aerosol_validation.png` | `scripts/figures/make_validation_figures.py` | AERONET and MERRA-2 aerosol columns |
| `validation_correlation_panel.png` | `scripts/figures/make_validation_figures.py` | `tables/validation/reanalysis_validation_correlations.csv` |
| `caliop_lidar_typing_timeseries.png` | `scripts/figures/make_validation_figures.py` | CALIOP aerosol-type columns |
| `aerosol_regime_matrix.png` | `scripts/analysis/aerosol_regime_analysis.py` | `tables/regimes/aerosol_regime_monthly.csv` |
| `aerosol_regime_frequency.png` | `scripts/analysis/aerosol_regime_analysis.py` | `tables/regimes/aerosol_regime_monthly.csv` |
| `regime_change_analysis.png` and `.pdf` | `scripts/analysis/regime_change_analysis.py` | `tables/validation/regime_change_annual_summary.csv`, `tables/validation/regime_change_trends.csv`, robustness CSVs |
| `caliop_vertical_regime_diagnostics.png` and `.pdf` | `scripts/analysis/vertical_regime_diagnostics.py` | `tables/validation/caliop_vertical_regime_monthly.csv`, vertical summary and stability-test CSVs |
| `latent_regime_model.png` and `.pdf` | `scripts/analysis/latent_regime_model.py` | latent-regime model-selection, monthly posterior, transition and crosstab CSVs |
| `pm_prediction_validation.png` and `.pdf` | `scripts/analysis/pm_prediction_validation.py` | year-blocked and city-held-out PM2.5 prediction score, prediction and calibration CSVs |
| `vertical_profile_radiative_sensitivity.png` and `.pdf` | `scripts/impacts/vertical_profile_radiative_sensitivity.py` | same-AOD MERRA-2-native versus CALIOP-constrained heating-placement sensitivity CSVs |
| `event_ensemble_diagnostics.png` and `.pdf` | `scripts/analysis/event_ensemble_diagnostics.py` | top-10 event ensemble, ERA5 residence and PM-response CSVs |
| `caliop_l2_daily_curtain_analysis.png` and `.pdf` | `scripts/analysis/caliop_l2_daily_curtain_analysis.py` | CALIOP Level 2 daily-curtain smoke-test summary CSVs |
| `openaq_pm25_regime_anomalies.png` | `scripts/download/download_openaq_pm.py` | `tables/impacts/openaq_pm25_regime_summary.csv` |
| `openaq_pm25_exposure_screening.png` and `.pdf` | `scripts/impacts/openaq_exposure_screening.py` | `tables/impacts/openaq_pm25_exposure_regime_totals.csv` |
| `population_weighted_pm25_health_screening.png` and `.pdf` | `scripts/impacts/population_health_screening.py` | `tables/impacts/population_weighted_pm25_regime_summary.csv` |
| `merra2_deposition_by_regime.png` | `scripts/impacts/deposition_regime_analysis.py` | `tables/impacts/merra2_deposition_regime_summary.csv` |
| `modis_snow_albedo_regime_anomalies.png` | `scripts/impacts/modis_snow_albedo_analysis.py` | `tables/impacts/modis_snow_albedo_regime_summary.csv` |
| `pixel_snow_darkening_screening.png` and `.pdf` | `scripts/impacts/pixel_snow_darkening_screening.py` | `tables/impacts/pixel_snow_darkening_summary.csv` |
| `ceres_flux_anomalies_by_regime.png` | `scripts/impacts/ceres_regime_analysis.py` | `tables/impacts/ceres_flux_regime_summary.csv` |
| `radiative_closure_screening.png` and `.pdf` | `scripts/impacts/radiative_closure_screening.py` | `tables/impacts/radiative_closure_regime_summary.csv` |
| `epidemiological_attribution_by_regime.png` and `.pdf` | `scripts/impacts/epidemiological_attribution.py` | `tables/impacts/epidemiological_attribution_regime_summary.csv` |
| `snow_impurity_radiative_transfer.png` and `.pdf` | `scripts/impacts/snow_impurity_radiative_transfer.py` | `tables/impacts/snow_impurity_radiative_transfer_regime_summary.csv` |
| `era5_back_trajectories_2019_11.png` | `scripts/trajectories/trajectory_validation.py` | `tables/trajectories/trajectory_2019_11.csv` |
| `hysplit_ready_2019_11.png` | `scripts/trajectories/hysplit_ready_validation.py` | `Data/hysplit/2019_11_case/198725_trj001.gif` |
| `hysplit_ready_2022_05_top_dust.png` | `scripts/trajectories/hysplit_ready_validation.py` | `Data/hysplit/2022_05_top_dust/199489_trj001.gif` |
| `era5_target_month_source_footprints.png` and `.pdf` | `scripts/trajectories/era5_target_month_footprints.py` | `tables/trajectories/era5_target_month_footprints.csv` |
| `era5_ensemble_source_attribution.png` and `.pdf` | `scripts/trajectories/era5_ensemble_source_attribution.py` | `tables/trajectories/era5_ensemble_source_summary.csv` |
| `era5_full_period_residence_climatology.png` and `.pdf` | `scripts/trajectories/era5_full_period_residence_climatology.py` | `tables/trajectories/era5_full_period_residence_summary.csv` |
| `aeronet_stacked.png`, `stability_scatter.png` | legacy local figures | Retained for comparison; not regenerated by the current manuscript pipeline |

## HYSPLIT HTML Artifacts

`outputs/hysplit/` contains saved NOAA READY/HYSPLIT form and result pages from the web workflow. Parsed trajectory artifacts live under `Data/hysplit/`; regenerated endpoint tables live under `outputs/tables/trajectories/`.

## Main Regeneration Commands

```powershell
py -3 -X utf8 scripts/analysis/process_near_space.py
py -3 -X utf8 scripts/analysis/atmospheric_analysis.py
py -3 -X utf8 scripts/analysis/validation_analysis.py
py -3 -X utf8 scripts/analysis/aerosol_regime_analysis.py
py -3 -X utf8 scripts/analysis/regime_change_analysis.py
py -3 -X utf8 scripts/analysis/vertical_regime_diagnostics.py
py -3 -X utf8 scripts/analysis/latent_regime_model.py
py -3 -X utf8 scripts/analysis/pm_prediction_validation.py
py -3 -X utf8 scripts/impacts/vertical_profile_radiative_sensitivity.py
py -3 -X utf8 scripts/analysis/event_ensemble_diagnostics.py
py -3 -X utf8 scripts/download/download_openaq_pm.py
py -3 -X utf8 scripts/impacts/openaq_exposure_screening.py
py -3 -X utf8 scripts/impacts/population_health_screening.py
py -3 -X utf8 scripts/impacts/epidemiological_attribution.py
py -3 -X utf8 scripts/impacts/deposition_regime_analysis.py
py -3 -X utf8 scripts/impacts/modis_snow_albedo_analysis.py
py -3 -X utf8 scripts/impacts/pixel_snow_darkening_screening.py
py -3 -X utf8 scripts/impacts/ceres_regime_analysis.py
py -3 -X utf8 scripts/impacts/radiative_closure_screening.py
py -3 -X utf8 scripts/impacts/snow_impurity_radiative_transfer.py
py -3 -X utf8 scripts/trajectories/trajectory_validation.py
py -3 -X utf8 scripts/trajectories/hysplit_ready_validation.py
py -3 -X utf8 scripts/trajectories/select_source_attribution_targets.py
py -3 -X utf8 scripts/trajectories/era5_target_month_footprints.py
py -3 -X utf8 scripts/trajectories/era5_ensemble_source_attribution.py
py -3 -X utf8 scripts/trajectories/era5_full_period_residence_climatology.py
py -3 -X utf8 scripts/download/download_cams_eac4_dust_profiles.py
py -3 -X utf8 scripts/analysis/cams_vertical_bias_analysis.py
py -3.12 -X utf8 scripts/download/download_caliop_l2_daily_curtains.py
py -3 -X utf8 scripts/analysis/caliop_l2_daily_curtain_analysis.py
py -3 -X utf8 scripts/download/download_who_mortality_epidemiology_inputs.py
py -3 -X utf8 scripts/download/prepare_ihme_gbd_epidemiology_inputs.py
py -3 -X utf8 scripts/impacts/full_epidemiological_attribution.py
py -3 -X utf8 scripts/impacts/full_snow_radiative_transfer.py
py -3 -X utf8 scripts/download/download_hysplit_gdas1_met.py
py -3 -X utf8 scripts/trajectories/full_source_attribution_pipeline.py
py -3 -X utf8 scripts/figures/make_validation_figures.py
```
