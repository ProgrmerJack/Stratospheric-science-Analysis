# Script Provenance

Run scripts from the repository root with the project environment (`.venv/bin/python <script>`); the CALIOP HDF4 extractors need `pyhdf`. Earth Engine scripts use Google application-default credentials; NASA downloads read the Earthdata token from `.env`. Every revised analysis writes a `*.run.json` record (inputs with SHA-256, package versions, seed, command) next to its outputs. Tests: `.venv/bin/python -m pytest tests`. Paths below show the source inputs and products each script owns.

## Download And Source Extraction

| Script | Main inputs | Creates or updates |
|---|---|---|
| `download/download_igra_regional_stations.py` | NOAA IGRA station IDs in the script (nine index candidates plus the other in-domain stations with post-2010 records, for the extended-network sensitivity); sounding-derived parameters for the index candidates. NCEI limits each connection to about 30 KB/s, so files are fetched as parallel byte ranges (`IGRA_SEGMENT_WORKERS`, default 24) and checked against `Content-Length` and the zip CRC | `Data/igra/stations/*-data.txt`, `Data/igra/derived/*-drvd.txt` and their zips |
| `download/download_validation_datasets.py` | ECMWF/CDS ERA5 API | `Data/era5/era5_central_asia_monthly_pressure_2010_2025.nc`, `Data/era5/era5_central_asia_monthly_single_2010_2025.nc`, `Data/era5/era5_event_winds_2019_11.nc` |
| `download/download_merra2_aerosol.py` | NASA CMR and GES DISC `M2TMNXAER_5.12.4` | `Data/merra2/aerosol/merra2_aerosol_monthly_2010_2025.csv`, status CSV |
| `download/download_merra2_3d_dust_profiles.py` | Google Earth Engine `NASA/GSFC/MERRA/aer_nv/2` (`M2I3NVAER_5.12.4`) 3-hourly 72-layer `DU001`--`DU005`, `DELP`, `AIRDENS`; MERRA-2 constants `PHIS` (GES DISC, `Data/merra2/constants/`); ERA5 monthly BLH | Per-cell monthly layer burden/thickness `Data/merra2/vertical/native_cells/*.npz` (git-ignored), terrain-resolved regional metrics `Data/merra2/vertical/merra2_3d_dust_profiles_monthly.csv` (+ `.run.json`) and status CSV |
| `download/download_cams_eac4_dust_profiles.py` | Copernicus ADS/CDS CAMS EAC4 monthly pressure-level dust aerosol mixing ratios | `Data/cams/eac4/cams_eac4_dust_profiles_monthly.csv`, layer-profile CSV and status CSV when ADS policies are accepted |
| `download/download_merra2_deposition.py` | NASA CMR and GES DISC `M2TMNXADG_5.12.4` | `Data/merra2/deposition/merra2_deposition_monthly_2010_2025.csv`, status CSV |
| `download/download_caliop_aerosol_typing.py` | NASA CMR and ASDC CALIOP Level 3 HDF4 files; configurable with `CALIOP_PRODUCT_VERSION`, `CALIOP_START_MONTH`, `CALIOP_END_MONTH`, `CALIOP_WORKERS` | CALIOP granule/monthly/status CSVs in `Data/caliop/`, including legacy V4.20 and full-mission V5.00 outputs |
| `download/download_aeronet_daily_sda.py` | Public AERONET web service (`print_web_data_v3`, SDA Level 2.0 daily averages, Dushanbe) | `Data/aeronet/SDA/daily/Dushanbe_sda20_daily_20100701_20221231.txt` and `.csv` |
| `download/download_misr_monthly_aerosol.py` | NASA CMR and ASDC `MIL3MAEN` V004 monthly netCDF (F15_0032 series, July 2010 to September 2022; Earthdata token) | Domain subset `Data/misr/misr_mil3maen_domain_2010_2022.nc` and manifest `Data/misr/misr_mil3maen_granules.csv` (global files not kept) |
| `download/download_cats_l2o_layers.py` | NASA CMR and ASDC `CATS-ISS_L2O_{N,D}-M7.2-V3-01_05kmLay` HDF5 files crossing the domain (Earthdata token; `CATS_WORKERS`) | Raw granules in git-ignored `Data/cats/raw/`; manifest `Data/cats/cats_l2o_05kmlay_granules.csv` |
| `download/download_caliop_l2_daily_curtains.py` | NASA CMR and ASDC `CAL_LID_L2_05kmAPro-Standard-V5-00` HDF4 files; run with `py -3.12` | `Data/caliop/l2/caliop_l2_curtain_profiles_daily.csv`, bin CSV and status CSV |
| `download/download_openaq_pm.py` | OpenAQ v3 monthly sensor API, `.env` OpenAQ key, `outputs/tables/regimes/aerosol_regime_monthly.csv` | `Data/openaq/openaq_pm25_monthly.csv`, `outputs/tables/impacts/openaq_pm25_*`, `outputs/charts/openaq_pm25_regime_anomalies.png`; with `--locations`, `Data/openaq/openaq_sensor_locations.csv` |
| `download/download_who_mortality_epidemiology_inputs.py` | WHO Mortality Database ICD-10 and population archives plus OpenAQ annual exposure coverage | `Data/health/who_mortality/`, `Data/health/cause_specific_mortality_age.csv`, `Data/health/gemm_parameters.csv` and status CSV |
| `download/prepare_ihme_gbd_epidemiology_inputs.py` | Official IHME GBD Results Tool CSV exports in `Data/health/gbd/exports/` or `IHME_GBD_EXPORTS` | `Data/health/gbd/cause_specific_mortality_age.csv`, `Data/health/gbd/gemm_parameters.csv` and status CSV when official exports are present |
| `download/download_hysplit_gdas1_met.py` | NOAA public HYSPLIT GDAS1 S3 archive and `full_source_attribution_manifest.csv` | `Data/hysplit/met/gdas1/gdas1_required_files.csv`, optional GDAS1 downloads and download-status CSV |

## Analysis And Validation

| Script | Main inputs | Creates or updates |
|---|---|---|
| `analysis/process_near_space.py` | `Data/igra/metadata/igra2-station-list_2026-09-22.txt` (station inventory and extended network; the archived `igra2-station-list.txt` supplies only elevations the current list leaves blank), `Data/igra/stations/*-data.txt`, paired AERONET AOD/SDA files, `Data/aeronet/SDA_Level20_Monthly_V3.tar.gz` | `outputs/tables/ingest/igra_*` (including `igra_extended_*`, the radiosonde mixed-layer series `igra_mixed_layer_monthly.csv` and its station screening `igra_mixed_layer_screening.csv`), Dushanbe AERONET monthly metrics, AERONET site/regional coverage tables, `aeronet_network_survey.csv`, `near_space_monthly_combo.csv` |
| `analysis/atmospheric_analysis.py` | `outputs/tables/ingest/near_space_monthly_combo.csv`, IGRA/AERONET ingest tables | `outputs/tables/validation/correlation_analysis.csv`, `seasonal_comparative_analysis.csv`, and regime-support summaries under `outputs/tables/regimes/` |
| `analysis/validation_analysis.py` | `outputs/tables/ingest/near_space_monthly_combo.csv`, ERA5, MERRA-2 aerosol, CALIOP monthly typing, extended IGRA index | `outputs/tables/validation/reanalysis_validation_monthly.csv`, validation correlations, deseasonalized tests, within-season tests (raw and calendar-month anomaly), partial regressions, lag tests, layer sensitivity, `stability_spatial_coherence.csv`, `stability_network_sensitivity.csv` |
| `analysis/aerosol_regime_analysis.py` | `outputs/tables/validation/reanalysis_validation_monthly.csv` | `outputs/tables/regimes/aerosol_regime_monthly.csv`, summary/threshold CSVs, configurable sensitivity classifications, `outputs/charts/aerosol_regime_matrix.*`, `aerosol_regime_frequency.png` |
| `analysis/regime_change_analysis.py` | `outputs/tables/regimes/aerosol_regime_monthly.csv`, `outputs/tables/ingest/igra_station_monthly_metrics.csv`, `outputs/tables/validation/reanalysis_validation_monthly.csv` | Trend/changepoint CSVs, trend robustness CSVs, classifier sensitivity CSVs and `outputs/charts/regime_change_analysis.*` |
| `analysis/vertical_regime_diagnostics.py` | `outputs/tables/regimes/aerosol_regime_monthly.csv`, terrain-resolved MERRA-2 3D table, MERRA-2 deposition table | CALIOP vertical occurrence diagnostics, BLH reference variants, CALIOP--MERRA-2 comparisons on common AMSL bins, anomaly regressions, `vertical_season_regime_information.csv`, `seasonal_process_climatology.csv`, `seasonal_process_anomaly_correlations.csv` and `outputs/charts/caliop_vertical_regime_diagnostics.*`; `--figure-only` redraws the chart from the saved tables without recomputing them |
| `analysis/cams_vertical_bias_analysis.py` | `Data/cams/eac4/cams_eac4_dust_profiles_monthly.csv` and CALIOP vertical-regime monthly table | CAMS--CALIOP vertical-bias CSVs or status CSV when CAMS data are unavailable |
| `analysis/caliop_l2_daily_curtain_analysis.py` | `Data/caliop/l2/caliop_l2_curtain_profiles_daily.csv`, regime table and event-ensemble table | CALIOP Level 2 daily/monthly/regime summary CSVs and `outputs/charts/caliop_l2_daily_curtain_analysis.*` |
| `analysis/latent_regime_model.py` | `outputs/tables/regimes/aerosol_regime_monthly.csv` | Gaussian-mixture anomaly-regime model selection, centroids, posteriors, transition matrix, hand-classifier crosstab, occupancy trends, levels-versus-anomaly GMM comparison with bootstrap stability and `outputs/charts/latent_regime_model.*` |
| `analysis/pm_prediction_validation.py` | OpenAQ city-month exposure table, regime table, CALIOP vertical diagnostics and latent-regime posteriors | Year-blocked and city-held-out PM2.5 scores for four nested models, `pm_prediction_rmse_decomposition.csv`, coefficients, calibration table and `outputs/charts/pm_prediction_validation.*` |
| `analysis/radiosonde_trend_homogeneity.py` | IGRA station-month tables (index and extended), ERA5 monthly pressure levels, IGRA station list of 2026-09-22 | `radiosonde_trend_homogeneity.csv` (panels, exact wild-cluster bootstrap, ERA5 and break-adjusted panels), `radiosonde_era5_discontinuity*.csv` |
| `analysis/extended_network_full_rerun.py` | Committed scripts and outputs (copied to a temporary directory; `Data/` linked read-only) | Reruns every stability-dependent analysis with `IGRA_INDEX_NETWORK=extended` (all 14 valid in-domain stations) and writes `extended_network_full_rerun.csv` comparing it with the primary index; committed outputs are not modified |
| `analysis/daily_and_extreme_stability_tests.py` | Daily AERONET SDA, IGRA index-station soundings (exact standard levels), joined validation table (plan fixed in the module docstring) | `daily_stability_fine_fraction.csv`, `daily_and_extreme_stability_tests.csv` (+ `.run.json`) (SI Table S31) |
| `analysis/misr_western_basin_replication.py` | MISR domain subset, IGRA regional index, ERA5 monthly pressure levels, joined validation table (plan fixed in the module docstring) | `misr_western_basin_monthly.csv`, `misr_western_basin_replication.csv` (+ `.run.json`) (SI Table S30) |
| `analysis/cats_vertical_replication.py` | `Data/cats/raw/` granules, regime table, CALIOP vertical monthly table (analysis plan fixed in the module docstring) | `cats_vertical_monthly.csv`, `cats_vertical_replication.csv` (+ `.run.json`) and `cats_vertical_granule_log.csv` (SI Table S29) |
| `analysis/caliop_merra2_overlap_null_benchmark.py` | CALIOP vertical monthly table with terrain-resolved MERRA-2 bin fractions | `caliop_merra2_overlap_null_benchmark.csv` (overlap against a same-calendar-month null; SI Table S14) |
| `analysis/event_withheld_outcome_significance.py` | CALIOP vertical monthly table and event-ensemble months | `event_withheld_outcome_significance.csv` with all-month and within-calendar-month permutation nulls |
| `analysis/event_ensemble_diagnostics.py` | CALIOP vertical diagnostics, OpenAQ PM2.5 regime table, profile-heating sensitivity table, full-period ERA5 residence points and available HYSPLIT case summaries | Top-10 elevated-dust, near-surface-stagnation and mixed dust-pollution event ensemble CSVs and `outputs/charts/event_ensemble_diagnostics.*` |

## Earth-System Impact Layers

| Script | Main inputs | Creates or updates |
|---|---|---|
| `impacts/deposition_regime_analysis.py` | `Data/merra2/deposition/merra2_deposition_monthly_2010_2025.csv`, regime table | MERRA-2 deposition regime CSVs and `outputs/charts/merra2_deposition_by_regime.png` |
| `impacts/openaq_exposure_screening.py` | `outputs/tables/impacts/openaq_pm25_regime_monthly.csv` | OpenAQ exposure-screening CSVs and `outputs/charts/openaq_pm25_exposure_screening.*` |
| `impacts/population_health_screening.py` | `openaq_pm25_exposure_city_monthly.csv`; GHSL P2023A population grid via Earth Engine or cached `Data/population/ghsl_city_buffer_population_2025.csv` | Population-weighted PM2.5 city/regime CSVs and `outputs/charts/population_weighted_pm25_health_screening.*` |
| `impacts/epidemiological_attribution.py` | OpenAQ exposure city-months, GHSL population buffers, World Bank `SP.DYN.CDRT.IN` crude death rates | City-month and regime attributable-mortality scenario CSVs, `Data/health/world_bank_crude_death_rate_latest.csv`, and `outputs/charts/epidemiological_attribution_by_regime.*` |
| `impacts/full_epidemiological_attribution.py` | Annual OpenAQ city exposure; official `Data/health/gbd/` inputs when present, otherwise WHO/GEMM proxy inputs | GBD/IHME attribution CSVs when official inputs are present; otherwise bounded WHO/GEMM adult registered-mortality proxy CSVs |
| `impacts/modis_snow_albedo_analysis.py` | Earth Engine MODIS products or cached `Data/modis/modis_snow_albedo_monthly_2000_2025.csv`, deposition/regime tables | MODIS regime/lag CSVs and `outputs/charts/modis_snow_albedo_regime_anomalies.png` |
| `impacts/pixel_snow_darkening_screening.py` | Top coarse-dust target months, Earth Engine MODIS products, MERRA-2 deposition and MODIS regime tables | Pixel-level top-dust snow-albedo anomaly CSVs and `outputs/charts/pixel_snow_darkening_screening.*` |
| `impacts/ceres_regime_analysis.py` | `Data/ceres/CERES_EBAF_Edition4.2.1_200003-202512.nc`, regime table | `Data/ceres/ceres_flux_monthly_2010_2025.csv`, CERES regime CSVs, `outputs/charts/ceres_flux_anomalies_by_regime.png` |
| `impacts/radiative_closure_screening.py` | MODIS regime table and CERES regime table | First-order MODIS-CERES closure CSVs and `outputs/charts/radiative_closure_screening.*` |
| `impacts/vertical_profile_radiative_sensitivity.py` | CALIOP/MERRA-2 vertical diagnostics and CERES clear-sky surface shortwave fluxes | Same-AOD MERRA-2-native versus CALIOP-constrained heating-placement diagnostic CSVs and `outputs/charts/vertical_profile_radiative_sensitivity.*` |
| `impacts/snow_impurity_radiative_transfer.py` | `radiative_closure_monthly.csv` and `pixel_snow_darkening_summary.csv` | Observation-constrained snow-impurity forcing-emulator CSVs and `outputs/charts/snow_impurity_radiative_transfer.*` |
| `impacts/full_snow_radiative_transfer.py` | Profile-heating and snow-emulator tables plus local `uvspec`, BioSNICAR and official SNICAR-ADv4 runtime assets | Representative libRadtran decks, BioSNICAR and official SNICAR-ADv4 outputs, manifest/results/status CSVs |

## Trajectories And Source-Attribution Planning

| Script | Main inputs | Creates or updates |
|---|---|---|
| `trajectories/trajectory_validation.py` | `Data/era5/era5_event_winds_2019_11.nc`, station inventory | ERA5 trajectory CSVs and `outputs/charts/era5_back_trajectories_2019_11.png` |
| `trajectories/hysplit_ready_validation.py` | `Data/hysplit/*/tdump.*.txt`, `Data/hysplit/*/*_trj001.gif` | HYSPLIT endpoint/summary CSVs and HYSPLIT PNG panels |
| `trajectories/select_source_attribution_targets.py` | Regime, validation, deposition and OpenAQ impact tables | `outputs/tables/trajectories/source_attribution_target_months.csv`, `source_attribution_target_summary.csv` |
| `trajectories/era5_target_month_footprints.py` | `outputs/tables/trajectories/source_attribution_target_months.csv`, `Data/era5/era5_central_asia_monthly_pressure_2010_2025.nc` | ERA5 monthly-mean proxy footprint CSVs and `outputs/charts/era5_target_month_source_footprints.*` |
| `trajectories/era5_ensemble_source_attribution.py` | Ranked target months and ERA5 monthly pressure-level winds | ERA5 perturbation-ensemble residence CSVs and `outputs/charts/era5_ensemble_source_attribution.*` |
| `trajectories/era5_full_period_residence_climatology.py` | All classified months in `aerosol_regime_monthly.csv` and ERA5 monthly pressure-level winds | Full-period ERA5 perturbation-residence climatology CSVs and `outputs/charts/era5_full_period_residence_climatology.*` |
| `trajectories/full_source_attribution_pipeline.py` | Event-ensemble table, local FLEXPART runtime, flex_extract source, HYSPLIT executable/met status and optional CTM run directory | Full source-attribution simulation manifest and status CSVs; HYSPLIT `tdump` outputs only when local HYSPLIT is configured |

## Figures

| Script | Main inputs | Creates or updates |
|---|---|---|
| `figures/make_validation_figures.py` | `outputs/tables/validation/reanalysis_validation_monthly.csv`, correlation table | Stability (`stability_line.*`), AERONET, validation-correlation and CALIOP PNG panels in `outputs/charts/` |
| `figures/make_location_map.py` | IGRA station list of 2026-09-22, AERONET coverage table, `Data/openaq/openaq_sensor_locations.csv`, MERRA-2 `PHIS`, Natural Earth 1:50m countries and lakes (`Data/naturalearth/`) | `outputs/charts/study_location_map.*` |
| `figures/make_source_data.py` | The tables and figure-script helpers behind every main and supplementary figure (HYSPLIT `tdump` files for Fig. 5a--c) | `outputs/source_data/Source_Data.xlsx`, one sheet per figure panel, with self-checks of the sample sizes stated in the legends |

## Archiving

| Script | Main inputs | Creates or updates |
|---|---|---|
| `zenodo_new_version.py` | `ZENODO_API_TOKEN` and `ZENODO_API_URL` in `.env`; committed `scripts/`; `outputs/` | `scripts.zip` and `outputs.zip`, then a new-version draft of the Zenodo record with the same-named files replaced (checksums verified), its version label, and publication; see the docstring for the step order |
