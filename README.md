# Central Asian aerosol regimes from open archives

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17792122.svg)](https://doi.org/10.5281/zenodo.17792122)

This repository builds a station-screened Central Asian aerosol--meteorology analysis from public archives. The current manuscript pairs NOAA IGRA radiosondes, NASA AERONET Dushanbe retrievals with an Issyk-Kul site sensitivity, ERA5 meteorology, MERRA-2 aerosol/deposition/3D dust-profile diagnostics, CALIOP lidar aerosol typing, OpenAQ PM2.5, GHSL population, World Bank mortality baselines, MODIS snow/albedo, CERES fluxes, bounded attribution screens and trajectory checks.

Full-model entry points are also present for CAMS EAC4 3D dust, CALIOP Level 2 daily curtains, age/cause epidemiology, libRadtran/SNICAR radiative transfer and HYSPLIT/FLEXPART/CTM source attribution. CAMS, libRadtran, BioSNICAR and official SNICAR-ADv4 run locally. The NOAA HYSPLIT source-attribution ensemble is complete: HYSPLIT v5.4.2 is installed under `Data/runtime/hysplit/`, the 2430-member back-trajectory ensemble was run from the public ~50 GB GDAS1 archive (not retained in the repository -- download separately, see the exclusion note below) and aggregated into regime source-residence footprints (`scripts/trajectories/hysplit_ensemble_source_attribution.py`, `outputs/charts/hysplit_source_attribution.png`). The FLEXPART preprocessing chain is fully built locally (FFTW, a minimal `libemosR64`, and the `calc_etadot` binary) with validated backward-dispersion run directories; the remaining step for full dispersion is the flex_extract ERA5 model-level retrieval and conversion. The official IHME GBD 2023 age/cause mortality baseline is built (`Data/health/gbd/cause_specific_mortality_age.csv`). A GEOS-Chem Classic 14.7.1 fullchem 4x5 MERRA-2 simulation runs locally as an independent chemical-transport dust comparator.

## Repository map

- `scripts/` - download, analysis and figure-generation scripts.
- `Data/` - raw and cached source datasets, grouped by provider/product.
- `outputs/` - regenerated `tables/`, publication `charts/` and HYSPLIT run artifacts.
- `manuscript_bundle/` - revised manuscript, Supplementary Information, response to reviewers, marked-up versions and figures (`Research_paper/` is an untracked local working copy).
- `archive/` - superseded planning notes, assessments and drafts (not part of the current manuscript).

## Large files excluded from the Zenodo archive

The Zenodo deposit (DOI [10.5281/zenodo.17792122](https://doi.org/10.5281/zenodo.17792122)) contains all processed research data (`Data/` except `Data/runtime/`), the `outputs/` and the `scripts/`. Three categories are **deliberately excluded because they are large, re-downloadable third-party resources rather than research data, and must be obtained separately to reproduce the model steps**:

- **`Data/runtime/`** - reproducible software environments (libRadtran, SNICAR/BioSNICAR, HYSPLIT binaries, Node modules, compiled toolchains). Rebuild these locally following the install steps in the repository; they are not needed to inspect the data or outputs.
- **CATS-ISS Level 2 layer granules (~66 GB)** - the 7665 public NASA ASDC HDF5 files behind the CATS independent-lidar check. `scripts/download/download_cats_l2o_layers.py` fetches them into the git-ignored `Data/cats/raw/` with a NASA Earthdata token; their manifest (`Data/cats/cats_l2o_05kmlay_granules.csv`) is retained.
- **NOAA GDAS1 meteorology (~50 GB)** - the public 1-degree GDAS1 archive that drives the HYSPLIT back-trajectory ensemble. Download it from NOAA ARL (READY/ARL FTP) into `Data/hysplit/met/gdas1/`; the small manifest/status files are retained in the repository and the Zenodo archive (they list the 81 weekly files of the earlier event set; `download_hysplit_gdas1_met.py` rewrites them for the 84 files the current manifest needs).

## Core result

The stability index uses the six of nine pre-selected IGRA candidates that report both the 925 and 700 hPa levels (matched on the exact standard pressures); an exhaustive index from all 14 valid in-domain stations is a sensitivity, and rerunning every stability-dependent statistical analysis with it reclassifies one of the 184 months (December 2021) (`outputs/tables/validation/extended_network_full_rerun.csv`). Raw regional stability correlates with the Dushanbe AERONET fine-mode fraction (`r = 0.810`, `n = 121`), but no robust, statistically significant month-to-month relationship is detected after calendar-month deseasonalization (`r = -0.141`, AR(1)-adjusted `p = 0.156`; year-block 95% CI -0.330 to 0.051). The raw SON association (`r = 0.796`) is the September-to-November progression and vanishes after removing calendar-month means (`r = -0.003`).

CALIOP dust occurrence and terrain-resolved MERRA-2 dust mass both lie higher in coarse dust-transport than in fine-mode stagnation months (CALIOP vertical-centroid altitude 2.25 versus 1.69 km; MERRA-2 3.23 versus 2.43 km above sea level), but calendar month alone explains 72-92% of the monthly centroid variance and the regime label adds at most a small in-sample increment and no demonstrated out-of-sample information. Above-boundary-layer fractions depend on the boundary-layer reference and are circular, and are not interpreted. Out-of-city PM2.5 prediction improves by 6.9% over aerosol columns alone, of which 6.0 points come from meteorology; vertical and regime predictors add no demonstrated skill. HYSPLIT and GEOS-Chem passive tracers connect Dushanbe mainly to the two north-western arid basins (97.3% of GEOS-Chem uniform-flux connectivity, 99.9% of native-emission-weighted arrival over the four source boxes), but single-basin shares depend on emission weighting and grid assignment. The radiosonde stability decline (`-0.79 K decade^-1`) has no ERA5 counterpart at the same station-months and is reported only descriptively.

## Data inventory

- `Data/igra/metadata/igra2-station-list_2026-09-22.txt` - current IGRA v2.2 station list used for the inventory and extended network (`igra2-station-list.txt` is the archived list, used only for elevations the current list omits).
- `Data/igra/derived/*-drvd.txt` - IGRA2 sounding-derived parameters for the index candidates (parcel-method mixed-layer height).
- `Data/igra/stations/*-data.txt` - downloaded regional IGRA period-of-record station files.
- `Data/aeronet/AOD/...Dushanbe.lev20`, `...Issyk-Kul.lev20`, `...Kashi.lev20` - locally extracted AERONET Level 2.0 monthly aerosol optical depth.
- `Data/aeronet/SDA/...Dushanbe.ONEILL_lev20`, `...Issyk-Kul.ONEILL_lev20`, `...Kashi.ONEILL_lev20` - AERONET fine/coarse spectral deconvolution; Kashi is catalogued but has only one valid 2010+ SDA month.
- `Data/era5/` - ERA5 monthly pressure/single-level products and November 2019 event winds.
- `Data/merra2/aerosol/merra2_aerosol_monthly_2010_2025.csv` - 190 monthly MERRA-2 aerosol records from 2010-01 to 2025-10.
- `Data/merra2/vertical/` - terrain-resolved MERRA-2 `M2I3NVAER` dust metrics for 2010-01 to 2023-06: per-cell monthly layer burden and thickness (`native_cells/*.npz`) and regional metrics above sea level and above ground (`merra2_3d_dust_profiles_monthly.csv`).
- `Data/merra2/constants/` - MERRA-2 surface geopotential (model terrain).
- `Data/openaq/openaq_sensor_locations.csv` - OpenAQ sensor coordinates for the location map.
- `Data/naturalearth/` - Natural Earth 1:50m country borders and lakes for the location map.
- `Data/merra2/deposition/` - MERRA-2 ADG deposition diagnostics extracted to monthly domain means.
- `Data/modis/` - MODIS snow/albedo monthly domain means from 2000-03 to 2025-10.
- `Data/ceres/` - CERES EBAF source NetCDF and extracted monthly domain means.
- `Data/health/world_bank_crude_death_rate_latest.csv` - latest non-null World Bank crude death rates used by the bounded mortality-attribution scenarios.
- `Data/hysplit/` - NOAA READY/HYSPLIT case-study artifacts for the November 2019 stagnation case and May 2022 top dust-deposition case.
- `Data/hysplit/met/gdas1/` - required-file manifest/status for NOAA public GDAS1 HYSPLIT meteorology; the current event-ensemble manifest needs 84 weekly files (50.3 GB); the committed manifest/status CSVs list the 81 files of the earlier event set, and `download_hysplit_gdas1_met.py` rewrites them from the current manifest.
- `Data/caliop/caliop_aerosol_typing_monthly_201001_202306_v500.csv` - 161 monthly CALIOP V5.00 aerosol-typing records from 322 processed day/night granules.
- `Data/caliop/l2/` - CALIOP Level 2 5 km aerosol profile daily-curtain smoke-test extraction and status tables.
- `Data/misr/misr_mil3maen_domain_2010_2022.nc` and `misr_mil3maen_granules.csv` - study-domain subset (30-55 N, 45-100 E) of the 147 MISR MIL3MAEN V004 monthly aerosol files, July 2010 to September 2022, with the granule manifest.
- `Data/cats/cats_l2o_05kmlay_granules.csv` - manifest (granule, URL, size, status) of the 7665 CATS-ISS L2O 5 km layer granules (Mode 7.2, V3-01, day and night, 25 March 2015 to 29 October 2017) crossing the domain.
- `Data/cams/eac4/` - CAMS EAC4 3D dust-profile NetCDF subsets, monthly extracted profiles and ADS status table for 2003-2025.
- `Data/health/who_mortality/`, `Data/health/cause_specific_mortality_age.csv` and `Data/health/gemm_parameters.csv` - WHO Mortality Database raw files and generated adult registered-mortality/GEMM inputs for the bounded full-pipeline epidemiology diagnostic.
- `Data/health/gbd/exports/` - place official IHME GBD Results Tool CSV exports here to replace the bounded WHO proxy.
- `Data/health/cause_specific_mortality_age_template.csv`, `Data/health/gemm_parameters_template.csv` - required schemas for replacing the bounded WHO proxy with a manuscript-grade age/cause mortality input.

## Reproducing the results

The full reproducible package is archived on Zenodo (concept DOI [10.5281/zenodo.17792122](https://doi.org/10.5281/zenodo.17792122), which always resolves to the latest version; version v10, [10.5281/zenodo.22938510](https://doi.org/10.5281/zenodo.22938510), accompanies the revised manuscript). To recreate the manuscript tables and figures:

1. **Download and unpack the archive.** From the Zenodo record, download `Data_*.zip`, `outputs.zip` and `scripts.zip` and extract them **into a single directory**; they reconstruct the `Data/`, `outputs/` and `scripts/` tree used here. `outputs/` holds the expected results for comparison — delete or ignore it to regenerate from scratch. (Equivalently, clone the GitHub repository.)
2. **Install Python and dependencies.** Python 3.10+ with `pip install -r requirements.txt`. The CALIOP Level 2 HDF4 extractor needs `pyhdf` (built against the HDF4 C library) and is run with Python 3.12 here.
3. **External inputs (only if re-downloading or running the heavy model steps).** The `Data/` archive contains every downloaded source product except the three large inputs below, so the `download_*` scripts are needed only to regenerate those steps. Three large inputs are deliberately excluded from the archive and are only needed to re-run the trajectory, CATS and radiative-transfer steps: the ~50 GB NOAA GDAS1 meteorology (download from NOAA ARL/READY into `Data/hysplit/met/gdas1/`), the ~66 GB CATS layer granules (`scripts/download/download_cats_l2o_layers.py` with a NASA Earthdata token; the committed CATS outputs can be inspected without them) and the software environments under `Data/runtime/` (libRadtran, SNICAR/BioSNICAR, HYSPLIT; rebuild locally). Re-downloading ERA5/CAMS or MERRA-2 3-D/MODIS additionally needs free CDS (`~/.cdsapirc`) and Google Earth Engine accounts.
4. **Run the analysis.** Execute the commands below from the repository root; each reads from `Data/` and writes regenerated tables and figures to `outputs/tables/` and `outputs/charts/`. This is the ordered command list of the Supplementary Information; `scripts/README.md` documents each script's inputs and outputs.

```bash
python scripts/download/download_igra_regional_stations.py
python scripts/analysis/process_near_space.py
python scripts/analysis/atmospheric_analysis.py
python scripts/analysis/validation_analysis.py
python scripts/analysis/aerosol_regime_analysis.py
python scripts/analysis/regime_change_analysis.py
python scripts/download/download_merra2_3d_dust_profiles.py          # needs NASA Earthdata or Google Earth Engine credentials
python scripts/analysis/vertical_regime_diagnostics.py
python scripts/analysis/latent_regime_model.py
python scripts/analysis/pm_prediction_validation.py
python scripts/impacts/vertical_profile_radiative_sensitivity.py
python scripts/analysis/event_ensemble_diagnostics.py
python scripts/download/download_openaq_pm.py
python scripts/download/download_openaq_pm.py --locations
python scripts/impacts/openaq_exposure_screening.py
python scripts/impacts/population_health_screening.py
python scripts/impacts/epidemiological_attribution.py
python scripts/download/download_merra2_deposition.py
python scripts/impacts/deposition_regime_analysis.py
python scripts/impacts/modis_snow_albedo_analysis.py
python scripts/impacts/pixel_snow_darkening_screening.py
python scripts/impacts/ceres_regime_analysis.py
python scripts/impacts/radiative_closure_screening.py
python scripts/impacts/snow_impurity_radiative_transfer.py
python scripts/trajectories/trajectory_validation.py
python scripts/trajectories/hysplit_ready_validation.py
python scripts/trajectories/select_source_attribution_targets.py
python scripts/trajectories/era5_target_month_footprints.py
python scripts/trajectories/era5_ensemble_source_attribution.py
python scripts/trajectories/era5_full_period_residence_climatology.py
python scripts/download/download_cams_eac4_dust_profiles.py
python scripts/analysis/cams_vertical_bias_analysis.py
python scripts/download/download_caliop_l2_daily_curtains.py         # needs NASA Earthdata or Google Earth Engine credentials
python scripts/analysis/caliop_l2_daily_curtain_analysis.py
python scripts/download/download_who_mortality_epidemiology_inputs.py
python scripts/impacts/full_epidemiological_attribution.py
python scripts/impacts/full_snow_radiative_transfer.py
python scripts/impacts/geoschem_dust_comparison.py
python scripts/impacts/make_geoschem_tagged_dust_emissions.py
python scripts/impacts/geoschem_tagged_dust_attribution.py
python scripts/impacts/make_geoschem_native_dust_emissions.py
python scripts/impacts/geoschem_native_dust_attribution.py
python scripts/impacts/geoschem_tagged_closure.py
python scripts/analysis/radiosonde_trend_homogeneity.py
python scripts/analysis/caliop_merra2_overlap_null_benchmark.py
python scripts/download/download_cats_l2o_layers.py                   # needs a NASA Earthdata token
python scripts/analysis/cats_vertical_replication.py
python scripts/download/download_misr_monthly_aerosol.py                # needs a NASA Earthdata token
python scripts/analysis/misr_western_basin_replication.py
python scripts/download/download_aeronet_daily_sda.py
python scripts/analysis/daily_and_extreme_stability_tests.py
python scripts/analysis/event_withheld_outcome_significance.py
python scripts/analysis/event_no_caliop_sensitivity.py
python scripts/trajectories/full_source_attribution_pipeline.py
python scripts/trajectories/hysplit_ensemble_source_attribution.py
python scripts/analysis/extended_network_full_rerun.py
python scripts/figures/make_validation_figures.py
python scripts/figures/make_location_map.py
python scripts/figures/make_hysplit_source_figure.py
python scripts/figures/make_geoschem_dust_figure.py
python scripts/figures/make_geoschem_tagged_source_figure.py
python -m pytest tests
```

The CALIOP HDF4 extractor uses Python 3.12 on this workstation because `pyhdf` is installed there:

```powershell
$env:CALIOP_PRODUCT_VERSION='V5-00'
$env:CALIOP_START_MONTH='2010-01'
$env:CALIOP_END_MONTH='2023-06'
$env:CALIOP_WORKERS='8'
py -3.12 -X utf8 scripts/download/download_caliop_aerosol_typing.py
```

The MERRA-2 3D dust-profile extractor uses the authenticated Google Earth Engine project and is resumable by month:

```powershell
$env:MERRA2_3D_START_MONTH='2010-01'
$env:MERRA2_3D_END_MONTH='2023-06'
$env:MERRA2_3D_WORKERS='3'
py -3 -X utf8 scripts/download/download_merra2_3d_dust_profiles.py
py -3 -X utf8 scripts/analysis/vertical_regime_diagnostics.py
```

The manuscript is in `manuscript_bundle/paper.tex` and compiles with:

```powershell
cd manuscript_bundle
pdflatex paper.tex && pdflatex paper.tex
```

## Main outputs

- `outputs/tables/ingest/near_space_monthly_combo.csv` - joined IGRA/Dushanbe AERONET monthly table.
- `outputs/tables/ingest/aeronet_site_coverage.csv`, `aeronet_site_monthly_metrics.csv`, `aeronet_site_seasonal_metrics.csv` and `aeronet_regional_monthly_metrics.csv` - site-level and two-site AERONET sensitivity products.
- `outputs/tables/validation/reanalysis_validation_monthly.csv` - joined IGRA/AERONET/ERA5/MERRA-2/CALIOP table.
- `outputs/tables/validation/reanalysis_validation_correlations.csv` - cross-dataset validation correlations.
- `outputs/tables/validation/deseasonalized_correlations.csv`, `outputs/tables/validation/within_season_correlations.csv`, `outputs/tables/validation/partial_regression_results.csv`, `outputs/tables/validation/lag_correlation_tests.csv` and `outputs/tables/validation/stability_layer_sensitivity.csv` - seasonality controls, partial regressions, lag tests and layer sensitivity checks.
- `outputs/tables/validation/regime_change_trends.csv`, `regime_change_changepoints.csv`, `regime_change_annual_summary.csv`, `regime_change_trend_robustness.csv`, `regime_classifier_sensitivity_summary.csv`, `regime_classifier_sensitivity_confusion.csv` and `regime_classifier_sensitivity_trends.csv` - trend, changepoint, endpoint, Theil-Sen/Kendall, station-composition and classifier-sensitivity tests for the screened 2010-2025 record.
- `outputs/tables/validation/regime_change_product_period_sensitivity.csv` - joined, CALIOP-overlap, AERONET-overlap, post-2015 and MODIS full-period trend sensitivity checks.
- `outputs/tables/validation/caliop_vertical_regime_monthly.csv`, `caliop_vertical_regime_summary.csv`, `caliop_vertical_stability_tests.csv` and `caliop_merra2_vertical_bias_summary.csv` - CALIOP vertical occurrence diagnostics and MERRA-2 3D overlap/bias summaries.
- `outputs/tables/validation/daily_stability_fine_fraction.csv` and `daily_and_extreme_stability_tests.csv` - daily (synoptic) and extreme-month tests of the stability-fine-fraction null (SI Table S31); plan fixed in the script docstring.
- `Data/aeronet/SDA/daily/` - Dushanbe AERONET V3 SDA Level 2.0 daily averages, July 2010 to December 2022 (raw web-service response and parsed CSV).
- `outputs/tables/validation/misr_western_basin_monthly.csv` and `misr_western_basin_replication.csv` - MISR test of the central result over the western dust basins (SI Table S30); the analysis plan is fixed in the script docstring.
- `outputs/tables/validation/cats_vertical_monthly.csv`, `cats_vertical_replication.csv` and `cats_vertical_granule_log.csv` (granules used, duplicate reprocessings removed) - CATS independent-lidar check of the CALIOP vertical contrast (SI Table S29); the analysis plan is fixed in the script docstring.
- `outputs/tables/validation/caliop_l2_daily_curtain_summary.csv`, `caliop_l2_monthly_curtain_summary.csv`, `caliop_l2_regime_curtain_summary.csv` and `caliop_l2_daily_curtain_analysis_status.csv` - CALIOP Level 2 daily-curtain smoke-test diagnostics.
- `outputs/tables/validation/caliop_cams_vertical_bias_monthly.csv`, `caliop_cams_vertical_bias_summary.csv` and `caliop_cams_vertical_bias_status.csv` - CAMS/CALIOP vertical-bias diagnostics and status.
- `outputs/tables/validation/event_ensemble_top10_months.csv`, `event_ensemble_source_residence_summary.csv` and `event_ensemble_regime_summary.csv` - compact event ensembles for elevated dust, near-surface stagnation and mixed dust-pollution.
- `outputs/tables/validation/latent_regime_model_selection.csv`, `latent_regime_monthly.csv`, `latent_regime_centroids.csv`, `latent_regime_transition_matrix.csv`, `latent_regime_hand_classifier_crosstab.csv` and `latent_regime_occupancy_trends.csv` - Gaussian-mixture anomaly-regime model outputs.
- `outputs/tables/validation/pm_prediction_model_scores.csv`, `pm_prediction_feature_coefficients.csv`, `pm_prediction_exceedance_calibration.csv` and `pm_prediction_cross_validated_predictions.csv` - year-blocked and city-held-out PM2.5 anomaly/exceedance prediction validation.
- `outputs/tables/impacts/openaq_pm25_exposure_regime_totals.csv` - OpenAQ PM2.5 concentration-duration exposure-screening totals by aerosol regime.
- `outputs/tables/impacts/population_weighted_pm25_regime_summary.csv` - GHSL population-weighted OpenAQ PM2.5 relative-risk screen by regime.
- `outputs/tables/impacts/epidemiological_attribution_regime_summary.csv` - bounded city-buffer attributable-mortality scenarios by aerosol regime.
- `outputs/tables/impacts/radiative_closure_regime_summary.csv` and `outputs/tables/impacts/radiative_closure_correlations.csv` - first-order MODIS-CERES albedo-to-shortwave closure diagnostics.
- `outputs/tables/impacts/vertical_profile_radiative_sensitivity_regime_summary.csv` - same-AOD MERRA-2-native versus CALIOP-constrained dust-profile heating-placement sensitivity.
- `outputs/tables/impacts/snow_impurity_radiative_transfer_regime_summary.csv` - observation-constrained snow-impurity shortwave-forcing emulator.
- `outputs/tables/impacts/full_epidemiological_attribution_city_cause_age.csv`, `full_epidemiological_attribution_summary.csv` and `full_epidemiological_attribution_status.csv` - WHO/GEMM bounded-proxy output unless official GBD/IHME inputs are present.
- `outputs/tables/impacts/full_snow_radiative_transfer_manifest.csv`, `full_snow_radiative_transfer_results.csv`, `full_snow_radiative_transfer_snicar_results.csv`, `official_snicar_adv4_results.csv` and `full_snow_radiative_transfer_status.csv` - successful libRadtran, BioSNICAR and official SNICAR-ADv4 radiative-transfer outputs/status.
- `outputs/tables/trajectories/trajectory_2019_11.csv` and `outputs/tables/trajectories/trajectory_2019_11_summary.csv` - ERA5 back-trajectory diagnostics.
- `outputs/tables/trajectories/hysplit_ready_cases_endpoints.csv` and `outputs/tables/trajectories/hysplit_ready_cases_summary.csv` - NOAA READY/HYSPLIT trajectory diagnostics for the parsed case-study runs.
- `outputs/tables/trajectories/source_attribution_target_months.csv` - ranked target months for transport/source-attribution experiments.
- `outputs/tables/trajectories/era5_target_month_footprints.csv` and `outputs/tables/trajectories/era5_target_month_source_summary.csv` - ERA5 monthly-mean proxy footprints for the ranked source-attribution targets.
- `outputs/tables/trajectories/era5_ensemble_source_summary.csv` and `outputs/tables/trajectories/era5_full_period_residence_summary.csv` - ranked-target and full-period ERA5 perturbation-residence screens.
- `outputs/tables/trajectories/full_source_attribution_manifest.csv` and `full_source_attribution_status.csv` - HYSPLIT/FLEXPART/CTM ensemble manifest/status.
- `outputs/tables/trajectories/flexpart_run_dirs_manifest.csv` and `outputs/model_runs/source_attribution/flexpart/<event>/` - validated FLEXPART v11 backward-dispersion run directories (pathnames, options/COMMAND/OUTGRID/RELEASES, numbered dust/air-tracer SPECIES, AVAILABLE) plus a per-event flex_extract `CONTROL_EA5` for GRIB preparation.
- `outputs/charts/` - publication-scale PNG figures used by the manuscript.

## Attribution and impact model runs

The source-attribution and impact models now run locally rather than as blocked status entries.

- **HYSPLIT source attribution (complete).** NOAA HYSPLIT v5.4.2 (`Data/runtime/hysplit/HYSPLIT/exec/`) is installed. `full_source_attribution_pipeline.py` runs the 2430-member back-trajectory ensemble from the public ~50 GB GDAS1 archive (download separately into `Data/hysplit/met/gdas1/`; not retained in the repository) (the ten top-ranked months of each of the three event classes x 3 release heights x 9 receptor offsets x 3 back-durations; on Linux the same Windows build runs under Wine via `HYSPLIT_HYTS_EXE`, which reproduces the Windows trajectories exactly), and `hysplit_ensemble_source_attribution.py` aggregates it into per-regime near-surface source-residence footprints with block-bootstrap confidence intervals. For the near-surface (500 m) release, elevated dust-transport months spend 28.5% and near-surface stagnation months 14.1% of trajectory time over the dust basins; resampling event months within each class, the difference (14.4 percentage points, 95% interval 0.0-27.1, `hysplit_ensemble_class_contrasts.csv`) is at the margin of significance. The mixed class (21.9%) overlaps both, so no monotonic gradient is claimed. The Karakum-Kyzylkum basin dominates in every class.
- **FLEXPART chain (built; dispersion pending retrieval).** The full preprocessing chain is compiled locally: FFTW 3.3.10, a minimal `libemosR64` built from the pure-Fortran spectral/FFT routines flex_extract requires (`set99`, `fft99`, `jsppole`, `qpassm`, `rpassm`; emoslib 4.5.9 does not build against modern eccodes), and the `calc_etadot` binary. `build_flexpart_run_dir.py` builds validated backward-dispersion run directories for the three anchor event months, and the compiled FLEXPART v11 binary parses their COMMAND/RELEASES/OUTGRID/SPECIES/AVAILABLE and stops only at the meteorology stage. The remaining step for full turbulence-resolved dispersion is the flex_extract ERA5 model-level retrieval and conversion (CDS access verified locally).
- **GEOS-Chem CTM comparator (complete).** GEOS-Chem Classic 14.7.1 is compiled against a stable HDF5 1.14 / netCDF 4.9 toolchain (every HEMCO input content-verified after byte-size checks missed a few silently corrupted downloads), and a fullchem 4x5 MERRA-2 simulation ran locally for July 2019. `geoschem_dust_comparison.py` compares its 1-2 July 2019 daily output with July monthly means on a common above-sea-level reference: GEOS-Chem places the dust mass centroid at 2.43 km, 0.51 km below the terrain-resolved MERRA-2 centroid (2.94 km; 0.54 km when MERRA-2 is passed through the same domain-column recipe). It underestimates the dust column (dust AOD 0.095 vs MERRA-2 0.156), so it is used as a shape check, not a burden validation.
- **Source-resolved (tagged-tracer) CTM attribution (complete).** Two GEOS-Chem tagged-tracer runs release four inert passive tracers, one from each of the same arid dust-source boxes used by the HYSPLIT analysis (Aral-Caspian, Karakum-Kyzylkum, Iran-Afghanistan, Tarim/Taklamakan), in transport-only mode. (1) A **uniform-flux** run (`make_geoschem_tagged_dust_emissions.py` + `geoschem_tagged_dust_attribution.py`) measures transport connectivity: 64.7% Karakum-Kyzylkum / 32.6% Aral-Caspian, the same two leading regions as the Lagrangian HYSPLIT residence partition of elevated dust-transport months at the 500 m release (74.7% / 24.9%). (2) A **native emission-tagged** run (`make_geoschem_native_dust_emissions.py` emits each tracer with GEOS-Chem's actual dust-emission flux field; `geoschem_native_dust_attribution.py`) gives the genuine emission-weighted attribution, which flips to 77.1% Aral-Caspian / 22.8% Karakum-Kyzylkum because the intense Aralkum emission cells are better connected than the region average. Over the four source boxes the two NW arid basins supply 97.3% (uniform flux) and 99.9% (native emission) of the arrival; which leads depends on transport-geometry vs actual-emission weighting and on the 4x5 grid assignment, so single-basin shares are not a definitive source apportionment (`outputs/charts/geoschem_tagged_source_attribution.png`).
- **Epidemiology.** The official IHME GBD 2023 age/cause/country mortality baseline (`Data/health/gbd/cause_specific_mortality_age.csv`) replaces the earlier bounded WHO/GEMM proxy.

The remaining extension is the full turbulence-resolved FLEXPART dispersion: the flex_extract ERA5 model-level retrieval (public CDS access verified; `reanalysis-era5-complete` retrieval working) feeds the validated FLEXPART v11 run directories. The HYSPLIT ensemble and the two GEOS-Chem runs (dust-placement comparator and source-tagged tracer attribution) already provide the Lagrangian and Eulerian source-attribution science.

