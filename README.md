# Central Asian aerosol regimes from open archives

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17792122.svg)](https://doi.org/10.5281/zenodo.17792122)

This repository builds a station-screened Central Asian aerosol--meteorology analysis from public archives. The current manuscript pairs NOAA IGRA radiosondes, NASA AERONET Dushanbe retrievals with an Issyk-Kul site sensitivity, ERA5 meteorology, MERRA-2 aerosol/deposition/3D dust-profile diagnostics, CALIOP lidar aerosol typing, OpenAQ PM2.5, GHSL population, World Bank mortality baselines, MODIS snow/albedo, CERES fluxes, bounded attribution screens and trajectory checks.

Full-model entry points are also present for CAMS EAC4 3D dust, CALIOP Level 2 daily curtains, age/cause epidemiology, libRadtran/SNICAR radiative transfer and HYSPLIT/FLEXPART/CTM source attribution. CAMS, libRadtran, BioSNICAR and official SNICAR-ADv4 run locally. The NOAA HYSPLIT source-attribution ensemble is complete: HYSPLIT v5.4.2 is installed under `Data/runtime/hysplit/`, the 2430-member back-trajectory ensemble was run from the public 48.5 GB GDAS1 archive (not retained in the repository -- download separately, see the exclusion note above) and aggregated into a quantitative regime source-residence gradient (`scripts/trajectories/hysplit_ensemble_source_attribution.py`, `outputs/charts/hysplit_source_attribution.png`). The FLEXPART preprocessing chain is fully built locally (FFTW, a minimal `libemosR64`, and the `calc_etadot` binary) with validated backward-dispersion run directories; the remaining step for full dispersion is the flex_extract ERA5 model-level retrieval and conversion. The official IHME GBD 2023 age/cause mortality baseline is built (`Data/health/gbd/cause_specific_mortality_age.csv`). A GEOS-Chem Classic 14.7.1 fullchem 4x5 MERRA-2 simulation runs locally as an independent chemical-transport dust comparator.

## Repository map

- `scripts/` - download, analysis and figure-generation scripts.
- `Data/` - raw and cached source datasets, grouped by provider/product.
- `outputs/` - regenerated `tables/`, publication `charts/` and HYSPLIT run artifacts.
- `Research_paper/` - LaTeX manuscript, supplementary information, cover letter and compiled PDFs.
- `archive/` - superseded planning notes, assessments and drafts (not part of the current manuscript).

## Large files excluded from the Zenodo archive

The Zenodo deposit (DOI [10.5281/zenodo.17792122](https://doi.org/10.5281/zenodo.17792122)) contains all processed research data (`Data/` except `Data/runtime/`), the `outputs/`, the `scripts/` and the manuscript PDFs. Two categories are **deliberately excluded because they are large, re-downloadable third-party resources rather than research data, and must be obtained separately to reproduce the model steps**:

- **`Data/runtime/`** - reproducible software environments (libRadtran, SNICAR/BioSNICAR, HYSPLIT binaries, Node modules, compiled toolchains). Rebuild these locally following the install steps in the repository; they are not needed to inspect the data or outputs.
- **NOAA GDAS1 meteorology (~48.5 GB)** - the public 1-degree GDAS1 archive that drives the HYSPLIT back-trajectory ensemble. Download it from NOAA ARL (READY/ARL FTP) into `Data/hysplit/met/gdas1/`; the small manifest/status files that describe the required 81 weekly files are retained in the repository and the Zenodo archive.

## Core result

The corrected analysis excludes the earlier non-regional Sterling, Virginia radiosonde file and uses nine downloaded regional IGRA files, with six stations passing the strict 700--925 hPa stability requirement. The raw monthly record shows a strong seasonal aerosol-regime contrast: regional stability correlates with Dushanbe AERONET fine-mode fraction (`r = 0.810`, `n = 121`) and with a strict two-site Dushanbe/Issyk-Kul fine-fraction sensitivity (`r = 0.789`, `n = 94`). Robustness tests show this is mainly seasonal: the deseasonalized Dushanbe fine-fraction anomaly relation is weak and not significant (`r = -0.146`, AR(1)-adjusted `p = 0.133`), and the two-site anomaly relation is essentially zero (`r = -0.033`, AR(1)-adjusted `p = 0.753`).

Validation and spatial-coherence checks are included. ERA5 provides a gridded counterpart to the IGRA stability metric (`r = 0.976`, `n = 184`), ERA5 Dushanbe-grid stability tracks the regional ERA5 series (`r = 0.873`), and ERA5 boundary-layer height anticorrelates with stability (`r = -0.942`). MERRA-2 dust extinction agrees with CALIOP V5.00 regional dust AOD (`r = 0.788`, `n = 154`). CALIOP dust-plus-polluted-dust occurrence is higher in coarse dust-transport months than mixed stagnation-dust months (mean center altitude 2.26 versus 1.80 km); monthly-anomaly vertical placement is only weakly constrained by AOD or meteorology, and the apparently predictable above-boundary-layer fraction is a circular specification (it collapses once boundary-layer height is dropped from the predictors) and is not interpreted. MERRA-2 reproduces the seasonal climatological dust-layer shape but shows no month-specific skill beyond a leave-one-year-out climatology (0.915 vs 0.962). A same-AOD profile diagnostic shifts shortwave absorption placement 0.13-0.34 km lower than MERRA-2 across regimes. A Gaussian-mixture anomaly model selects three latent regimes by BIC. A leakage-free PM prediction layer shows that adding meteorology, CALIOP vertical metrics and regime variables improves out-of-city absolute-PM2.5 RMSE by 6.8% relative to aerosol columns alone, while severity-screen AUC gains are not robust to city holdout. A HYSPLIT 2430-member ensemble and GEOS-Chem tagged-tracer runs give similar transport-connectivity partitions, and a native-emission-weighted run makes the Aral-Caspian and Karakum-Kyzylkum sectors dominant (together >99% of tagged arrival; the internal split is resolution-dependent). The change analysis shows a secondary observational decrease in screened IGRA stability (`-0.78 K decade^-1`, station fixed-effects panel), reported as an un-homogenised observational decline rather than a homogenised climate trend; ERA5 boundary-layer height and MERRA-2 dust-extinction trends have consistent HAC signs but weaker AR(1) support, and regime-frequency shifts remain classifier-sensitive.

## Data inventory

- `Data/igra/metadata/igra2-station-list.txt` - official IGRA v2.2 station metadata.
- `Data/igra/stations/*-data.txt` - downloaded regional IGRA period-of-record station files.
- `Data/aeronet/AOD/...Dushanbe.lev20`, `...Issyk-Kul.lev20`, `...Kashi.lev20` - locally extracted AERONET Level 2.0 monthly aerosol optical depth.
- `Data/aeronet/SDA/...Dushanbe.ONEILL_lev20`, `...Issyk-Kul.ONEILL_lev20`, `...Kashi.ONEILL_lev20` - AERONET fine/coarse spectral deconvolution; Kashi is catalogued but has only one valid 2010+ SDA month.
- `Data/era5/` - ERA5 monthly pressure/single-level products and November 2019 event winds.
- `Data/merra2/aerosol/merra2_aerosol_monthly_2010_2025.csv` - 190 monthly MERRA-2 aerosol records from 2010-01 to 2025-10.
- `Data/merra2/vertical/` - Earth Engine MERRA-2 `M2I3NVAER` 72-layer dust-profile reductions from `DU001`--`DU005`, `DELP` and `AIRDENS`; the CALIOP-overlap extraction contains 162 monthly regional and Dushanbe profiles from 2010-01 through 2023-06.
- `Data/merra2/deposition/` - MERRA-2 ADG deposition diagnostics extracted to monthly domain means.
- `Data/modis/` - MODIS snow/albedo monthly domain means from 2000-03 to 2025-10.
- `Data/ceres/` - CERES EBAF source NetCDF and extracted monthly domain means.
- `Data/health/world_bank_crude_death_rate_latest.csv` - latest non-null World Bank crude death rates used by the bounded mortality-attribution scenarios.
- `Data/hysplit/` - NOAA READY/HYSPLIT case-study artifacts for the November 2019 stagnation case and May 2022 top dust-deposition case.
- `Data/hysplit/met/gdas1/` - required-file manifest/status for NOAA public GDAS1 HYSPLIT meteorology; the current event-ensemble plan needs 81 weekly files (48.5 GB).
- `Data/caliop/caliop_aerosol_typing_monthly_201001_202306_v500.csv` - 161 monthly CALIOP V5.00 aerosol-typing records from 322 processed day/night granules.
- `Data/caliop/l2/` - CALIOP Level 2 5 km aerosol profile daily-curtain smoke-test extraction and status tables.
- `Data/cams/eac4/` - CAMS EAC4 3D dust-profile NetCDF subsets, monthly extracted profiles and ADS status table for 2003-2025.
- `Data/health/who_mortality/`, `Data/health/cause_specific_mortality_age.csv` and `Data/health/gemm_parameters.csv` - WHO Mortality Database raw files and generated adult registered-mortality/GEMM inputs for the bounded full-pipeline epidemiology diagnostic.
- `Data/health/gbd/exports/` - place official IHME GBD Results Tool CSV exports here to replace the bounded WHO proxy.
- `Data/health/cause_specific_mortality_age_template.csv`, `Data/health/gemm_parameters_template.csv` - required schemas for replacing the bounded WHO proxy with a manuscript-grade age/cause mortality input.

## Reproducing the results

The full reproducible package is archived on Zenodo (concept DOI [10.5281/zenodo.17792122](https://doi.org/10.5281/zenodo.17792122), which always resolves to the latest version). To recreate the manuscript tables and figures:

1. **Download and unpack the archive.** From the Zenodo record, download `Data_*.zip`, `outputs.zip` and `scripts.zip` and extract them **into a single directory**; they reconstruct the `Data/`, `outputs/` and `scripts/` tree used here. `outputs/` holds the expected results for comparison — delete or ignore it to regenerate from scratch. (Equivalently, clone the GitHub repository.)
2. **Install Python and dependencies.** Python 3.10+ with `pip install -r requirements.txt`. The CALIOP Level 2 HDF4 extractor needs `pyhdf` (built against the HDF4 C library) and is run with Python 3.12 here.
3. **External inputs (only if re-downloading or running the heavy model steps).** The `Data/` archive already contains every downloaded source product, so the `download_*` scripts are **not** required to reproduce the manuscript. Two large inputs are deliberately excluded from the archive and are only needed to re-run the trajectory and radiative-transfer steps: the ~48.5 GB NOAA GDAS1 meteorology (download from NOAA ARL/READY into `Data/hysplit/met/gdas1/`) and the software environments under `Data/runtime/` (libRadtran, SNICAR/BioSNICAR, HYSPLIT; rebuild locally). Re-downloading ERA5/CAMS or MERRA-2 3-D/MODIS additionally needs free CDS (`~/.cdsapirc`) and Google Earth Engine accounts.
4. **Run the analysis.** Execute the commands below from the repository root; each reads from `Data/` and writes regenerated tables and figures to `outputs/tables/` and `outputs/charts/`. This same ordered command list is in `scripts/README.md` and the Supplementary Information, and `scripts/README.md` documents each script's inputs and outputs.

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
py -3 -X utf8 scripts/trajectories/build_flexpart_run_dir.py
py -3 -X utf8 scripts/trajectories/full_source_attribution_pipeline.py
py -3 -X utf8 scripts/trajectories/hysplit_ensemble_source_attribution.py
py -3 -X utf8 scripts/figures/make_validation_figures.py
py -3 -X utf8 scripts/figures/make_hysplit_source_figure.py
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

The manuscript is in `Research_paper/paper.tex` and compiles with:

```powershell
cd Research_paper
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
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

- **HYSPLIT source attribution (complete).** NOAA HYSPLIT v5.4.2 (`Data/runtime/hysplit/HYSPLIT/exec/`) is installed. `full_source_attribution_pipeline.py` runs the 2430-member back-trajectory ensemble from the public 48.5 GB GDAS1 archive (download separately into `Data/hysplit/met/gdas1/`; not retained in the repository) (30 event months x 3 release heights x 9 receptor offsets x 3 back-durations), and `hysplit_ensemble_source_attribution.py` aggregates it into per-regime near-surface source-residence footprints with block-bootstrap confidence intervals. The near-surface (500 m release) dust-source residence rises monotonically from near-surface stagnation (15.6%) through mixed dust-pollution (21.9%) to coarse dust-transport (33.8%) months, dominated by the Karakum-Kyzylkum basin.
- **FLEXPART chain (built; dispersion pending retrieval).** The full preprocessing chain is compiled locally: FFTW 3.3.10, a minimal `libemosR64` built from the pure-Fortran spectral/FFT routines flex_extract requires (`set99`, `fft99`, `jsppole`, `qpassm`, `rpassm`; emoslib 4.5.9 does not build against modern eccodes), and the `calc_etadot` binary. `build_flexpart_run_dir.py` builds validated backward-dispersion run directories for the three anchor event months, and the compiled FLEXPART v11 binary parses their COMMAND/RELEASES/OUTGRID/SPECIES/AVAILABLE and stops only at the meteorology stage. The remaining step for full turbulence-resolved dispersion is the flex_extract ERA5 model-level retrieval and conversion (CDS access verified locally).
- **GEOS-Chem CTM comparator (complete).** GEOS-Chem Classic 14.7.1 is compiled against a stable HDF5 1.14 / netCDF 4.9 toolchain (every HEMCO input content-verified after byte-size checks missed a few silently corrupted downloads), and a fullchem 4x5 MERRA-2 simulation ran locally for July 2019. `geoschem_dust_comparison.py` shows this independent model places the dust mass centre at 2.43 km - within 0.08 km of CALIOP (2.35 km) and 0.51 km above MERRA-2 3D (1.92 km) - with a lower 0-2 km near-surface fraction (0.45) than MERRA-2 (0.63), corroborating the CALIOP-vs-MERRA-2 vertical-placement result with independent model physics (`outputs/charts/geoschem_dust_comparison.png`). It underestimates the dust column in this snapshot (dust AOD 0.095 vs MERRA-2 0.156), so it is used as a shape/placement check, not a burden validation.
- **Source-resolved (tagged-tracer) CTM attribution (complete).** Two GEOS-Chem tagged-tracer runs release four inert passive tracers, one from each of the same arid dust-source boxes used by the HYSPLIT analysis (Aral-Caspian, Karakum-Kyzylkum, Iran-Afghanistan, Tarim/Taklamakan), in transport-only mode. (1) A **uniform-flux** run (`make_geoschem_tagged_dust_emissions.py` + `geoschem_tagged_dust_attribution.py`) measures transport connectivity: 64.7% Karakum-Kyzylkum / 32.6% Aral-Caspian, matching the Lagrangian HYSPLIT residence partition (66.5% / 33.4%) within 2 percentage points - two independent transport formulations agree on the geometry. (2) A **native emission-tagged** run (`make_geoschem_native_dust_emissions.py` emits each tracer with GEOS-Chem's actual dust-emission flux field; `geoschem_native_dust_attribution.py`) gives the genuine emission-weighted attribution, which flips to 77.1% Aral-Caspian / 22.8% Karakum-Kyzylkum because the intense Aralkum emission cells are better connected than the region average. Robust conclusion: the two NW arid basins supply >99% of the dust; which leads depends on transport-geometry vs actual-emission weighting and is not tightly resolved at 4x5 (`outputs/charts/geoschem_tagged_source_attribution.png`).
- **Epidemiology.** The official IHME GBD 2023 age/cause/country mortality baseline (`Data/health/gbd/cause_specific_mortality_age.csv`) replaces the earlier bounded WHO/GEMM proxy.

The remaining extension is the full turbulence-resolved FLEXPART dispersion: the flex_extract ERA5 model-level retrieval (public CDS access verified; `reanalysis-era5-complete` retrieval working) feeds the validated FLEXPART v11 run directories. The HYSPLIT ensemble and the two GEOS-Chem runs (dust-placement comparator and source-tagged tracer attribution) already provide the Lagrangian and Eulerian source-attribution science.

