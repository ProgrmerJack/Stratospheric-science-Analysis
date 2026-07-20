# Table Provenance

Each CSV below is generated from local scripts. Source data live in `Data/`; figures live in `outputs/charts/`.

## `ingest/`

| Result | Created by | Comes from |
|---|---|---|
| `aeronet_monthly_metrics.csv` | `scripts/analysis/process_near_space.py` | `Data/aeronet/AOD/...Dushanbe.lev20`, `Data/aeronet/SDA/...Dushanbe.ONEILL_lev20` |
| `aeronet_site_monthly_metrics.csv` | `scripts/analysis/process_near_space.py` | Paired local AERONET AOD/SDA files for Dushanbe, Issyk-Kul and Kashi |
| `aeronet_site_coverage.csv` | `scripts/analysis/process_near_space.py` | Site-level valid SDA month counts and site metadata from AERONET monthly products |
| `aeronet_site_seasonal_metrics.csv` | `scripts/analysis/process_near_space.py` | Seasonal site-level AERONET size metrics after 2010 |
| `aeronet_regional_monthly_metrics.csv` | `scripts/analysis/process_near_space.py` | Monthly median AERONET size metrics across valid local sites after 2010 |
| `igra_station_inventory.csv` | `scripts/analysis/process_near_space.py` | `Data/igra/metadata/igra2-station-list.txt`, `Data/igra/stations/*-data.txt` |
| `igra_station_monthly_metrics.csv` | `scripts/analysis/process_near_space.py` | Valid 700/925 hPa IGRA soundings by station |
| `igra_station_seasonal_metrics.csv` | `scripts/analysis/process_near_space.py` | Station monthly IGRA metrics aggregated by season |
| `igra_monthly_metrics.csv` | `scripts/analysis/process_near_space.py` | Station-level IGRA monthly metrics aggregated to regional median |
| `igra_seasonal_metrics.csv` | `scripts/analysis/process_near_space.py` | Regional IGRA seasonal metrics |
| `near_space_monthly_combo.csv` | `scripts/analysis/process_near_space.py` | Joined regional IGRA monthly metrics and Dushanbe AERONET monthly metrics |

## `validation/`

| Result | Created by | Comes from |
|---|---|---|
| `reanalysis_validation_monthly.csv` | `scripts/analysis/validation_analysis.py` | `near_space_monthly_combo.csv`, ERA5, MERRA-2 aerosol, regional AERONET sensitivity table and the preferred completed CALIOP monthly typing product |
| `reanalysis_validation_correlations.csv` | `scripts/analysis/validation_analysis.py` | `reanalysis_validation_monthly.csv` |
| `deseasonalized_correlations.csv` | `scripts/analysis/validation_analysis.py` | Monthly anomaly columns from `reanalysis_validation_monthly.csv` |
| `within_season_correlations.csv` | `scripts/analysis/validation_analysis.py` | DJF/MAM/JJA/SON subsets of `reanalysis_validation_monthly.csv` |
| `partial_regression_results.csv` | `scripts/analysis/validation_analysis.py` | Stability, AERONET fine fraction, calendar-month controls and ERA5 meteorology |
| `lag_correlation_tests.csv` | `scripts/analysis/validation_analysis.py` | -3 to +3 month anomaly lag tests |
| `stability_layer_sensitivity.csv` | `scripts/analysis/validation_analysis.py` | ERA5 700-925, 850-925 and 700-850 hPa stability layers |
| `regime_change_trends.csv` | `scripts/analysis/regime_change_analysis.py` | Monthly fixed-effect HAC trends for stability, BLH, dust extinction, compound extremes and regime occurrence |
| `regime_change_changepoints.csv` | `scripts/analysis/regime_change_analysis.py` | Block-permutation single-break tests for deseasonalized stability, BLH, dust and regime occurrence |
| `regime_change_annual_summary.csv` | `scripts/analysis/regime_change_analysis.py` | Annual stability anomalies and regime fractions used by the change figure |
| `regime_change_trend_robustness.csv` | `scripts/analysis/regime_change_analysis.py` | FDR, AR(1), residual-block bootstrap, endpoint, Theil-Sen, Kendall, station-level and leave-one-station-out robustness checks for trend claims |
| `regime_change_product_period_sensitivity.csv` | `scripts/analysis/regime_change_analysis.py` | Joined-period, CALIOP-overlap, AERONET-overlap, post-2015 and MODIS 2000--2025 product-period trend sensitivity checks |
| `regime_classifier_sensitivity_summary.csv` | `scripts/analysis/regime_change_analysis.py` | Agreement and Cohen's kappa for threshold, product-removal, product-period and MERRA-2-only dust classifier sensitivity |
| `regime_classifier_sensitivity_confusion.csv` | `scripts/analysis/regime_change_analysis.py` | Month-count confusion matrices comparing each sensitivity classifier with the default classifier |
| `regime_classifier_sensitivity_trends.csv` | `scripts/analysis/regime_change_analysis.py` | Regime-occurrence trend tests repeated for each classifier sensitivity run |
| `caliop_vertical_regime_monthly.csv` | `scripts/analysis/vertical_regime_diagnostics.py` | CALIOP dust and polluted-dust vertical occurrence fractions joined to the monthly regime table, with MERRA-2 3D comparison columns |
| `caliop_vertical_regime_summary.csv` | `scripts/analysis/vertical_regime_diagnostics.py` | Regime summaries of CALIOP occurrence-weighted layer height, near-surface fraction, elevated fraction and above-BLH fraction |
| `caliop_vertical_stability_tests.csv` | `scripts/analysis/vertical_regime_diagnostics.py` | Monthly-anomaly regressions testing whether AOD alone or meteorology plus AOD better explains CALIOP vertical occurrence metrics |
| `caliop_merra2_vertical_bias_summary.csv` | `scripts/analysis/vertical_regime_diagnostics.py` | CALIOP--MERRA-2 3D vertical-overlap and bias summaries for the CALIOP-overlap extraction |
| `caliop_cams_vertical_bias_monthly.csv` | `scripts/analysis/cams_vertical_bias_analysis.py` | CAMS EAC4 3D dust profiles joined to CALIOP vertical occurrence when CAMS data are available |
| `caliop_cams_vertical_bias_summary.csv` | `scripts/analysis/cams_vertical_bias_analysis.py` | Regime summaries of CAMS-minus-CALIOP vertical dust-profile bias when CAMS data are available |
| `caliop_cams_vertical_bias_status.csv` | `scripts/analysis/cams_vertical_bias_analysis.py` | CAMS/CALIOP comparison status for the completed local CAMS profile extraction |
| `caliop_l2_daily_curtain_summary.csv` | `scripts/analysis/caliop_l2_daily_curtain_analysis.py` | Daily aggregate of CALIOP Level 2 5 km aerosol-profile smoke-test curtains |
| `caliop_l2_monthly_curtain_summary.csv` | `scripts/analysis/caliop_l2_daily_curtain_analysis.py` | Monthly aggregate from available CALIOP Level 2 daily curtains |
| `caliop_l2_regime_curtain_summary.csv` | `scripts/analysis/caliop_l2_daily_curtain_analysis.py` | Regime summary from available CALIOP Level 2 daily curtains |
| `caliop_l2_daily_curtain_analysis_status.csv` | `scripts/analysis/caliop_l2_daily_curtain_analysis.py` | CALIOP Level 2 daily-curtain analysis status |
| `latent_regime_model_selection.csv` | `scripts/analysis/latent_regime_model.py` | Gaussian-mixture anomaly-regime AIC/BIC comparison for two through seven components |
| `latent_regime_centroids.csv` | `scripts/analysis/latent_regime_model.py` | BIC-selected latent-regime anomaly centroids with optional AERONET/CALIOP validation means |
| `latent_regime_monthly.csv` | `scripts/analysis/latent_regime_model.py` | Monthly latent-regime IDs, descriptive labels, posterior probabilities and entropy |
| `latent_regime_transition_matrix.csv` | `scripts/analysis/latent_regime_model.py` | Month-to-month latent-regime transition probabilities |
| `latent_regime_hand_classifier_crosstab.csv` | `scripts/analysis/latent_regime_model.py` | Crosstab comparing unsupervised anomaly regimes with the hand-built regime classifier |
| `latent_regime_occupancy_trends.csv` | `scripts/analysis/latent_regime_model.py` | HAC logistic trends in latent-regime occupancy |
| `pm_prediction_model_scores.csv` | `scripts/analysis/pm_prediction_validation.py` | Year-blocked and city-held-out PM2.5 anomaly RMSE and exceedance AUC for aerosol-only, meteorology-only and aerosol+meteorology+vertical/regime models |
| `pm_prediction_feature_coefficients.csv` | `scripts/analysis/pm_prediction_validation.py` | Full-sample standardized ridge coefficients for PM2.5 anomaly prediction models |
| `pm_prediction_exceedance_calibration.csv` | `scripts/analysis/pm_prediction_validation.py` | Year-blocked exceedance-probability calibration bins |
| `pm_prediction_cross_validated_predictions.csv` | `scripts/analysis/pm_prediction_validation.py` | Fold-level cross-validated PM2.5 anomaly and exceedance predictions |
| `event_ensemble_top10_months.csv` | `scripts/analysis/event_ensemble_diagnostics.py` | Top-10 elevated-dust, near-surface-stagnation and mixed dust-pollution months selected from vertical, meteorological, aerosol and PM ranks |
| `event_ensemble_source_residence_summary.csv` | `scripts/analysis/event_ensemble_diagnostics.py` | ERA5 perturbation-residence source summaries for the top-10 event classes |
| `event_ensemble_regime_summary.csv` | `scripts/analysis/event_ensemble_diagnostics.py` | Compact vertical, PM and HYSPLIT-availability summaries for each event class |
| `correlation_analysis.csv` | `scripts/analysis/atmospheric_analysis.py` | First-pass IGRA/AERONET correlation checks |
| `seasonal_comparative_analysis.csv` | `scripts/analysis/atmospheric_analysis.py` | Seasonal summaries from `near_space_monthly_combo.csv` |

## `regimes/`

| Result | Created by | Comes from |
|---|---|---|
| `aerosol_regime_monthly.csv` | `scripts/analysis/aerosol_regime_analysis.py` | `reanalysis_validation_monthly.csv` |
| `aerosol_regime_summary.csv` | `scripts/analysis/aerosol_regime_analysis.py` | `aerosol_regime_monthly.csv` |
| `aerosol_regime_thresholds.csv` | `scripts/analysis/aerosol_regime_analysis.py` | Quantiles from `reanalysis_validation_monthly.csv` |
| `high_pollution_episodes.csv` | `scripts/analysis/atmospheric_analysis.py` | High-stability/high-fine-AOD months from `near_space_monthly_combo.csv` |
| `mixing_metrics.csv` | `scripts/analysis/atmospheric_analysis.py` | Stability and RH fields from `near_space_monthly_combo.csv` |
| `aerosol_source_attribution.csv` | `scripts/analysis/atmospheric_analysis.py` | AERONET fine-mode fraction source heuristic |
| `scientific_insights.csv` | `scripts/analysis/atmospheric_analysis.py` | Text summaries generated from first-pass statistics |

## `impacts/`

| Result | Created by | Comes from |
|---|---|---|
| `openaq_pm25_city_monthly.csv` | `scripts/download/download_openaq_pm.py` | `Data/openaq/openaq_pm25_monthly.csv`, coverage filter |
| `openaq_pm25_regime_monthly.csv` | `scripts/download/download_openaq_pm.py` | City-month PM2.5 joined to `aerosol_regime_monthly.csv` |
| `openaq_pm25_regime_summary.csv` | `scripts/download/download_openaq_pm.py` | `openaq_pm25_regime_monthly.csv` |
| `openaq_pm25_exposure_city_monthly.csv` | `scripts/impacts/openaq_exposure_screening.py` | `openaq_pm25_regime_monthly.csv` with days, burden and guideline-screen fields |
| `openaq_pm25_exposure_regime_summary.csv` | `scripts/impacts/openaq_exposure_screening.py` | City/regime exposure-burden summaries |
| `openaq_pm25_exposure_regime_totals.csv` | `scripts/impacts/openaq_exposure_screening.py` | Regime-total exposure-burden and threshold-screen shares |
| `population_weighted_pm25_city_regime.csv` | `scripts/impacts/population_health_screening.py` | OpenAQ PM2.5 city-months joined to GHSL 2025 population buffers |
| `population_weighted_pm25_regime_summary.csv` | `scripts/impacts/population_health_screening.py` | Population-weighted PM2.5 anomaly, WHO-screen and relative-risk screening by regime and buffer radius |
| `epidemiological_attribution_city_monthly.csv` | `scripts/impacts/epidemiological_attribution.py` | OpenAQ PM2.5 anomalies, GHSL population buffers and World Bank crude death-rate baselines with low/central/high relative-risk scenarios |
| `epidemiological_attribution_regime_summary.csv` | `scripts/impacts/epidemiological_attribution.py` | Regime-level attributed-death scenario summaries for 10, 25 and 50 km city buffers |
| `merra2_deposition_regime_monthly.csv` | `scripts/impacts/deposition_regime_analysis.py` | `Data/merra2/deposition/merra2_deposition_monthly_2010_2025.csv`, regime table |
| `merra2_deposition_regime_summary.csv` | `scripts/impacts/deposition_regime_analysis.py` | `merra2_deposition_regime_monthly.csv` |
| `modis_snow_albedo_regime_monthly.csv` | `scripts/impacts/modis_snow_albedo_analysis.py` | `Data/modis/modis_snow_albedo_monthly_2000_2025.csv`, deposition/regime tables |
| `modis_snow_albedo_regime_summary.csv` | `scripts/impacts/modis_snow_albedo_analysis.py` | `modis_snow_albedo_regime_monthly.csv` |
| `modis_snow_albedo_lag_correlations.csv` | `scripts/impacts/modis_snow_albedo_analysis.py` | Dust-deposition anomalies and MODIS snow/albedo anomalies |
| `pixel_snow_darkening_top_dust_months.csv` | `scripts/impacts/pixel_snow_darkening_screening.py` | Top coarse-dust target months with pixel-level MODIS anomaly summaries and MERRA-2 deposition context |
| `pixel_snow_darkening_summary.csv` | `scripts/impacts/pixel_snow_darkening_screening.py` | Pamir/Tien Shan summary of pixel snow-albedo anomaly tails during top coarse-dust targets |
| `ceres_flux_regime_monthly.csv` | `scripts/impacts/ceres_regime_analysis.py` | CERES EBAF extracted fluxes joined to regime table |
| `ceres_flux_regime_summary.csv` | `scripts/impacts/ceres_regime_analysis.py` | `ceres_flux_regime_monthly.csv` |
| `radiative_closure_monthly.csv` | `scripts/impacts/radiative_closure_screening.py` | MODIS white-sky albedo anomalies and CERES clear-sky shortwave fluxes |
| `radiative_closure_regime_summary.csv` | `scripts/impacts/radiative_closure_screening.py` | Regime summaries from `radiative_closure_monthly.csv` |
| `radiative_closure_correlations.csv` | `scripts/impacts/radiative_closure_screening.py` | Monthly MODIS-implied versus CERES observed shortwave anomaly correlations |
| `vertical_profile_radiative_sensitivity_monthly.csv` | `scripts/impacts/vertical_profile_radiative_sensitivity.py` | Same-AOD MERRA-2-native and CALIOP-constrained dust profile heating-placement diagnostics |
| `vertical_profile_radiative_sensitivity_regime_summary.csv` | `scripts/impacts/vertical_profile_radiative_sensitivity.py` | Regime summaries of CALIOP-minus-MERRA-2 absorption-center and near-surface heating-fraction shifts |
| `snow_impurity_radiative_transfer_monthly.csv` | `scripts/impacts/snow_impurity_radiative_transfer.py` | Pixel-scale MODIS snow-darkening response coefficients applied to MERRA-2 dust-deposition anomalies and CERES/MODIS shortwave estimates |
| `snow_impurity_radiative_transfer_regime_summary.csv` | `scripts/impacts/snow_impurity_radiative_transfer.py` | Regime-level snow-albedo perturbation and shortwave-forcing emulator summaries |
| `full_epidemiological_attribution_status.csv` | `scripts/impacts/full_epidemiological_attribution.py` | Status identifying whether official GBD/IHME inputs or the bounded WHO/GEMM proxy were used |
| `full_epidemiological_attribution_city_cause_age.csv` | `scripts/impacts/full_epidemiological_attribution.py` | City/cause/age attribution output from official GBD/IHME inputs when present, otherwise WHO adult registered deaths and GEMM parameters |
| `full_epidemiological_attribution_summary.csv` | `scripts/impacts/full_epidemiological_attribution.py` | City/year/scenario summary from the GBD/IHME or bounded WHO/GEMM attribution run |
| `full_snow_radiative_transfer_manifest.csv` | `scripts/impacts/full_snow_radiative_transfer.py` | Representative aerosol/snow cases and generated libRadtran input-deck metadata |
| `full_snow_radiative_transfer_status.csv` | `scripts/impacts/full_snow_radiative_transfer.py` | Successful local libRadtran, BioSNICAR and official SNICAR-ADv4 execution status |
| `full_snow_radiative_transfer_results.csv` | `scripts/impacts/full_snow_radiative_transfer.py` | libRadtran paired clear/aerosol spectral shortwave output index |
| `full_snow_radiative_transfer_snicar_results.csv` | `scripts/impacts/full_snow_radiative_transfer.py` | BioSNICAR snow-albedo and absorbed-shortwave diagnostics |
| `official_snicar_adv4_results.csv` | `scripts/impacts/run_official_snicar_adv4.py` | Official SNICAR-ADv4 broadband/spectral snow-albedo diagnostics |

## `trajectories/`

| Result | Created by | Comes from |
|---|---|---|
| `trajectory_2019_11.csv` | `scripts/trajectories/trajectory_validation.py` | ERA5 event winds at 850/700/500 hPa |
| `trajectory_2019_11_summary.csv` | `scripts/trajectories/trajectory_validation.py` | Five-day endpoints from `trajectory_2019_11.csv` |
| `hysplit_ready_2019_11_endpoints.csv` | `scripts/trajectories/hysplit_ready_validation.py` | `Data/hysplit/2019_11_case/tdump.198725.txt` |
| `hysplit_ready_2019_11_summary.csv` | `scripts/trajectories/hysplit_ready_validation.py` | Five-day endpoints from `hysplit_ready_2019_11_endpoints.csv` |
| `hysplit_ready_cases_endpoints.csv` | `scripts/trajectories/hysplit_ready_validation.py` | 2019 and 2022 HYSPLIT `tdump` files |
| `hysplit_ready_cases_summary.csv` | `scripts/trajectories/hysplit_ready_validation.py` | Five-day endpoints from combined HYSPLIT table |
| `source_attribution_target_months.csv` | `scripts/trajectories/select_source_attribution_targets.py` | Regime, validation, deposition and OpenAQ impact tables |
| `source_attribution_target_summary.csv` | `scripts/trajectories/select_source_attribution_targets.py` | Category summaries from `source_attribution_target_months.csv` |
| `era5_target_month_footprints.csv` | `scripts/trajectories/era5_target_month_footprints.py` | Ranked target months and ERA5 monthly pressure-level winds |
| `era5_target_month_source_summary.csv` | `scripts/trajectories/era5_target_month_footprints.py` | Residence fractions by target category, pressure level and source sector |
| `era5_ensemble_source_points.csv` | `scripts/trajectories/era5_ensemble_source_attribution.py` | ERA5 monthly-wind perturbation ensemble points for ranked source-attribution targets |
| `era5_ensemble_source_summary.csv` | `scripts/trajectories/era5_ensemble_source_attribution.py` | Residence fractions by target category, pressure level, duration and source sector |
| `era5_ensemble_member_dominant_source.csv` | `scripts/trajectories/era5_ensemble_source_attribution.py` | Dominant source-region fractions by ensemble member |
| `era5_full_period_residence_points.csv` | `scripts/trajectories/era5_full_period_residence_climatology.py` | ERA5 perturbation-ensemble points for all 184 classified regime months |
| `era5_full_period_residence_summary.csv` | `scripts/trajectories/era5_full_period_residence_climatology.py` | Full-period residence fractions by regime, pressure level, duration and source sector |
| `era5_full_period_dominant_source_summary.csv` | `scripts/trajectories/era5_full_period_residence_climatology.py` | Dominant source-region fractions by full-period ensemble member |
| `full_source_attribution_manifest.csv` | `scripts/trajectories/full_source_attribution_pipeline.py` | HYSPLIT/FLEXPART/CTM event-ensemble simulation manifest |
| `full_source_attribution_status.csv` | `scripts/trajectories/full_source_attribution_pipeline.py` | Full source-attribution engine status separating READY case evidence, HYSPLIT runtime/met status, FLEXPART/flex_extract status, ERA5 residence climatology, CAMS comparator and true CTM blocker |
