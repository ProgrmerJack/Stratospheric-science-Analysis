
pkg load netcdf;
addpath('/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/Data/runtime/src/SNICAR-ADv4');

function input_args = make_input(coszen, dust_ug_g)
  input_args.direct_beam = 1;
  input_args.coszen = coszen;
  input_args.dz = [0.02, 1.0];
  input_args.lyr_typ = [1, 2];
  input_args.rho_snw = [400, 800];
  input_args.rds_snw = [500, 1000];
  input_args.ice_ri = 3;
  input_args.sno_shp = [1, 1];
  input_args.sno_fs = [0, 0];
  input_args.sno_ar = [0, 0];
  input_args.dust_type = 1;
  input_args.ash_type = 1;
  input_args.mss_cnc_sot1 = [0, 0];
  input_args.mss_cnc_sot2 = [0, 0];
  input_args.mss_cnc_brc1 = [0, 0];
  input_args.mss_cnc_brc2 = [0, 0];
  input_args.mss_cnc_dst1 = [0, 0];
  input_args.mss_cnc_dst2 = [dust_ug_g, 0];
  input_args.mss_cnc_dst3 = [0, 0];
  input_args.mss_cnc_dst4 = [0, 0];
  input_args.mss_cnc_dst5 = [0, 0];
  input_args.mss_cnc_ash1 = [0, 0];
  input_args.mss_cnc_ash2 = [0, 0];
  input_args.mss_cnc_ash3 = [0, 0];
  input_args.mss_cnc_ash4 = [0, 0];
  input_args.mss_cnc_ash5 = [0, 0];
  input_args.snw_alg_cell_nbr_conc = [0, 0];
  input_args.alg_rds = [10, 10];
  input_args.dcmf_pig_chla = [0, 0];
  input_args.dcmf_pig_chlb = [0, 0];
  input_args.dcmf_pig_cara = [0, 0];
  input_args.dcmf_pig_carb = [0, 0];
  input_args.glc_alg_mss_cnc = [0, 0];
  input_args.glc_alg_rds = 4;
  input_args.glc_alg_len = 40;
  input_args.R_sfc_all_wvl = 0;
  input_args.atm = 6;
  input_args.flx_dwn_bb = 1.0;
endfunction

function write_spectral(path, clean, dusty)
  fid = fopen(path, "w");
  fprintf(fid, "wavelength_um,clean_albedo,dusty_albedo,dusty_minus_clean_albedo,downwelling_flux_wm2_band\n");
  for j = 1:length(clean.wvl)
    fprintf(fid, "%.8f,%.12g,%.12g,%.12g,%.12g\n", clean.wvl(j), clean.albedo(j), dusty.albedo(j), dusty.albedo(j)-clean.albedo(j), clean.flx_dwn_spc(j));
  endfor
  fclose(fid);
endfunction

cases = [
{'coarse_dust_transport_caliop_constrained','2014-04','Coarse dust transport','caliop_constrained','pamir','dark_tail_response',57.9467485022,0.529919264233,800.647026677,100080.878335,100.080878335,349.004920653,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_caliop_constrained/pamir/dark_tail_response/spectral_albedo.csv'};
{'coarse_dust_transport_caliop_constrained','2014-04','Coarse dust transport','caliop_constrained','pamir','pixel_median_response',57.9467485022,0.529919264233,800.647026677,100080.878335,100.080878335,349.004920653,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_caliop_constrained/pamir/pixel_median_response/spectral_albedo.csv'};
{'coarse_dust_transport_caliop_constrained','2014-04','Coarse dust transport','caliop_constrained','tien_shan','dark_tail_response',57.9467485022,0.529919264233,628.938558109,78617.3197636,78.6173197636,290.952459753,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_caliop_constrained/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'coarse_dust_transport_caliop_constrained','2014-04','Coarse dust transport','caliop_constrained','tien_shan','pixel_median_response',57.9467485022,0.529919264233,628.938558109,78617.3197636,78.6173197636,290.952459753,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_caliop_constrained/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'coarse_dust_transport_merra2_native','2014-04','Coarse dust transport','merra2_native','pamir','dark_tail_response',57.9467485022,0.529919264233,800.647026677,100080.878335,100.080878335,349.004920653,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_merra2_native/pamir/dark_tail_response/spectral_albedo.csv'};
{'coarse_dust_transport_merra2_native','2014-04','Coarse dust transport','merra2_native','pamir','pixel_median_response',57.9467485022,0.529919264233,800.647026677,100080.878335,100.080878335,349.004920653,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_merra2_native/pamir/pixel_median_response/spectral_albedo.csv'};
{'coarse_dust_transport_merra2_native','2014-04','Coarse dust transport','merra2_native','tien_shan','dark_tail_response',57.9467485022,0.529919264233,628.938558109,78617.3197636,78.6173197636,290.952459753,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_merra2_native/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'coarse_dust_transport_merra2_native','2014-04','Coarse dust transport','merra2_native','tien_shan','pixel_median_response',57.9467485022,0.529919264233,628.938558109,78617.3197636,78.6173197636,290.952459753,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/coarse_dust_transport_merra2_native/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'fine_mode_stagnation_caliop_constrained','2019-02','Fine-mode stagnation','caliop_constrained','pamir','dark_tail_response',68.4515539534,0.374606593416,446.139708882,55767.4636103,55.7674636103,191.17206516,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_caliop_constrained/pamir/dark_tail_response/spectral_albedo.csv'};
{'fine_mode_stagnation_caliop_constrained','2019-02','Fine-mode stagnation','caliop_constrained','pamir','pixel_median_response',68.4515539534,0.374606593416,446.139708882,55767.4636103,55.7674636103,191.17206516,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_caliop_constrained/pamir/pixel_median_response/spectral_albedo.csv'};
{'fine_mode_stagnation_caliop_constrained','2019-02','Fine-mode stagnation','caliop_constrained','tien_shan','dark_tail_response',68.4515539534,0.374606593416,269.818768615,33727.3460769,33.7273460769,142.315971465,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_caliop_constrained/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'fine_mode_stagnation_caliop_constrained','2019-02','Fine-mode stagnation','caliop_constrained','tien_shan','pixel_median_response',68.4515539534,0.374606593416,269.818768615,33727.3460769,33.7273460769,142.315971465,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_caliop_constrained/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'fine_mode_stagnation_merra2_native','2014-11','Fine-mode stagnation','merra2_native','pamir','dark_tail_response',71.7458647664,0.309016994375,419.368277167,52421.0346459,52.4210346459,167.268473505,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_merra2_native/pamir/dark_tail_response/spectral_albedo.csv'};
{'fine_mode_stagnation_merra2_native','2014-11','Fine-mode stagnation','merra2_native','pamir','pixel_median_response',71.7458647664,0.309016994375,419.368277167,52421.0346459,52.4210346459,167.268473505,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_merra2_native/pamir/pixel_median_response/spectral_albedo.csv'};
{'fine_mode_stagnation_merra2_native','2014-11','Fine-mode stagnation','merra2_native','tien_shan','dark_tail_response',71.7458647664,0.309016994375,374.828467389,46853.5584237,46.8535584237,120.003700485,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_merra2_native/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'fine_mode_stagnation_merra2_native','2014-11','Fine-mode stagnation','merra2_native','tien_shan','pixel_median_response',71.7458647664,0.309016994375,374.828467389,46853.5584237,46.8535584237,120.003700485,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/fine_mode_stagnation_merra2_native/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_caliop_constrained','2013-01','Mixed stagnation-dust','caliop_constrained','pamir','dark_tail_response',73.0059218698,0.292371704723,330.346166902,41293.2708627,41.2932708627,159.578576661,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_caliop_constrained/pamir/dark_tail_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_caliop_constrained','2013-01','Mixed stagnation-dust','caliop_constrained','pamir','pixel_median_response',73.0059218698,0.292371704723,330.346166902,41293.2708627,41.2932708627,159.578576661,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_caliop_constrained/pamir/pixel_median_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_caliop_constrained','2013-01','Mixed stagnation-dust','caliop_constrained','tien_shan','dark_tail_response',73.0059218698,0.292371704723,413.798199143,51724.7748929,51.7247748929,119.237920065,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_caliop_constrained/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_caliop_constrained','2013-01','Mixed stagnation-dust','caliop_constrained','tien_shan','pixel_median_response',73.0059218698,0.292371704723,413.798199143,51724.7748929,51.7247748929,119.237920065,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_caliop_constrained/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_merra2_native','2013-01','Mixed stagnation-dust','merra2_native','pamir','dark_tail_response',73.0059218698,0.292371704723,330.346166902,41293.2708627,41.2932708627,159.578576661,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_merra2_native/pamir/dark_tail_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_merra2_native','2013-01','Mixed stagnation-dust','merra2_native','pamir','pixel_median_response',73.0059218698,0.292371704723,330.346166902,41293.2708627,41.2932708627,159.578576661,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_merra2_native/pamir/pixel_median_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_merra2_native','2013-01','Mixed stagnation-dust','merra2_native','tien_shan','dark_tail_response',73.0059218698,0.292371704723,413.798199143,51724.7748929,51.7247748929,119.237920065,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_merra2_native/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'mixed_stagnation_dust_merra2_native','2013-01','Mixed stagnation-dust','merra2_native','tien_shan','pixel_median_response',73.0059218698,0.292371704723,413.798199143,51724.7748929,51.7247748929,119.237920065,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/mixed_stagnation_dust_merra2_native/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'transition_caliop_constrained','2020-07','Transition','caliop_constrained','pamir','dark_tail_response',54.6038306887,0.573576436351,740.270681567,92533.8351958,92.5338351958,376.917052121,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_caliop_constrained/pamir/dark_tail_response/spectral_albedo.csv'};
{'transition_caliop_constrained','2020-07','Transition','caliop_constrained','pamir','pixel_median_response',54.6038306887,0.573576436351,740.270681567,92533.8351958,92.5338351958,376.917052121,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_caliop_constrained/pamir/pixel_median_response/spectral_albedo.csv'};
{'transition_caliop_constrained','2020-07','Transition','caliop_constrained','tien_shan','dark_tail_response',54.6038306887,0.573576436351,798.619816696,99827.477087,99.827477087,346.465979919,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_caliop_constrained/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'transition_caliop_constrained','2020-07','Transition','caliop_constrained','tien_shan','pixel_median_response',54.6038306887,0.573576436351,798.619816696,99827.477087,99.827477087,346.465979919,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_caliop_constrained/tien_shan/pixel_median_response/spectral_albedo.csv'};
{'transition_merra2_native','2020-07','Transition','merra2_native','pamir','dark_tail_response',54.6038306887,0.573576436351,740.270681567,92533.8351958,92.5338351958,376.917052121,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_merra2_native/pamir/dark_tail_response/spectral_albedo.csv'};
{'transition_merra2_native','2020-07','Transition','merra2_native','pamir','pixel_median_response',54.6038306887,0.573576436351,740.270681567,92533.8351958,92.5338351958,376.917052121,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_merra2_native/pamir/pixel_median_response/spectral_albedo.csv'};
{'transition_merra2_native','2020-07','Transition','merra2_native','tien_shan','dark_tail_response',54.6038306887,0.573576436351,798.619816696,99827.477087,99.827477087,346.465979919,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_merra2_native/tien_shan/dark_tail_response/spectral_albedo.csv'};
{'transition_merra2_native','2020-07','Transition','merra2_native','tien_shan','pixel_median_response',54.6038306887,0.573576436351,798.619816696,99827.477087,99.827477087,346.465979919,400,0.02,'all_total_dust_as_SNADv4_dst2_0p5_1p25um','/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/model_runs/radiative_transfer/SNICAR-ADv4/transition_merra2_native/tien_shan/pixel_median_response/spectral_albedo.csv'}
];;
fid = fopen('/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/outputs/tables/impacts/official_snicar_adv4_results.csv', "w");
fprintf(fid, "case_id,month,regime,profile_scenario,snow_domain,snow_scenario,solzen_deg,snicar_coszen,dust_dep_mg_m2_month,dust_concentration_ppb,dust_concentration_ug_g,estimated_down_sw_clr_wm2,top_layer_density_kg_m3,top_layer_depth_m,dust_size_assumption,clean_broadband_albedo,dusty_broadband_albedo,dusty_minus_clean_broadband_albedo,clean_visible_albedo,dusty_visible_albedo,clean_nir_albedo,dusty_nir_albedo,official_snicar_absorbed_sw_effect_wm2,spectral_output_path\n");
for i = 1:size(cases, 1)
  case_id = cases{i,1};
  month = cases{i,2};
  regime = cases{i,3};
  profile_scenario = cases{i,4};
  snow_domain = cases{i,5};
  snow_scenario = cases{i,6};
  solzen_deg = cases{i,7};
  coszen = cases{i,8};
  dust_dep = cases{i,9};
  dust_ppb = cases{i,10};
  dust_ug_g = cases{i,11};
  down_sw = cases{i,12};
  rho_top = cases{i,13};
  dz_top = cases{i,14};
  dust_assumption = cases{i,15};
  spectral_path = cases{i,16};
  clean = snicarAD_v4(make_input(coszen, 0));
  dusty = snicarAD_v4(make_input(coszen, dust_ug_g));
  write_spectral(spectral_path, clean, dusty);
  absorbed_effect = (clean.alb_slr - dusty.alb_slr) * down_sw;
  fprintf(fid, "%s,%s,%s,%s,%s,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%s\n", case_id, month, regime, profile_scenario, snow_domain, snow_scenario, solzen_deg, coszen, dust_dep, dust_ppb, dust_ug_g, down_sw, rho_top, dz_top, dust_assumption, clean.alb_slr, dusty.alb_slr, dusty.alb_slr-clean.alb_slr, clean.alb_vis, dusty.alb_vis, clean.alb_nir, dusty.alb_nir, absorbed_effect, spectral_path);
endfor
fclose(fid);
