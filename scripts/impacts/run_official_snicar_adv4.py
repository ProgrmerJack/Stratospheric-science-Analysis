from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import math
import shlex
import subprocess

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
IMPACT_DIR = BASE_DIR / "outputs" / "tables" / "impacts"
RUN_DIR = BASE_DIR / "outputs" / "model_runs" / "radiative_transfer" / "SNICAR-ADv4"
MANIFEST = IMPACT_DIR / "full_snow_radiative_transfer_manifest.csv"
SNOW_MONTHLY = IMPACT_DIR / "snow_impurity_radiative_transfer_monthly.csv"
RESULTS_OUT = IMPACT_DIR / "official_snicar_adv4_results.csv"
STATUS_OUT = IMPACT_DIR / "official_snicar_adv4_status.csv"
OCTAVE_SCRIPT = RUN_DIR / "run_snicar_adv4_batch.m"
OCTAVE_STDOUT = RUN_DIR / "run_snicar_adv4_batch.stdout.txt"
OCTAVE_STDERR = RUN_DIR / "run_snicar_adv4_batch.stderr.txt"

SNICAR_CODE_DIR = BASE_DIR / "Data" / "runtime" / "src" / "SNICAR-ADv4"
SNICAR_OPTICS_DIR = BASE_DIR / "Data" / "runtime" / "src" / "SNICAR-ADv4-optics"
SNICAR_OCTAVE_ENV = BASE_DIR / "Data" / "runtime" / "envs" / "snicar_octave"
MICROMAMBA = BASE_DIR / "Data" / "runtime" / "micromamba" / "bin" / "micromamba"


def wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    parts = resolved.parts[1:]
    return "/mnt/" + drive + "/" + "/".join(parts).replace("\\", "/")


def octave_string(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def representative_cases() -> pd.DataFrame:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing {MANIFEST}. Run full_snow_radiative_transfer.py first.")
    if not SNOW_MONTHLY.exists():
        raise FileNotFoundError(f"Missing {SNOW_MONTHLY}")
    manifest = pd.read_csv(MANIFEST)
    snow = pd.read_csv(SNOW_MONTHLY)
    rows = []
    top_layer_density_kg_m3 = 400.0
    top_layer_depth_m = 0.02
    top_layer_mass_kg_m2 = top_layer_density_kg_m3 * top_layer_depth_m
    for _, case in manifest.iterrows():
        matches = snow[snow["month"].astype(str) == str(case["month"])]
        for _, snow_row in matches.iterrows():
            mu0 = float(case["mu0"])
            solzen = 0.0 if mu0 <= 0 else max(0.0, min(89.0, math.degrees(math.acos(mu0))))
            coszen = math.cos(math.radians(round(solzen)))
            dust_dep = float(snow_row["dust_dep_mg_m2_month"])
            dust_ppb = max(0.0, dust_dep * 1000.0 / top_layer_mass_kg_m2)
            dust_ug_g = dust_ppb / 1000.0
            snow_domain = str(snow_row.get("domain", "domain_unspecified"))
            case_dir = RUN_DIR / case["case_id"] / snow_domain / str(snow_row["scenario"])
            case_dir.mkdir(parents=True, exist_ok=True)
            rows.append(
                {
                    "case_id": case["case_id"],
                    "month": case["month"],
                    "regime": case["regime"],
                    "profile_scenario": case["scenario"],
                    "snow_domain": snow_domain,
                    "snow_scenario": snow_row["scenario"],
                    "solzen_deg": solzen,
                    "snicar_coszen": coszen,
                    "dust_dep_mg_m2_month": dust_dep,
                    "dust_concentration_ppb": dust_ppb,
                    "dust_concentration_ug_g": dust_ug_g,
                    "estimated_down_sw_clr_wm2": float(snow_row["estimated_down_sw_clr_wm2"]),
                    "top_layer_density_kg_m3": top_layer_density_kg_m3,
                    "top_layer_depth_m": top_layer_depth_m,
                    "dust_size_assumption": "all_total_dust_as_SNADv4_dst2_0p5_1p25um",
                    "spectral_output_path": case_dir / "spectral_albedo.csv",
                }
            )
    return pd.DataFrame(rows)


def write_octave_script(cases: pd.DataFrame) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in cases.iterrows():
        rows.append(
            "{"
            + ",".join(
                [
                    octave_string(row["case_id"]),
                    octave_string(row["month"]),
                    octave_string(row["regime"]),
                    octave_string(row["profile_scenario"]),
                    octave_string(row["snow_domain"]),
                    octave_string(row["snow_scenario"]),
                    f"{row['solzen_deg']:.12g}",
                    f"{row['snicar_coszen']:.12g}",
                    f"{row['dust_dep_mg_m2_month']:.12g}",
                    f"{row['dust_concentration_ppb']:.12g}",
                    f"{row['dust_concentration_ug_g']:.12g}",
                    f"{row['estimated_down_sw_clr_wm2']:.12g}",
                    f"{row['top_layer_density_kg_m3']:.12g}",
                    f"{row['top_layer_depth_m']:.12g}",
                    octave_string(row["dust_size_assumption"]),
                    octave_string(wsl_path(Path(row["spectral_output_path"]))),
                ]
            )
            + "}"
        )
    octave_cases = "[\n" + ";\n".join(rows) + "\n];"
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    body = f"""
pkg load netcdf;
addpath({octave_string(wsl_path(SNICAR_CODE_DIR))});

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
  fprintf(fid, "wavelength_um,clean_albedo,dusty_albedo,dusty_minus_clean_albedo,downwelling_flux_wm2_band\\n");
  for j = 1:length(clean.wvl)
    fprintf(fid, "%.8f,%.12g,%.12g,%.12g,%.12g\\n", clean.wvl(j), clean.albedo(j), dusty.albedo(j), dusty.albedo(j)-clean.albedo(j), clean.flx_dwn_spc(j));
  endfor
  fclose(fid);
endfunction

cases = {octave_cases};
fid = fopen({octave_string(wsl_path(RESULTS_OUT))}, "w");
fprintf(fid, "case_id,month,regime,profile_scenario,snow_domain,snow_scenario,solzen_deg,snicar_coszen,dust_dep_mg_m2_month,dust_concentration_ppb,dust_concentration_ug_g,estimated_down_sw_clr_wm2,top_layer_density_kg_m3,top_layer_depth_m,dust_size_assumption,clean_broadband_albedo,dusty_broadband_albedo,dusty_minus_clean_broadband_albedo,clean_visible_albedo,dusty_visible_albedo,clean_nir_albedo,dusty_nir_albedo,official_snicar_absorbed_sw_effect_wm2,spectral_output_path\\n");
for i = 1:size(cases, 1)
  case_id = cases{{i,1}};
  month = cases{{i,2}};
  regime = cases{{i,3}};
  profile_scenario = cases{{i,4}};
  snow_domain = cases{{i,5}};
  snow_scenario = cases{{i,6}};
  solzen_deg = cases{{i,7}};
  coszen = cases{{i,8}};
  dust_dep = cases{{i,9}};
  dust_ppb = cases{{i,10}};
  dust_ug_g = cases{{i,11}};
  down_sw = cases{{i,12}};
  rho_top = cases{{i,13}};
  dz_top = cases{{i,14}};
  dust_assumption = cases{{i,15}};
  spectral_path = cases{{i,16}};
  clean = snicarAD_v4(make_input(coszen, 0));
  dusty = snicarAD_v4(make_input(coszen, dust_ug_g));
  write_spectral(spectral_path, clean, dusty);
  absorbed_effect = (clean.alb_slr - dusty.alb_slr) * down_sw;
  fprintf(fid, "%s,%s,%s,%s,%s,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%s\\n", case_id, month, regime, profile_scenario, snow_domain, snow_scenario, solzen_deg, coszen, dust_dep, dust_ppb, dust_ug_g, down_sw, rho_top, dz_top, dust_assumption, clean.alb_slr, dusty.alb_slr, dusty.alb_slr-clean.alb_slr, clean.alb_vis, dusty.alb_vis, clean.alb_nir, dusty.alb_nir, absorbed_effect, spectral_path);
endfor
fclose(fid);
"""
    OCTAVE_SCRIPT.write_text(body, encoding="utf-8")


def run_octave() -> subprocess.CompletedProcess[str]:
    cmd = (
        f"cd {shlex.quote(wsl_path(SNICAR_OPTICS_DIR))} && "
        f"{shlex.quote(wsl_path(MICROMAMBA))} run -p {shlex.quote(wsl_path(SNICAR_OCTAVE_ENV))} "
        f"octave --quiet {shlex.quote(wsl_path(OCTAVE_SCRIPT))}"
    )
    return subprocess.run(["wsl", "bash", "-lc", cmd], text=True, capture_output=True, timeout=3600)


def main() -> None:
    status_rows = []
    try:
        cases = representative_cases()
        write_octave_script(cases)
        proc = run_octave()
        OCTAVE_STDOUT.write_text(proc.stdout, encoding="utf-8")
        OCTAVE_STDERR.write_text(proc.stderr, encoding="utf-8")
        status = "ok" if proc.returncode == 0 and RESULTS_OUT.exists() else "failed"
        message = "" if status == "ok" else (proc.stderr[-800:] or proc.stdout[-800:])
        status_rows.append(
            {
                "engine": "SNICAR-ADv4_MATLAB_compat_octave",
                "status": status,
                "case_count": len(cases),
                "message": message,
                "results_path": str(RESULTS_OUT.resolve()) if RESULTS_OUT.exists() else "",
                "octave_script": str(OCTAVE_SCRIPT.resolve()),
                "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    except Exception as exc:
        status_rows.append(
            {
                "engine": "SNICAR-ADv4_MATLAB_compat_octave",
                "status": "failed",
                "case_count": 0,
                "message": str(exc)[:800],
                "results_path": "",
                "octave_script": str(OCTAVE_SCRIPT.resolve()),
                "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    pd.DataFrame(status_rows).to_csv(STATUS_OUT, index=False)
    print(pd.DataFrame(status_rows).to_string(index=False))


if __name__ == "__main__":
    main()
