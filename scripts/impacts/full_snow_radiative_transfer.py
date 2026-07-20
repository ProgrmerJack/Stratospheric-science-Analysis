from __future__ import annotations

from datetime import datetime, UTC
import math
import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
IMPACT_DIR = TABLE_DIR / "impacts"
RUN_DIR = BASE_DIR / "outputs" / "model_runs" / "radiative_transfer"
RUN_DIR.mkdir(parents=True, exist_ok=True)
IMPACT_DIR.mkdir(parents=True, exist_ok=True)

PROFILE_MONTHLY = IMPACT_DIR / "vertical_profile_radiative_sensitivity_monthly.csv"
SNOW_MONTHLY = IMPACT_DIR / "snow_impurity_radiative_transfer_monthly.csv"
MANIFEST_OUT = IMPACT_DIR / "full_snow_radiative_transfer_manifest.csv"
STATUS_OUT = IMPACT_DIR / "full_snow_radiative_transfer_status.csv"
RESULTS_OUT = IMPACT_DIR / "full_snow_radiative_transfer_results.csv"
SNICAR_RESULTS_OUT = IMPACT_DIR / "full_snow_radiative_transfer_snicar_results.csv"
OFFICIAL_SNICAR_ADV4_RESULTS = IMPACT_DIR / "official_snicar_adv4_results.csv"

REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
]


def executable(name: str, env_name: str) -> str | None:
    value = os.environ.get(env_name)
    if value and Path(value).exists():
        return value
    return shutil.which(name)


def trapezoid_integral(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    total = 0.0
    for idx in range(1, len(x)):
        total += 0.5 * (y[idx] + y[idx - 1]) * (x[idx] - x[idx - 1])
    return total


def parse_uvspec_output(path: Path) -> dict:
    rows = []
    text = path.read_bytes().decode("utf-8", errors="ignore").replace("\r", "\n")
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            rows.append(tuple(float(part) for part in parts))
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"No four-column spectral rows parsed from {path}")
    wavelength = [row[0] for row in rows]
    direct_down = [row[1] for row in rows]
    diffuse_down = [row[2] for row in rows]
    diffuse_up = [row[3] for row in rows]
    total_down = [direct_down[idx] + diffuse_down[idx] for idx in range(len(rows))]
    net = [total_down[idx] - diffuse_up[idx] for idx in range(len(rows))]
    unit_scale = 0.001
    return {
        "spectral_rows": len(rows),
        "wavelength_min_nm": min(wavelength),
        "wavelength_max_nm": max(wavelength),
        "surface_direct_down_sw_wm2": unit_scale * trapezoid_integral(wavelength, direct_down),
        "surface_diffuse_down_sw_wm2": unit_scale * trapezoid_integral(wavelength, diffuse_down),
        "surface_total_down_sw_wm2": unit_scale * trapezoid_integral(wavelength, total_down),
        "surface_up_sw_wm2": unit_scale * trapezoid_integral(wavelength, diffuse_up),
        "surface_net_sw_wm2": unit_scale * trapezoid_integral(wavelength, net),
    }


def representative_cases() -> pd.DataFrame:
    if not PROFILE_MONTHLY.exists():
        raise FileNotFoundError(f"Missing {PROFILE_MONTHLY}")
    profiles = pd.read_csv(PROFILE_MONTHLY)
    profiles = profiles[profiles["regime"].isin(REGIME_ORDER)].copy()
    rows = []
    for (regime, scenario), group in profiles.groupby(["regime", "scenario"]):
        median_aod = group["dust_aod"].median()
        selected = group.iloc[(group["dust_aod"] - median_aod).abs().argsort().iloc[0]]
        rows.append(
            {
                "case_id": f"{regime}_{scenario}".lower().replace(" ", "_").replace("-", "_"),
                "month": selected["month"],
                "regime": regime,
                "scenario": scenario,
                "dust_aod_550": selected["dust_aod"],
                "mu0": selected["mu0"],
                "surface_net_sw_clear_wm2": selected["surface_net_sw_clear_wm2"],
                "absorption_center_altitude_km": selected["absorption_center_altitude_km"],
            }
        )
    manifest = pd.DataFrame(rows)
    if SNOW_MONTHLY.exists():
        snow = pd.read_csv(SNOW_MONTHLY)
        snow_by_month = snow.groupby("month", as_index=False).agg(
            snow_albedo_perturbation=("emulated_snow_albedo_perturbation", "mean"),
            dust_dep_mg_m2_month=("dust_dep_mg_m2_month", "mean"),
            estimated_down_sw_clr_wm2=("estimated_down_sw_clr_wm2", "mean"),
        )
        manifest = manifest.merge(snow_by_month, on="month", how="left")
    else:
        manifest["snow_albedo_perturbation"] = pd.NA
        manifest["dust_dep_mg_m2_month"] = pd.NA
        manifest["estimated_down_sw_clr_wm2"] = pd.NA
    return manifest


def write_uvspec_deck(row: pd.Series, run_label: str, dust_aod_550: float | None) -> Path:
    case_dir = RUN_DIR / "libRadtran" / row["case_id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    sza = 0.0 if row["mu0"] <= 0 else max(0.0, min(89.0, math.degrees(math.acos(row["mu0"]))))
    albedo = 0.8
    if pd.notna(row.get("snow_albedo_perturbation")):
        albedo = max(0.05, min(0.95, 0.8 + float(row["snow_albedo_perturbation"])))
    lines = [
        "rte_solver disort",
        "mol_abs_param reptran coarse",
        "source solar",
        f"sza {sza:.3f}",
        f"albedo {albedo:.4f}",
        "wavelength 300 2500",
    ]
    if dust_aod_550 is not None and dust_aod_550 > 0:
        lines.extend(
            [
                "aerosol_default",
                f"aerosol_set_tau_at_wvl 550 {float(dust_aod_550):.6f}",
            ]
        )
    lines.extend(
        [
            "output_user lambda edir edn eup",
            "quiet",
            "",
        ]
    )
    deck = case_dir / f"uvspec_{run_label}.inp"
    deck.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    return deck


def run_uvspec_deck(uvspec: str, row: pd.Series, run_label: str, dust_aod_550: float | None) -> dict:
    deck = write_uvspec_deck(row, run_label, dust_aod_550)
    result_path = deck.with_suffix(".out")
    with deck.open("r", encoding="utf-8") as stdin, result_path.open("w", encoding="utf-8") as stdout:
        proc = subprocess.run([uvspec], stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, text=True, timeout=900)
    status = {
        "case_id": row["case_id"],
        "engine": "libRadtran_uvspec",
        "run_label": run_label,
        "status": "ok" if proc.returncode == 0 and result_path.stat().st_size > 0 else "failed",
        "message": proc.stderr[-500:],
        "output_path": str(result_path.resolve()) if result_path.exists() else "",
    }
    if status["status"] == "ok":
        status.update(parse_uvspec_output(result_path))
    return status


def run_uvspec(uvspec: str, row: pd.Series) -> tuple[list[dict], dict | None]:
    run_rows = [
        run_uvspec_deck(uvspec, row, "clear_reference", None),
        run_uvspec_deck(uvspec, row, "aerosol", float(row["dust_aod_550"])),
    ]
    if not all(run["status"] == "ok" for run in run_rows):
        return run_rows, None
    clear = next(run for run in run_rows if run["run_label"] == "clear_reference")
    aerosol = next(run for run in run_rows if run["run_label"] == "aerosol")
    result = {
        "case_id": row["case_id"],
        "month": row["month"],
        "regime": row["regime"],
        "scenario": row["scenario"],
        "dust_aod_550": row["dust_aod_550"],
        "mu0": row["mu0"],
        "snow_albedo_perturbation": row.get("snow_albedo_perturbation"),
        "clear_surface_net_sw_wm2": clear["surface_net_sw_wm2"],
        "aerosol_surface_net_sw_wm2": aerosol["surface_net_sw_wm2"],
        "aerosol_surface_net_sw_effect_wm2": aerosol["surface_net_sw_wm2"] - clear["surface_net_sw_wm2"],
        "clear_surface_total_down_sw_wm2": clear["surface_total_down_sw_wm2"],
        "aerosol_surface_total_down_sw_wm2": aerosol["surface_total_down_sw_wm2"],
        "aerosol_surface_total_down_sw_effect_wm2": aerosol["surface_total_down_sw_wm2"] - clear["surface_total_down_sw_wm2"],
        "aerosol_surface_up_sw_wm2": aerosol["surface_up_sw_wm2"],
        "spectral_rows": aerosol["spectral_rows"],
        "wavelength_min_nm": aerosol["wavelength_min_nm"],
        "wavelength_max_nm": aerosol["wavelength_max_nm"],
        "clear_output_path": clear["output_path"],
        "aerosol_output_path": aerosol["output_path"],
    }
    return run_rows, result


def snow_scenarios() -> pd.DataFrame:
    if not SNOW_MONTHLY.exists():
        return pd.DataFrame()
    snow = pd.read_csv(SNOW_MONTHLY)
    needed = [
        "month",
        "scenario",
        "dust_dep_mg_m2_month",
        "positive_dust_dep_anom_mg_m2_month",
        "estimated_down_sw_clr_wm2",
        "emulated_snow_albedo_perturbation",
    ]
    available = [column for column in needed if column in snow.columns]
    return snow[available].drop_duplicates(subset=["month", "scenario"]).copy()


def run_biosnicar(manifest: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    try:
        from biosnicar import run_model
    except Exception as exc:
        return (
            [
                {
                    "case_id": "all",
                    "engine": "BioSNICAR_python",
                    "run_label": "all",
                    "status": "blocked",
                    "message": f"BioSNICAR import failed: {exc}",
                    "output_path": "",
                }
            ],
            [],
        )
    snow = snow_scenarios()
    if snow.empty:
        return (
            [
                {
                    "case_id": "all",
                    "engine": "BioSNICAR_python",
                    "run_label": "all",
                    "status": "blocked",
                    "message": f"Missing snow forcing table: {SNOW_MONTHLY}",
                    "output_path": "",
                }
            ],
            [],
        )
    top_layer_density_kg_m3 = 400.0
    top_layer_depth_m = 0.02
    top_layer_mass_kg_m2 = top_layer_density_kg_m3 * top_layer_depth_m
    status_rows = []
    result_rows = []
    for _, row in manifest.iterrows():
        matches = snow[snow["month"].astype(str) == str(row["month"])]
        for _, snow_row in matches.iterrows():
            run_label = f"biosnicar_{snow_row['scenario']}"
            case_dir = RUN_DIR / "BioSNICAR" / row["case_id"] / str(snow_row["scenario"])
            case_dir.mkdir(parents=True, exist_ok=True)
            try:
                mu0 = float(row["mu0"])
                solzen = 0.0 if mu0 <= 0 else max(0.0, min(89.0, math.degrees(math.acos(mu0))))
                solzen_lookup = int(round(solzen))
                dust_dep = float(snow_row["dust_dep_mg_m2_month"])
                dust_ppb = max(0.0, dust_dep * 1000.0 / top_layer_mass_kg_m2)
                clean = run_model(
                    solzen=solzen_lookup,
                    direct=1,
                    layer_type=[0, 0],
                    rho=[top_layer_density_kg_m3, top_layer_density_kg_m3],
                    dz=[top_layer_depth_m, 1.0],
                    rds=[500, 1000],
                    dust=[0, 0],
                )
                dusty = run_model(
                    solzen=solzen_lookup,
                    direct=1,
                    layer_type=[0, 0],
                    rho=[top_layer_density_kg_m3, top_layer_density_kg_m3],
                    dz=[top_layer_depth_m, 1.0],
                    rds=[500, 1000],
                    dust=[dust_ppb, 0],
                )
                spectral_path = case_dir / "spectral_albedo.csv"
                pd.DataFrame(
                    {
                        "wavelength_um": dusty._wavelengths,
                        "clean_albedo": clean.albedo,
                        "dusty_albedo": dusty.albedo,
                        "dusty_minus_clean_albedo": dusty.albedo - clean.albedo,
                    }
                ).to_csv(spectral_path, index=False)
                down_sw = float(snow_row.get("estimated_down_sw_clr_wm2", float("nan")))
                result_rows.append(
                    {
                        "case_id": row["case_id"],
                        "month": row["month"],
                        "regime": row["regime"],
                        "profile_scenario": row["scenario"],
                        "snow_scenario": snow_row["scenario"],
                        "solzen_deg": solzen,
                        "bioSNICAR_solzen_lookup_deg": solzen_lookup,
                        "dust_dep_mg_m2_month": dust_dep,
                        "top_layer_density_kg_m3": top_layer_density_kg_m3,
                        "top_layer_depth_m": top_layer_depth_m,
                        "bioSNICAR_dust_concentration_ppb": dust_ppb,
                        "clean_broadband_albedo": clean.BBA,
                        "dusty_broadband_albedo": dusty.BBA,
                        "dusty_minus_clean_broadband_albedo": dusty.BBA - clean.BBA,
                        "clean_visible_albedo": clean.BBAVIS,
                        "dusty_visible_albedo": dusty.BBAVIS,
                        "clean_nir_albedo": clean.BBANIR,
                        "dusty_nir_albedo": dusty.BBANIR,
                        "estimated_down_sw_clr_wm2": down_sw,
                        "bioSNICAR_absorbed_sw_effect_wm2": (clean.BBA - dusty.BBA) * down_sw if math.isfinite(down_sw) else float("nan"),
                        "emulated_snow_albedo_perturbation": snow_row.get("emulated_snow_albedo_perturbation", pd.NA),
                        "spectral_output_path": str(spectral_path.resolve()),
                    }
                )
                status_rows.append(
                    {
                        "case_id": row["case_id"],
                        "engine": "BioSNICAR_python",
                        "run_label": run_label,
                        "status": "ok",
                        "message": "",
                        "output_path": str(spectral_path.resolve()),
                    }
                )
            except Exception as exc:
                status_rows.append(
                    {
                        "case_id": row["case_id"],
                        "engine": "BioSNICAR_python",
                        "run_label": run_label,
                        "status": "failed",
                        "message": str(exc)[:500],
                        "output_path": str(case_dir.resolve()),
                    }
                )
    return status_rows, result_rows


def main() -> None:
    try:
        manifest = representative_cases()
    except Exception as exc:
        pd.DataFrame([{"status": "blocked", "message": str(exc)}]).to_csv(STATUS_OUT, index=False)
        print(exc)
        return
    manifest.to_csv(MANIFEST_OUT, index=False)
    uvspec = executable("uvspec.exe", "UVSPEC_EXE") or executable("uvspec", "UVSPEC_EXE")
    snicar = executable("snicar", "SNICAR_EXE") or executable("snicar.exe", "SNICAR_EXE")
    status_rows = []
    result_rows = []
    if uvspec:
        for _, row in manifest.iterrows():
            try:
                run_rows, result = run_uvspec(uvspec, row)
                status_rows.extend(run_rows)
                if result is not None:
                    result_rows.append(result)
            except Exception as exc:
                status_rows.append({"case_id": row["case_id"], "engine": "libRadtran_uvspec", "run_label": "batch", "status": "failed", "message": str(exc)[:500], "output_path": ""})
    else:
        for _, row in manifest.iterrows():
            write_uvspec_deck(row, "clear_reference", None)
            write_uvspec_deck(row, "aerosol", float(row["dust_aod_550"]))
        status_rows.append(
            {
                "case_id": "all",
                "engine": "libRadtran_uvspec",
                "run_label": "all",
                "status": "blocked",
                "message": "Missing uvspec executable. Set UVSPEC_EXE after installing libRadtran to run full aerosol radiative transfer.",
                "output_path": str((RUN_DIR / "libRadtran").resolve()),
            }
        )
    biosnicar_status, biosnicar_results = run_biosnicar(manifest)
    status_rows.extend(biosnicar_status)
    if biosnicar_results:
        pd.DataFrame(biosnicar_results).to_csv(SNICAR_RESULTS_OUT, index=False)
    if OFFICIAL_SNICAR_ADV4_RESULTS.exists():
        official_status = "ok"
        official_message = "Official SNICAR-ADv4 batch outputs generated by scripts/impacts/run_official_snicar_adv4.py."
        official_output = str(OFFICIAL_SNICAR_ADV4_RESULTS.resolve())
    else:
        official_status = "blocked" if not snicar else "ready_external"
        official_message = "Official SNICAR-ADv4 is MATLAB code and no local MATLAB/Octave SNICAR executable is configured. Set SNICAR_EXE and optical-property inputs to run that exact implementation." if not snicar else f"Executable found: {snicar}"
        official_output = ""
    status_rows.append(
        {
            "case_id": "all",
            "engine": "SNICAR-ADv4_MATLAB",
            "run_label": "all",
            "status": official_status,
            "message": official_message,
            "output_path": official_output,
        }
    )
    status = pd.DataFrame(status_rows)
    status["completed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    status.to_csv(STATUS_OUT, index=False)
    if result_rows:
        pd.DataFrame(result_rows).to_csv(RESULTS_OUT, index=False)
    assert MANIFEST_OUT.exists() and STATUS_OUT.exists()
    print(status.to_string(index=False))


if __name__ == "__main__":
    main()
