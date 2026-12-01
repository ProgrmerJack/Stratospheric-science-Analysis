"""Figure: source-resolved GEOS-Chem tagged-tracer dust attribution vs HYSPLIT.

Panel (a): near-surface (0-2 km) total tagged dust-source tracer concentration from
the GEOS-Chem transport run, showing the Eulerian plume of arid-source air reaching
Dushanbe, with the four source-region emission boxes outlined and the receptor marked.
Panel (b): the normalised regional source attribution at Dushanbe from the independent
Eulerian (GEOS-Chem tagged tracer) and Lagrangian (HYSPLIT 2430-member back-trajectory
ensemble) methods on identical region boxes -- they agree within ~2 percentage points.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import netCDF4 as nc

import cartopy.crs as ccrs
import cartopy.feature as cfeature

BASE = Path(__file__).resolve().parents[2]
TAB = BASE / "outputs" / "tables" / "impacts"
TRAJ = BASE / "outputs" / "tables" / "trajectories"
CHART = BASE / "outputs" / "charts"
CHART.mkdir(parents=True, exist_ok=True)
OUT = CHART / "geoschem_tagged_source_attribution.png"

DUSHANBE = (38.56, 68.86)
REGIONS = [
    ("PASVARAL", "Aral-Caspian dust corridor",   (58, 42, 70, 48), "#0072B2"),
    ("PASVKKUM", "Karakum-Kyzylkum lowlands",     (55, 35, 68, 42), "#D55E00"),
    ("PASVIRAN", "Iran-Afghanistan plateau",      (60, 25, 75, 35), "#009E73"),
    ("PASVTARM", "Tarim/Taklamakan sector",       (75, 35, 90, 45), "#CC79A7"),
]


def hysplit_fractions() -> dict:
    d = pd.read_csv(TRAJ / "hysplit_ensemble_trajectory_summary.csv")
    sid = d["simulation_id"].astype(str)
    sub = d[sid.str.contains("elevated_dust") & sid.str.contains("_h500_")]
    labels = [r[1] for r in REGIONS]
    m = sub[[f"resid_frac_ns__{l}" for l in labels]].mean()
    m = 100 * m / m.sum()
    return {lab: float(m[f"resid_frac_ns__{lab}"]) for lab in labels}


def tagged_surface_total() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Near-surface total of the four regional tagged tracers (Fig. 6a): lon, lat, field (mol mol-1)."""
    ds = nc.Dataset(TAB / "geoschem_tagged_surface_fields.nc")
    lon = np.asarray(ds["lon"][:], float)
    lat = np.asarray(ds["lat"][:], float)
    total = np.zeros((len(lat), len(lon)))
    for spec, *_ in REGIONS:
        total += np.asarray(ds[spec][:], float)
    ds.close()
    return lon, lat, total


def main() -> None:
    lon, lat, total = tagged_surface_total()

    gc = pd.read_csv(TAB / "geoschem_tagged_dust_attribution.csv")
    gc_frac = {r["region"]: r["frac_near_surface_pct"] for _, r in gc.iterrows()}
    nat = pd.read_csv(TAB / "geoschem_native_dust_attribution.csv")
    gc_emw = {r["region"]: r["native_emission_attribution_pct"] for _, r in nat.iterrows()}
    hy_frac = hysplit_fractions()
    # Region-level comparison table (elevated dust-transport months, 500 m release, for HYSPLIT).
    comparison = pd.DataFrame({
        "region": gc["region"],
        "geoschem_connectivity_pct": gc["frac_near_surface_pct"].round(1),
        "hysplit_connectivity_pct": gc["region"].map(hy_frac).round(1),
    })
    comparison["abs_difference_pct"] = (comparison.geoschem_connectivity_pct - comparison.hysplit_connectivity_pct).abs().round(1)
    comparison["gc_dust_source_strength_share_pct"] = gc["gc_dust_source_strength_share_pct"]
    comparison["native_emission_attribution_pct"] = gc["region"].map(gc_emw)
    comparison.to_csv(TAB / "geoschem_hysplit_source_attribution_comparison.csv", index=False)

    fig = plt.figure(figsize=(11.6, 4.8), dpi=200)

    # ---- panel a: map ----
    ax = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
    ax.set_extent([44, 96, 24, 54], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ax.add_feature(cfeature.BORDERS, lw=0.4, edgecolor="0.4")
    lon_e = np.concatenate([lon - 0.5 * np.gradient(lon), [lon[-1] + 0.5 * (lon[-1] - lon[-2])]])
    lat_e = np.concatenate([lat - 0.5 * np.gradient(lat), [lat[-1] + 0.5 * (lat[-1] - lat[-2])]])
    field = np.log10(np.maximum(total, 1e-12))
    vmax = np.nanmax(field); vmin = vmax - 3.0   # 3 decades
    mesh = ax.pcolormesh(lon_e, lat_e, field, cmap="magma_r", vmin=vmin, vmax=vmax,
                         transform=ccrs.PlateCarree(), shading="flat", alpha=0.85)
    for spec, label, (lo0, la0, lo1, la1), col in REGIONS:
        ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, transform=ccrs.PlateCarree(),
                               fill=False, edgecolor=col, lw=1.6, zorder=5))
    ax.plot(DUSHANBE[1], DUSHANBE[0], marker="*", ms=15, color="cyan", mec="k", mew=0.6,
            transform=ccrs.PlateCarree(), zorder=6)
    ax.text(DUSHANBE[1] + 0.8, DUSHANBE[0] + 0.6, "Dushanbe", fontsize=8, color="k",
            transform=ccrs.PlateCarree(), zorder=6)
    gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.7", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7}
    cb = fig.colorbar(mesh, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("log$_{10}$ near-surface tagged-tracer (mol mol$^{-1}$)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("a  GEOS-Chem near-surface arid-source tracer", fontsize=10, loc="left")

    # ---- panel b: GC vs HYSPLIT bars ----
    ax2 = fig.add_subplot(1, 2, 2)
    labels = [r[1] for r in REGIONS]
    short = ["Aral-\nCaspian", "Karakum-\nKyzylkum", "Iran-\nAfghan.", "Tarim/\nTaklamakan"]
    x = np.arange(len(labels))
    gcv = [gc_frac[l] for l in labels]
    hyv = [hy_frac[l] for l in labels]
    emw = [gc_emw[l] for l in labels]
    ax2.bar(x - 0.26, gcv, 0.25, color="#009E73", edgecolor="k", lw=0.4, label="GEOS-Chem connectivity (uniform flux)")
    ax2.bar(x + 0.00, hyv, 0.25, color="#7c4dff", edgecolor="k", lw=0.4, label="HYSPLIT connectivity (residence)")
    ax2.bar(x + 0.26, emw, 0.25, color="#D55E00", edgecolor="k", lw=0.4, hatch="//", label="GEOS-Chem native-emission-weighted arrival")
    for xi, (g, h, e) in enumerate(zip(gcv, hyv, emw)):
        ax2.text(xi - 0.26, g + 1.2, f"{g:.0f}", ha="center", fontsize=6.5)
        ax2.text(xi + 0.00, h + 1.2, f"{h:.0f}", ha="center", fontsize=6.5)
        ax2.text(xi + 0.26, e + 1.2, f"{e:.0f}", ha="center", fontsize=6.5)
    ax2.set_xticks(x); ax2.set_xticklabels(short, fontsize=8)
    ax2.set_ylabel("contribution to Dushanbe (%)")
    ax2.set_ylim(0, 88)
    ax2.set_title("b  Transport connectivity (two methods) and native-emission-weighted arrival", fontsize=9.5, loc="left")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    print("GC :", {l: round(gc_frac[l], 1) for l in labels})
    print("HY :", {l: round(hy_frac[l], 1) for l in labels})
    assert OUT.exists() and OUT.stat().st_size > 60_000
    print("self-check passed")


if __name__ == "__main__":
    main()
