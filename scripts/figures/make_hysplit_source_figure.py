"""Publication figure for the HYSPLIT ensemble source attribution.

Panels a-c: near-surface (<1500 m AGL) Lagrangian residence-time density over
Central Asia for each aerosol event type, computed from the 2430-member GDAS1
back-trajectory ensemble, with the dust-source regions and the Dushanbe receptor
overlaid. Panel d: near-surface dust-source residence fraction stratified by
release height with 95% intervals from resampling whole event months.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "scripts" / "trajectories"))
from hysplit_ensemble_source_attribution import (  # noqa: E402
    HYSPLIT_DIR, MANIFEST, NEAR_SURFACE_M, parse_tdump, source_region,
    DUSHANBE_LAT, DUSHANBE_LON,
)

CHART_DIR = BASE_DIR / "outputs" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
OUT = CHART_DIR / "hysplit_source_attribution.png"

# Dust-source region boxes (lon_min, lon_max, lat_min, lat_max) -> label.
REGION_BOXES = [
    (58, 70, 42, 48, "Aral-Caspian"),
    (55, 68, 35, 42, "Karakum-Kyzylkum"),
    (60, 75, 25, 35, "Iran-Afghan"),
    (75, 90, 35, 45, "Tarim/Taklamakan"),
]
EVENT_TITLES = {
    "elevated_dust_transport": "a  Elevated dust transport",
    "mixed_dust_pollution": "b  Mixed dust-pollution",
    "near_surface_stagnation": "c  Near-surface stagnation",
}
EVENT_ORDER = ["elevated_dust_transport", "mixed_dust_pollution", "near_surface_stagnation"]

LON_EDGES = np.arange(40, 95.5, 1.0)
LAT_EDGES = np.arange(25, 50.5, 1.0)


def collect_near_surface_density():
    """Per-event-type gridded near-surface residence density: near-surface trajectory-hours in each
    grid cell divided by all trajectory-hours of the event class."""
    manifest = pd.read_csv(MANIFEST).set_index("simulation_id")
    grids = {e: np.zeros((len(LAT_EDGES) - 1, len(LON_EDGES) - 1)) for e in EVENT_ORDER}
    counts = {e: 0 for e in EVENT_ORDER}
    for case_dir in sorted(HYSPLIT_DIR.iterdir()):
        tdump = case_dir / "tdump"
        if not tdump.exists() or case_dir.name not in manifest.index:
            continue
        et = manifest.loc[case_dir.name, "event_type"]
        if et not in grids:
            continue
        ep = parse_tdump(tdump)
        counts[et] += len(ep)  # every trajectory's endpoint-hours enter the denominator
        ns = ep[ep["height_m"] <= NEAR_SURFACE_M]
        if ns.empty:
            continue
        h, _, _ = np.histogram2d(ns["lat"], ns["lon"], bins=[LAT_EDGES, LON_EDGES])
        grids[et] += h
    for e in grids:
        if counts[e] > 0:
            grids[e] /= counts[e]
    return grids


def main():
    grids = collect_near_surface_density()
    by_height = pd.read_csv(BASE_DIR / "outputs" / "tables" / "trajectories"
                            / "hysplit_ensemble_source_attribution_by_height.csv")
    # Per-event-month means (the resampling unit of the intervals), shown as individual points.
    traj = pd.read_csv(BASE_DIR / "outputs" / "tables" / "trajectories" / "hysplit_ensemble_trajectory_summary.csv")
    month_means = (traj.groupby(["event_type", "start_height_m_agl", "month"])["resid_frac_ns__dust_source"]
                   .mean().reset_index())

    fig = plt.figure(figsize=(11.0, 8.2), dpi=200)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.16)

    vmax = max(np.percentile(g[g > 0], 99) if np.any(g > 0) else 1 for g in grids.values())
    lon_c = 0.5 * (LON_EDGES[:-1] + LON_EDGES[1:])
    lat_c = 0.5 * (LAT_EDGES[:-1] + LAT_EDGES[1:])
    mesh = None
    for i, et in enumerate(EVENT_ORDER):
        ax = fig.add_subplot(gs[0, i])
        mesh = ax.pcolormesh(LON_EDGES, LAT_EDGES, grids[et], cmap="magma_r",
                             vmin=0, vmax=vmax, shading="flat")
        for lon0, lon1, lat0, lat1, label in REGION_BOXES:
            ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0,
                                   fill=False, edgecolor="#0072B2", lw=1.1, ls="--"))
        ax.plot(DUSHANBE_LON, DUSHANBE_LAT, marker="*", color="#00A000",
                markersize=13, markeredgecolor="k", markeredgewidth=0.5)
        ax.set_title(EVENT_TITLES[et], fontsize=10, loc="left")
        ax.set_xlim(40, 95)
        ax.set_ylim(25, 50)
        ax.set_xlabel("longitude (E)")
        if i == 0:
            ax.set_ylabel("latitude (N)")
        ax.tick_params(labelsize=8)
    cbar = fig.colorbar(mesh, ax=fig.axes[:3], fraction=0.025, pad=0.02)
    cbar.set_label("near-surface residence density (fraction of trajectory-hours per cell)", fontsize=8)

    # Panel d: by-height dust-source residence gradient
    axd = fig.add_subplot(gs[1, :])
    heights = sorted(by_height["release_height_m_agl"].unique())
    x = np.arange(len(EVENT_ORDER))
    width = 0.26
    colors = {500: "#D55E00", 1500: "#E69F00", 3000: "#56B4E9"}
    for j, hgt in enumerate(heights):
        vals, los, his = [], [], []
        for et in EVENT_ORDER:
            row = by_height[(by_height["event_type"] == et) & (by_height["release_height_m_agl"] == hgt)].iloc[0]
            mean = float(row["ns_dust_source_resid_frac"])
            vals.append(mean * 100)
            los.append((mean - float(row["ns_dust_source_ci95_low"])) * 100)
            his.append((float(row["ns_dust_source_ci95_high"]) - mean) * 100)
        axd.bar(x + (j - 1) * width, vals, width, yerr=[los, his], capsize=3,
                color=colors.get(hgt, "#999999"), label=f"{hgt} m release", edgecolor="k", linewidth=0.4)
        jitter = np.random.default_rng(1)
        for i, et in enumerate(EVENT_ORDER):
            pts = month_means[(month_means["event_type"] == et) & (month_means["start_height_m_agl"] == hgt)]
            pts = pts["resid_frac_ns__dust_source"].to_numpy(dtype=float) * 100
            assert len(pts) == 10, f"expected ten event months for {et} at {hgt} m"
            assert abs(pts.mean() - vals[i]) < 1e-9, "point mean must equal the plotted class mean"
            axd.scatter(x[i] + (j - 1) * width + jitter.uniform(-0.28, 0.28, len(pts)) * width, pts,
                        s=9, facecolor="white", edgecolor="k", linewidth=0.6, zorder=3)
    axd.set_xticks(x)
    axd.set_xticklabels(["Elevated dust\ntransport", "Mixed\ndust-pollution", "Near-surface\nstagnation"], fontsize=9)
    axd.set_ylabel("near-surface dust-source\nresidence (%)", fontsize=9)
    axd.set_title("d  Near-surface dust-source residence by event class and release height", fontsize=10, loc="left")
    axd.set_ylim(0, 1.2 * month_means["resid_frac_ns__dust_source"].max() * 100)
    axd.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    axd.grid(axis="y", alpha=0.25)

    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    # self-check: file exists and is non-trivial
    assert OUT.exists() and OUT.stat().st_size > 50_000, "figure not written"
    print("self-check passed")


if __name__ == "__main__":
    main()
