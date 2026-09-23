"""Figure: independent GEOS-Chem Classic dust comparison against MERRA-2 and CALIOP.

Panel (a): the GEOS-Chem domain-mean dust volume-mixing-ratio profile over Central
Asia (July 2019), with the dust mass-weighted centre-of-mass altitude of GEOS-Chem,
CALIOP and MERRA-2 3D marked, all above sea level. Panel (b): dust centre altitude and
near-surface (0-2 km) fraction across the three products. GEOS-Chem and MERRA-2 values are
mass-weighted; the CALIOP value is an occurrence-weighted index on nominal bins and is not
a mass centroid.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TAB = BASE_DIR / "outputs" / "tables" / "impacts"
CHART_DIR = BASE_DIR / "outputs" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
OUT = CHART_DIR / "geoschem_dust_comparison.png"

COLORS = {"GEOS-Chem": "#009E73", "CALIOP": "#0072B2", "MERRA-2 3D": "#D55E00"}


def comparison_values() -> tuple[float, ...]:
    """Centre altitudes (km AMSL) and 0-2 km fractions from geoschem_dust_comparison.csv."""
    table = pd.read_csv(TAB / "geoschem_dust_comparison.csv")
    def ref(metric, source_prefix):
        row = table[table.metric.eq(metric) & table.reference_source.str.startswith(source_prefix)]
        if len(row) != 1:
            raise ValueError(f"Expected one {metric} row for {source_prefix}")
        return float(row.geoschem_value.iloc[0]), float(row.reference_value.iloc[0])
    gc_center, caliop_center = ref("dust_center_altitude_km_domain", "CALIOP")
    _, merra_center = ref("dust_center_altitude_km_domain", "MERRA-2")
    gc_f02, caliop_f02 = ref("dust_near_surface_frac_0_2km_domain", "CALIOP")
    _, merra_f02 = ref("dust_near_surface_frac_0_2km_domain", "MERRA-2")
    return gc_center, caliop_center, merra_center, gc_f02, caliop_f02, merra_f02


def main() -> None:
    GC_CENTER, CALIOP_CENTER, MERRA_CENTER, GC_F02, CALIOP_F02, MERRA_F02 = comparison_values()
    prof = pd.read_csv(TAB / "geoschem_dust_vertical_profile.csv")
    z = prof["altitude_km_asl"].values
    vmr = prof["dust_vmr_domain_mean"].values * 1e9      # -> nmol/mol for readability
    keep = (z >= 0.5) & (z <= 8.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax = axes[0]
    ax.plot(vmr[keep], z[keep], color=COLORS["GEOS-Chem"], lw=2.0, label="GEOS-Chem dust profile")
    for name, zc in (("GEOS-Chem", GC_CENTER), ("CALIOP", CALIOP_CENTER), ("MERRA-2 3D", MERRA_CENTER)):
        ax.axhline(zc, color=COLORS[name], ls="--", lw=1.4, label=f"{name} centroid {zc:.2f} km")
    ax.set_xlabel("GEOS-Chem dust mixing ratio (nmol mol$^{-1}$)")
    ax.set_ylabel("altitude (km, ASL)")
    ax.set_ylim(0.5, 8.0)
    ax.set_title("a  Dust vertical profile and centre altitude", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    prods = ["GEOS-Chem", "CALIOP", "MERRA-2 3D"]
    centers = [GC_CENTER, CALIOP_CENTER, MERRA_CENTER]
    f02 = [GC_F02, CALIOP_F02, MERRA_F02]
    x = np.arange(len(prods))
    ax.bar(x - 0.2, centers, 0.38, color=[COLORS[p] for p in prods], edgecolor="k", linewidth=0.4)
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, f02, 0.38, color=[COLORS[p] for p in prods], edgecolor="k", linewidth=0.4, hatch="//", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(prods, fontsize=9)
    ax.set_ylabel("vertical-centroid altitude (km, ASL)")
    ax2.set_ylabel("0-2 km near-surface fraction (ASL)")
    ax.set_ylim(0, 3.6)
    ax2.set_ylim(0, 0.8)
    ax.set_title("b  Centre altitude and near-surface fraction", fontsize=10, loc="left")
    # combined legend proxy
    ax.bar(np.nan, np.nan, color="0.5", edgecolor="k", label="centre altitude (left)")
    ax.bar(np.nan, np.nan, color="0.5", edgecolor="k", hatch="//", label="0-2 km fraction (right)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Independent GEOS-Chem Classic dust comparison over Central Asia (July 2019, coarse-dust regime)",
                 fontsize=11, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    assert OUT.exists() and OUT.stat().st_size > 40_000
    print("self-check passed")


if __name__ == "__main__":
    main()
