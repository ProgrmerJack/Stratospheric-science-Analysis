from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
REGIME_PATH = TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv"
VALIDATION_DIR = TABLE_DIR / "validation"
CHART_DIR = BASE_DIR / "outputs" / "charts"

SELECTION_OUT = VALIDATION_DIR / "latent_regime_model_selection.csv"
MONTHLY_OUT = VALIDATION_DIR / "latent_regime_monthly.csv"
CENTROIDS_OUT = VALIDATION_DIR / "latent_regime_centroids.csv"
TRANSITION_OUT = VALIDATION_DIR / "latent_regime_transition_matrix.csv"
CROSSTAB_OUT = VALIDATION_DIR / "latent_regime_hand_classifier_crosstab.csv"
TRENDS_OUT = VALIDATION_DIR / "latent_regime_occupancy_trends.csv"
LEVELS_COMPARISON_OUT = VALIDATION_DIR / "latent_regime_levels_comparison.csv"
LEVELS_CROSSTAB_OUT = VALIDATION_DIR / "latent_regime_levels_crosstab.csv"
FIGURE_OUT = CHART_DIR / "latent_regime_model.png"
FIGURE_PDF_OUT = CHART_DIR / "latent_regime_model.pdf"

CORE_FEATURES = [
    "theta_gradient_med",
    "era5_dushanbe_blh_m",
    "era5_dushanbe_wind10_ms",
    "era5_dushanbe_total_precipitation_m",
    "regional_TOTEXTTAU",
    "regional_DUEXTTAU",
    "merra_dust_fraction",
    "merra_fine_fraction",
]
OPTIONAL_VALIDATION_FEATURES = [
    "aeronet_regional_fine_fraction_multisite",
    "regional_dust_aod",
    "regional_polluted_dust_aod",
    "regional_dust_detection_fraction_0_2km",
    "regional_dust_detection_fraction_2_5km",
    "regional_polluted_dust_detection_fraction_0_2km",
    "regional_polluted_dust_detection_fraction_2_5km",
]


def add_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    date = pd.to_datetime(out["month"])
    out["date"] = date
    out["year"] = date.dt.year
    out["calendar_month"] = date.dt.month
    out["decimal_year"] = date.dt.year + (date.dt.month - 0.5) / 12
    out["t_decade"] = (out["decimal_year"] - out["decimal_year"].min()) / 10
    return out.sort_values("date").reset_index(drop=True)


def add_anomalies(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    anomaly_cols = []
    for feature in features:
        if feature not in out:
            continue
        column = f"{feature}_anom"
        out[column] = out[feature] - out.groupby("calendar_month")[feature].transform("mean")
        anomaly_cols.append(column)
    return out, anomaly_cols


def fit_models(x: np.ndarray) -> tuple[pd.DataFrame, GaussianMixture]:
    rows = []
    best_model: GaussianMixture | None = None
    best_bic = np.inf
    for components in range(2, 8):
        model = GaussianMixture(
            n_components=components,
            covariance_type="full",
            reg_covar=1e-5,
            n_init=50,
            random_state=20260707,
        )
        model.fit(x)
        bic = model.bic(x)
        aic = model.aic(x)
        rows.append({"components": components, "bic": bic, "aic": aic, "converged": bool(model.converged_)})
        if bic < best_bic:
            best_bic = bic
            best_model = model
    assert best_model is not None
    return pd.DataFrame(rows), best_model


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    from scipy.stats import chi2_contingency
    table = pd.crosstab(a, b).to_numpy()
    chi2 = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def bootstrap_stability(x: np.ndarray, reference: np.ndarray, components: int, reps: int = 100,
                        seed: int = 20260922) -> tuple[float, float, float]:
    """ARI between the reported full-data partition and partitions from models refit on bootstrap samples."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(reps):
        sample = x[rng.integers(len(x), size=len(x))]
        model = GaussianMixture(components, covariance_type="full", reg_covar=1e-5, n_init=10,
                                random_state=int(rng.integers(1 << 31))).fit(sample)
        scores.append(adjusted_rand_score(reference, model.predict(x)))
    return float(np.median(scores)), float(np.quantile(scores, 0.05)), float(np.quantile(scores, 0.95))


def levels_comparison(df: pd.DataFrame, anomaly_features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Would a GMM on the same variables in levels make a better primary classifier?

    The rule-based classifier works on levels; the published GMM on calendar-month anomalies.
    Both GMM variants are compared with the rules and with the calendar, and their bootstrap
    stability is reported.
    """
    season = df["calendar_month"].map(lambda m: {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                                                 6: "JJA", 7: "JJA", 8: "JJA"}.get(m, "SON"))
    rows, crosstab_levels = [], None
    level_features = [f.removesuffix("_anom") for f in anomaly_features]
    for name, features in [("levels", level_features), ("calendar_month_anomalies", anomaly_features)]:
        transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        x = transformer.fit_transform(df[features])
        selection, model = fit_models(x)
        labels = pd.Series(model.predict(x), index=df.index)
        median, low, high = bootstrap_stability(x, labels.to_numpy(), model.n_components)
        rows.append({"input": name, "components_bic": int(model.n_components),
                     "ari_vs_rule_regimes": adjusted_rand_score(df["regime"], labels),
                     "cramers_v_vs_rule_regimes": cramers_v(df["regime"], labels),
                     "ari_vs_season": adjusted_rand_score(season, labels),
                     "cramers_v_vs_calendar_month": cramers_v(df["calendar_month"], labels),
                     "cramers_v_rules_vs_calendar_month": cramers_v(df["calendar_month"], df["regime"]),
                     "bootstrap_ari_median": median, "bootstrap_ari_p05": low, "bootstrap_ari_p95": high,
                     "smallest_component_months": int(labels.value_counts().min())})
        if name == "levels":
            crosstab_levels = pd.crosstab(df["regime"], labels.rename("levels_gmm_component"))
    return pd.DataFrame(rows), crosstab_levels.reset_index()


def descriptive_label(row: pd.Series, used_features: list[str], component: int) -> str:
    values = {feature.replace("_anom", ""): row.get(feature, 0.0) for feature in used_features}
    stability = values.get("theta_gradient_med", 0.0)
    blh = values.get("era5_dushanbe_blh_m", 0.0)
    wind = values.get("era5_dushanbe_wind10_ms", 0.0)
    dust = values.get("regional_DUEXTTAU", 0.0)
    total = values.get("regional_TOTEXTTAU", 0.0)
    fine = values.get("merra_fine_fraction", 0.0)
    if dust > 0 and stability > 0 and blh < 0:
        base = "mixed dust-stagnation anomaly"
    elif dust > 0 and (blh > 0 or wind > 0):
        base = "ventilated dust anomaly"
    elif fine > 0 and stability > 0:
        base = "fine-stagnation anomaly"
    elif total < 0 and dust < 0:
        base = "weak-aerosol anomaly"
    elif stability < 0 and blh > 0:
        base = "deep-mixing anomaly"
    else:
        base = "transition anomaly"
    return f"{base} {component}"


def centroids_table(
    model: GaussianMixture,
    transformer: Pipeline,
    used_features: list[str],
    original: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    centers = transformer.named_steps["scaler"].inverse_transform(model.means_)
    rows = []
    for component in range(model.n_components):
        row = {"latent_regime_id": component}
        for feature, value in zip(used_features, centers[component]):
            row[feature] = float(value)
        mask = labels == component
        row["months"] = int(mask.sum())
        row["mean_posterior_probability"] = float(probabilities[mask, component].mean()) if mask.any() else np.nan
        for feature in OPTIONAL_VALIDATION_FEATURES:
            if feature in original:
                row[f"{feature}_mean"] = float(original.loc[mask, feature].mean())
        rows.append(row)
    table = pd.DataFrame(rows)
    table["latent_regime_name"] = [descriptive_label(row, used_features, int(row["latent_regime_id"])) for _, row in table.iterrows()]
    return table


def transition_matrix(monthly: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    ids = sorted(monthly["latent_regime_id"].dropna().astype(int).unique())
    rows = []
    ordered = monthly.sort_values("date")
    current = ordered["latent_regime_id"].astype(int).to_numpy()
    for source in ids:
        mask = current[:-1] == source
        total = int(mask.sum())
        for target in ids:
            count = int(np.sum(mask & (current[1:] == target)))
            rows.append(
                {
                    "source_latent_regime_id": source,
                    "source_latent_regime_name": names[source],
                    "target_latent_regime_id": target,
                    "target_latent_regime_name": names[target],
                    "transitions": count,
                    "probability": count / total if total else np.nan,
                }
            )
    return pd.DataFrame(rows)


def occupancy_trends(monthly: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    rows = []
    months = pd.get_dummies(monthly["calendar_month"], prefix="month", drop_first=True, dtype=float)
    for latent_id, name in names.items():
        y = monthly["latent_regime_id"].eq(latent_id).astype(float)
        if y.nunique() < 2:
            rows.append(
                {
                    "latent_regime_id": latent_id,
                    "latent_regime_name": name,
                    "n": int(len(y)),
                    "slope_log_odds_per_decade": np.nan,
                    "odds_ratio_per_decade": np.nan,
                    "p_hac12": np.nan,
                    "start_probability": float(y.mean()),
                    "end_probability": float(y.mean()),
                    "change_probability": 0.0,
                }
            )
            continue
        x = sm.add_constant(pd.concat([monthly[["t_decade"]].astype(float), months], axis=1), has_constant="add")
        fit = sm.GLM(y, x, family=sm.families.Binomial()).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        start_x = x.copy()
        end_x = x.copy()
        start_x["t_decade"] = 0.0
        end_x["t_decade"] = float(monthly["t_decade"].max())
        start = float(fit.predict(start_x).mean())
        end = float(fit.predict(end_x).mean())
        rows.append(
            {
                "latent_regime_id": latent_id,
                "latent_regime_name": name,
                "n": int(len(y)),
                "slope_log_odds_per_decade": float(fit.params["t_decade"]),
                "odds_ratio_per_decade": float(np.exp(fit.params["t_decade"])),
                "p_hac12": float(fit.pvalues["t_decade"]),
                "start_probability": start,
                "end_probability": end,
                "change_probability": end - start,
            }
        )
    return pd.DataFrame(rows)


def crosstab(monthly: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    table = pd.crosstab(monthly["regime"], monthly["latent_regime_id"])
    rows = []
    for hand_regime in table.index:
        total = int(table.loc[hand_regime].sum())
        for latent_id in table.columns:
            count = int(table.loc[hand_regime, latent_id])
            rows.append(
                {
                    "hand_regime": hand_regime,
                    "latent_regime_id": int(latent_id),
                    "latent_regime_name": names[int(latent_id)],
                    "months": count,
                    "fraction_within_hand_regime": count / total if total else np.nan,
                }
            )
    return pd.DataFrame(rows)


def plot(selection: pd.DataFrame, monthly: pd.DataFrame, transition: pd.DataFrame, cross: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8), dpi=300, constrained_layout=True)
    axes = axes.ravel()
    axes[0].plot(selection["components"], selection["bic"], marker="o", label="BIC", color="#4C78A8")
    axes[0].plot(selection["components"], selection["aic"], marker="s", label="AIC", color="#F58518")
    axes[0].set_xlabel("Number of latent regimes")
    axes[0].set_ylabel("Information criterion")
    axes[0].set_title("Model selection")
    axes[0].legend(frameon=False)

    ids = sorted(monthly["latent_regime_id"].unique())
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(ids)))
    color_map = {latent_id: colors[idx] for idx, latent_id in enumerate(ids)}
    axes[1].scatter(
        monthly["date"],
        monthly["latent_regime_id"],
        c=[color_map[i] for i in monthly["latent_regime_id"]],
        s=14 + 42 * monthly["max_posterior_probability"],
        alpha=0.85,
        linewidths=0,
    )
    axes[1].set_yticks(ids)
    axes[1].set_yticklabels([str(i) for i in ids])
    axes[1].set_ylabel("Latent regime")
    axes[1].set_title("Monthly posterior assignment")

    matrix = transition.pivot(
        index="source_latent_regime_id", columns="target_latent_regime_id", values="probability"
    ).reindex(index=ids, columns=ids)
    im = axes[2].imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=1, cmap="Blues")
    axes[2].set_xticks(range(len(ids)))
    axes[2].set_yticks(range(len(ids)))
    axes[2].set_xticklabels(ids)
    axes[2].set_yticklabels(ids)
    axes[2].set_xlabel("Next month")
    axes[2].set_ylabel("Current month")
    axes[2].set_title("Transition probabilities")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    hand_order = [r for r in monthly["regime"].dropna().unique()]
    hand_order = sorted(hand_order)
    cross_matrix = cross.pivot(index="hand_regime", columns="latent_regime_id", values="fraction_within_hand_regime")
    cross_matrix = cross_matrix.reindex(index=hand_order, columns=ids)
    im2 = axes[3].imshow(cross_matrix.to_numpy(dtype=float), vmin=0, vmax=1, cmap="Purples")
    axes[3].set_xticks(range(len(ids)))
    axes[3].set_yticks(range(len(hand_order)))
    axes[3].set_xticklabels(ids)
    axes[3].set_yticklabels(hand_order)
    axes[3].set_xlabel("Latent regime")
    axes[3].set_title("Hand-classifier overlap")
    fig.colorbar(im2, ax=axes[3], fraction=0.046, pad=0.04)

    for idx, ax in enumerate(axes):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.14, 1.04, chr(97 + idx), transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def self_check(monthly: pd.DataFrame, selection: pd.DataFrame, transition: pd.DataFrame) -> None:
    assert len(monthly) >= 180
    assert selection["components"].nunique() == 6
    assert monthly["latent_regime_id"].nunique() >= 2
    assert monthly["max_posterior_probability"].between(0, 1).all()
    assert transition["probability"].notna().any()
    for path in (SELECTION_OUT, MONTHLY_OUT, CENTROIDS_OUT, TRANSITION_OUT, CROSSTAB_OUT, TRENDS_OUT, FIGURE_OUT, FIGURE_PDF_OUT):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    df = add_time(pd.read_csv(REGIME_PATH))
    df, used_features = add_anomalies(df, CORE_FEATURES)
    transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    x = transformer.fit_transform(df[used_features])
    selection, model = fit_models(x)
    probabilities = model.predict_proba(x)
    labels = probabilities.argmax(axis=1)
    centroids = centroids_table(model, transformer, used_features, df, labels, probabilities)
    names = dict(zip(centroids["latent_regime_id"].astype(int), centroids["latent_regime_name"]))

    monthly = df.copy()
    monthly["latent_regime_id"] = labels.astype(int)
    monthly["latent_regime_name"] = monthly["latent_regime_id"].map(names)
    monthly["max_posterior_probability"] = probabilities.max(axis=1)
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-300, 1.0)), axis=1)
    monthly["classification_entropy"] = entropy
    for component in range(model.n_components):
        monthly[f"latent_regime_{component}_posterior_probability"] = probabilities[:, component]
    monthly["hand_vs_latent_adjusted_rand_index"] = adjusted_rand_score(monthly["regime"], monthly["latent_regime_id"])

    transition = transition_matrix(monthly, names)
    cross = crosstab(monthly, names)
    trends = occupancy_trends(monthly, names)

    selection.to_csv(SELECTION_OUT, index=False)
    monthly.to_csv(MONTHLY_OUT, index=False)
    centroids.to_csv(CENTROIDS_OUT, index=False)
    transition.to_csv(TRANSITION_OUT, index=False)
    cross.to_csv(CROSSTAB_OUT, index=False)
    trends.to_csv(TRENDS_OUT, index=False)
    comparison, levels_cross = levels_comparison(df, used_features)
    comparison.to_csv(LEVELS_COMPARISON_OUT, index=False)
    levels_cross.to_csv(LEVELS_CROSSTAB_OUT, index=False)
    print(comparison.to_string(index=False))
    plot(selection, monthly, transition, cross)
    self_check(monthly, selection, transition)

    print(selection.to_string(index=False))
    print(centroids[["latent_regime_id", "latent_regime_name", "months", "mean_posterior_probability"]].to_string(index=False))
    print(trends.to_string(index=False))


if __name__ == "__main__":
    main()
