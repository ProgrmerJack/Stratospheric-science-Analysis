from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
IMPACT_DIR = TABLE_DIR / "impacts"
VALIDATION_DIR = TABLE_DIR / "validation"
CHART_DIR = BASE_DIR / "outputs" / "charts"

PM_PATH = IMPACT_DIR / "openaq_pm25_exposure_city_monthly.csv"
REGIME_PATH = TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv"
VERTICAL_PATH = VALIDATION_DIR / "caliop_vertical_regime_monthly.csv"
LATENT_PATH = VALIDATION_DIR / "latent_regime_monthly.csv"

SCORES_OUT = VALIDATION_DIR / "pm_prediction_model_scores.csv"
COEFFICIENTS_OUT = VALIDATION_DIR / "pm_prediction_feature_coefficients.csv"
CALIBRATION_OUT = VALIDATION_DIR / "pm_prediction_exceedance_calibration.csv"
PREDICTIONS_OUT = VALIDATION_DIR / "pm_prediction_cross_validated_predictions.csv"
FIGURE_OUT = CHART_DIR / "pm_prediction_validation.png"
FIGURE_PDF_OUT = CHART_DIR / "pm_prediction_validation.pdf"

AEROSOL_FEATURES = [
    "regional_TOTEXTTAU",
    "regional_DUEXTTAU",
    "merra_dust_fraction",
    "merra_fine_fraction",
]
MET_FEATURES = [
    "theta_gradient_med",
    "era5_dushanbe_blh_m",
    "era5_dushanbe_wind10_ms",
    "era5_dushanbe_total_precipitation_m",
]
VERTICAL_FEATURES = [
    "dust_plus_polluted_dust_center_altitude_km",
    "dust_plus_polluted_dust_near_surface_fraction_0_2km",
    "dust_plus_polluted_dust_free_troposphere_fraction_2_5km",
    "dust_plus_polluted_dust_elevated_fraction_gt_5km",
    "dust_plus_polluted_dust_above_blh_fraction",
    "max_posterior_probability",
    "classification_entropy",
]

MODEL_SPECS = {
    "aerosol_column": {
        "numeric": AEROSOL_FEATURES,
        "categorical": ["city"],
    },
    "meteorology": {
        "numeric": MET_FEATURES,
        "categorical": ["city"],
    },
    "aerosol_meteorology": {
        "numeric": AEROSOL_FEATURES + MET_FEATURES,
        "categorical": ["city"],
    },
    "aerosol_meteorology_vertical_regime": {
        "numeric": AEROSOL_FEATURES + MET_FEATURES + VERTICAL_FEATURES,
        "categorical": ["city", "regime", "latent_regime_name"],
    },
}


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def pipeline(numeric_features: list[str], categorical_features: list[str], task: str) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_one_hot_encoder())])
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, categorical_features),
        ],
        remainder="drop",
    )
    model = Ridge(alpha=1.0) if task == "regression" else LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("preprocess", preprocess), ("model", model)])


def available(items: list[str], df: pd.DataFrame) -> list[str]:
    return [item for item in items if item in df.columns]


def load_data() -> pd.DataFrame:
    pm = pd.read_csv(PM_PATH)
    regimes = pd.read_csv(REGIME_PATH)
    if pm.duplicated(["city", "month"]).any() or regimes["month"].duplicated().any():
        raise ValueError("Duplicate city-month or regime month would multiply observations")
    keep = ["month", "regime", *AEROSOL_FEATURES, *MET_FEATURES]
    keep = [column for column in keep if column in regimes.columns]
    df = pm.merge(regimes[keep], on="month", how="left", suffixes=("", "_regime_table"))
    if "regime_regime_table" in df:
        df["regime"] = df["regime"].fillna(df["regime_regime_table"])
        df = df.drop(columns=["regime_regime_table"])

    if VERTICAL_PATH.exists():
        vertical = pd.read_csv(VERTICAL_PATH)
        v_keep = ["month", *VERTICAL_FEATURES]
        v_keep = [column for column in v_keep if column in vertical.columns]
        df = df.merge(vertical[v_keep], on="month", how="left")

    if LATENT_PATH.exists():
        latent = pd.read_csv(LATENT_PATH)
        l_keep = [
            "month",
            "latent_regime_id",
            "latent_regime_name",
            "max_posterior_probability",
            "classification_entropy",
        ]
        l_keep.extend([column for column in latent.columns if column.startswith("latent_regime_") and column.endswith("_posterior_probability")])
        l_keep = [column for column in l_keep if column in latent.columns]
        df = df.merge(latent[l_keep], on="month", how="left", suffixes=("", "_latent"))
        for column in ["max_posterior_probability", "classification_entropy"]:
            latent_col = f"{column}_latent"
            if latent_col in df:
                df[column] = df[column].fillna(df[latent_col])
                df = df.drop(columns=[latent_col])

    date = pd.to_datetime(df["month"])
    df["year"] = date.dt.year
    df["calendar_month"] = date.dt.month
    return df.sort_values(["month", "city"]).reset_index(drop=True)


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / denom) if denom > 0 else np.nan
    return {"rmse": rmse, "mae": mae, "r2": r2}


def classification_scores(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    has_two_classes = len(np.unique(y_true)) == 2
    return {
        "auc": float(roc_auc_score(y_true, y_prob)) if has_two_classes else np.nan,
        "average_precision": float(average_precision_score(y_true, y_prob)) if has_two_classes else np.nan,
        "brier": float(brier_score_loss(y_true, y_prob)) if has_two_classes else np.nan,
    }


def cross_validated_predictions(
    df: pd.DataFrame,
    model_name: str,
    spec: dict[str, list[str]],
    task: str,
    cv_name: str,
    target: str,
    group_column: str,
) -> tuple[pd.DataFrame, dict[str, float | str | int]]:
    numeric = available(spec["numeric"], df)
    categorical = available(spec["categorical"], df)
    cols = [target, group_column, *numeric, *categorical]
    sub = df.dropna(subset=[target, group_column]).copy()
    if len(sub) < 20 or sub[group_column].nunique() < 2:
        return pd.DataFrame(), {
            "model": model_name,
            "task": task,
            "cv": cv_name,
            "target": target,
            "n": len(sub),
            "groups": int(sub[group_column].nunique()) if len(sub) else 0,
        }
    logo = LeaveOneGroupOut()
    rows = []
    x = sub[numeric + categorical]
    y = sub[target].astype(float if task == "regression" else int).to_numpy()
    groups = sub[group_column].to_numpy()
    pm = sub["pm25_ugm3"].astype(float).to_numpy()
    cal = sub["calendar_month"].to_numpy()
    city = sub["city"].to_numpy()
    for fold, (train_idx, test_idx) in enumerate(logo.split(x, y, groups)):
        # ---- fold-local target (no outcome-normalization leakage) ----
        # The regression target is a PM anomaly relative to a city calendar-month
        # climatology; that climatology must be estimated from TRAINING data only.
        # year-blocked: subtract climatology from the training years of each city.
        # city-held-out: a new city has no training climatology, so predict ABSOLUTE
        # PM -- a fully out-of-city test. Classification (absolute 15 ug/m3 screen)
        # needs no climatology and is unchanged.
        if task == "regression" and cv_name == "year_blocked":
            tr = pd.DataFrame({"city": city[train_idx], "cal": cal[train_idx], "pm": pm[train_idx]})
            clim = tr.groupby(["city", "cal"])["pm"].mean()
            base = np.array([clim.get((c, m), np.nan) for c, m in zip(city, cal)])
            y_fold = pm - base
            target_name = "pm25_anom_ugm3_foldlocal"
        elif task == "regression":  # city_held_out -> absolute PM
            y_fold = pm.copy()
            target_name = "pm25_ugm3_absolute"
        else:
            y_fold = y.astype(float)
            target_name = target
        y_train, y_test = y_fold[train_idx], y_fold[test_idx]
        if task == "classification" and len(np.unique(y_train[~np.isnan(y_train)])) < 2:
            continue
        tr_ok = np.isfinite(y_train)
        if tr_ok.sum() < 10:
            continue
        estimator = pipeline(numeric, categorical, task)
        estimator.fit(x.iloc[train_idx][tr_ok], y_train[tr_ok])
        if task == "regression":
            pred = estimator.predict(x.iloc[test_idx])
        else:
            pred = estimator.predict_proba(x.iloc[test_idx])[:, 1]
        fold_rows = sub.iloc[test_idx][["city", "month", "year", "regime", "pm25_ugm3", "pm25_anom_ugm3", "monthly_mean_gt15_screen"]].copy()
        fold_rows["model"] = model_name
        fold_rows["task"] = task
        fold_rows["cv"] = cv_name
        fold_rows["target"] = target
        fold_rows["target_name"] = target_name
        fold_rows["target_local"] = y_test
        fold_rows["fold"] = fold
        fold_rows["prediction"] = pred
        rows.append(fold_rows)
    predictions = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not predictions.empty:
        predictions = predictions[np.isfinite(predictions["target_local"].astype(float))]
    score = {
        "model": model_name,
        "task": task,
        "cv": cv_name,
        "target": target,
        "n": int(len(predictions)),
        "groups": int(sub[group_column].nunique()),
        "numeric_features": ",".join(numeric),
        "categorical_features": ",".join(categorical),
    }
    if predictions.empty:
        return predictions, score
    score["target_local"] = predictions["target_name"].iloc[0]
    y_true = predictions["target_local"].astype(float if task == "regression" else int).to_numpy()
    y_pred = predictions["prediction"].astype(float).to_numpy()
    if task == "regression":
        score.update(regression_scores(y_true, y_pred))
    else:
        score.update(classification_scores(y_true, y_pred))
    return predictions, score


def add_improvement_columns(scores: pd.DataFrame) -> pd.DataFrame:
    out = scores.copy()
    out["rmse_change_vs_aerosol_column_percent"] = np.nan
    out["auc_change_vs_aerosol_column"] = np.nan
    for (task, cv, target), group in out.groupby(["task", "cv", "target"]):
        base = group[group["model"].eq("aerosol_column")]
        if base.empty:
            continue
        base_idx = base.index[0]
        if task == "regression" and pd.notna(out.loc[base_idx, "rmse"]):
            base_rmse = out.loc[base_idx, "rmse"]
            idx = group.index
            out.loc[idx, "rmse_change_vs_aerosol_column_percent"] = 100.0 * (out.loc[idx, "rmse"] - base_rmse) / base_rmse
        if task == "classification" and pd.notna(out.loc[base_idx, "auc"]):
            base_auc = out.loc[base_idx, "auc"]
            idx = group.index
            out.loc[idx, "auc_change_vs_aerosol_column"] = out.loc[idx, "auc"] - base_auc
    return out


def paired_rmse_decomposition(predictions: pd.DataFrame, reps: int = 5000, seed: int = 20260922) -> pd.DataFrame:
    """Paired cluster bootstrap of fixed held-out predictions (not a refit CI).

    Each contrast uses identical city-months and the same aerosol-only denominator.
    City resampling has only four independent cities and is descriptive.
    """
    names = ["aerosol_column", "aerosol_meteorology", "aerosol_meteorology_vertical_regime"]
    rows = []
    rng = np.random.default_rng(seed)
    for cv, group in predictions.query("task == 'regression'").groupby("cv"):
        group = group[group["model"].isin(names)]
        keys = ["city", "month", "year", "fold"]
        if group.duplicated(keys + ["model"]).any():
            raise ValueError("Duplicate held-out prediction")
        target_counts = group.groupby(keys)["target_local"].nunique()
        if (target_counts != 1).any():
            raise ValueError("Models must have identical held-out targets")
        wide = group.pivot(index=keys, columns="model", values="prediction")
        if any(name not in wide for name in names) or wide[names].isna().any().any():
            raise ValueError("Nested models must predict exactly the same observations")
        y = group.groupby(keys)["target_local"].first().reindex(wide.index).to_numpy()
        err = (wide[names].to_numpy() - y[:, None]) ** 2
        labels = wide.index.get_level_values("city" if cv == "city_held_out" else "year")
        levels = sorted(set(labels))
        if len(levels) < 2:
            raise ValueError("At least two held-out groups required")
        sums = np.array([err[labels == level].sum(axis=0) for level in levels])
        counts = np.array([(labels == level).sum() for level in levels])
        draws = rng.integers(len(levels), size=(reps, len(levels)))
        boot = np.sqrt(sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None])
        point = np.sqrt(err.mean(axis=0))
        for label, left, right in [("meteorology_added", 0, 1), ("vertical_regime_added", 1, 2), ("total_added", 0, 2)]:
            delta = boot[:, left] - boot[:, right]
            share = 100 * delta / boot[:, 0]
            rows.append({"cv": cv, "contrast": label, "n": len(wide), "groups": len(levels),
                         "rmse_before": point[left], "rmse_after": point[right],
                         "rmse_reduction": point[left] - point[right],
                         "reduction_ci95_low": np.quantile(delta, .025), "reduction_ci95_high": np.quantile(delta, .975),
                         "reduction_percent_aerosol_baseline": 100 * (point[left] - point[right]) / point[0],
                         "percent_ci95_low": np.quantile(share, .025), "percent_ci95_high": np.quantile(share, .975),
                         "uncertainty": "paired held-out-group bootstrap of fixed predictions",
                         "feature_status": "legacy vertical metrics and full-record regime/GMM preprocessing"})
    return pd.DataFrame(rows)


def total_improvement_bootstrap(predictions: pd.DataFrame, reps: int = 10000, seed: int = 20260923) -> pd.DataFrame:
    """Full-model RMSE improvement over aerosol columns, with two paired bootstraps of fixed predictions.

    Observation bootstrap resamples city-months; city-block bootstrap resamples the four cities
    (only 35 distinct resamples, so descriptive). A separate RNG keeps the decomposition draws unchanged.
    """
    rng = np.random.default_rng(seed)
    rows = []
    keys = ["city", "month", "year", "fold"]
    for cv, group in predictions.query("task == 'regression'").groupby("cv"):
        wide = group.pivot(index=keys, columns="model", values="prediction")
        y = group.groupby(keys)["target_local"].first().reindex(wide.index).to_numpy()
        e0 = (wide["aerosol_column"].to_numpy() - y) ** 2
        e1 = (wide["aerosol_meteorology_vertical_regime"].to_numpy() - y) ** 2
        rmse0, rmse1 = np.sqrt(e0.mean()), np.sqrt(e1.mean())
        idx = rng.integers(len(y), size=(reps, len(y)))
        b0, b1 = np.sqrt(e0[idx].mean(axis=1)), np.sqrt(e1[idx].mean(axis=1))
        obs = 100 * (b0 - b1) / b0
        cities = wide.index.get_level_values("city")
        levels = sorted(set(cities))
        sums = np.array([[e0[cities == c].sum(), e1[cities == c].sum()] for c in levels])
        counts = np.array([(cities == c).sum() for c in levels])
        draws = rng.integers(len(levels), size=(reps, len(levels)))
        c = np.sqrt(sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None])
        block = 100 * (c[:, 0] - c[:, 1]) / c[:, 0]
        rows.append({"cv": cv, "target": group["target_name"].iloc[0], "n": len(y),
                     "rmse_aerosol": rmse0, "rmse_full": rmse1, "pct_improvement": 100 * (rmse0 - rmse1) / rmse0,
                     "obs_ci95_low": np.quantile(obs, .025), "obs_ci95_high": np.quantile(obs, .975),
                     "cityblock_ci95_low": np.quantile(block, .025), "cityblock_ci95_high": np.quantile(block, .975),
                     "P_gt0_obs": (obs > 0).mean(), "P_gt0_cb": (block > 0).mean()})
    return pd.DataFrame(rows)


def fit_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, spec in MODEL_SPECS.items():
        numeric = available(spec["numeric"], df)
        categorical = available(spec["categorical"], df)
        target = "pm25_anom_ugm3"
        sub = df.dropna(subset=[target]).copy()
        if len(sub) < 20:
            continue
        estimator = pipeline(numeric, categorical, "regression")
        estimator.fit(sub[numeric + categorical], sub[target].astype(float))
        names = estimator.named_steps["preprocess"].get_feature_names_out()
        coefs = estimator.named_steps["model"].coef_
        for name, coef in zip(names, coefs):
            rows.append({"model": model_name, "target": target, "feature": name, "coefficient": float(coef)})
    return pd.DataFrame(rows).assign(abs_coefficient=lambda d: d["coefficient"].abs()).sort_values(
        ["model", "abs_coefficient"], ascending=[True, False]
    )


def calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    sub = predictions[
        predictions["task"].eq("classification") & predictions["cv"].eq("year_blocked")
    ].copy()
    rows = []
    for model, group in sub.groupby("model"):
        if len(group) < 20:
            continue
        group = group.sort_values("prediction").copy()
        group["bin"] = pd.qcut(group["prediction"].rank(method="first"), q=min(10, len(group)), labels=False)
        for bin_id, bin_group in group.groupby("bin"):
            rows.append(
                {
                    "model": model,
                    "bin": int(bin_id),
                    "n": int(len(bin_group)),
                    "mean_predicted_probability": float(bin_group["prediction"].mean()),
                    "observed_exceedance_fraction": float(bin_group["monthly_mean_gt15_screen"].mean()),
                }
            )
    return pd.DataFrame(rows)


def plot(scores: pd.DataFrame, predictions: pd.DataFrame, calibration_df: pd.DataFrame) -> None:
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
    model_order = ["aerosol_column", "meteorology", "aerosol_meteorology", "aerosol_meteorology_vertical_regime"]
    model_labels = ["Aerosol", "Meteorology", "Aerosol + met", "Aerosol + met + vertical/regime"]
    colors = ["#4C78A8", "#F58518", "#B279A2", "#72B7B2"]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8), dpi=300, constrained_layout=True)
    axes = axes.ravel()

    for ax, cv_name, title in [
        (axes[0], "year_blocked", "PM2.5 anomaly prediction by held-out year"),
        (axes[1], "city_held_out", "Absolute PM2.5 prediction by held-out city"),
    ]:
        sub = scores[(scores["task"].eq("regression")) & (scores["cv"].eq(cv_name))].set_index("model").reindex(model_order)
        ax.bar(np.arange(len(model_order)), sub["rmse"], color=colors)
        ax.set_xticks(np.arange(len(model_order)))
        ax.set_xticklabels(model_labels, rotation=25, ha="right")
        ax.set_ylabel("RMSE ($\\mu$g m$^{-3}$)")
        ax.set_title(title)

    sub = scores[(scores["task"].eq("classification")) & (scores["cv"].eq("year_blocked"))].set_index("model").reindex(model_order)
    axes[2].bar(np.arange(len(model_order)), sub["auc"], color=colors)
    axes[2].set_xticks(np.arange(len(model_order)))
    axes[2].set_xticklabels(model_labels, rotation=25, ha="right")
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("AUC")
    axes[2].set_title("Exceedance prediction by held-out year")

    for model, group in calibration_df.groupby("model"):
        if model not in model_order:
            continue
        label = model_labels[model_order.index(model)]
        color = colors[model_order.index(model)]
        axes[3].plot(
            group["mean_predicted_probability"],
            group["observed_exceedance_fraction"],
            marker="o",
            linewidth=1.2,
            color=color,
            label=label,
        )
    axes[3].plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle="--")
    axes[3].set_xlim(0, 1)
    axes[3].set_ylim(0, 1)
    axes[3].set_xlabel("Predicted probability")
    axes[3].set_ylabel("Observed fraction")
    axes[3].set_title("Year-blocked calibration")
    axes[3].legend(frameon=False, fontsize=6)

    for idx, ax in enumerate(axes):
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.14, 1.04, chr(97 + idx), transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def self_check(scores: pd.DataFrame, predictions: pd.DataFrame) -> None:
    assert not scores.empty
    assert scores["model"].nunique() >= 3
    assert predictions["model"].nunique() >= 3
    assert scores["cv"].nunique() >= 2
    for path in (SCORES_OUT, COEFFICIENTS_OUT, CALIBRATION_OUT, PREDICTIONS_OUT, FIGURE_OUT, FIGURE_PDF_OUT):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    prediction_frames = []
    score_rows = []
    for model_name, spec in MODEL_SPECS.items():
        for task, target in [
            ("regression", "pm25_anom_ugm3"),
            ("classification", "monthly_mean_gt15_screen"),
        ]:
            for cv_name, group_col in [("year_blocked", "year"), ("city_held_out", "city")]:
                predictions, score = cross_validated_predictions(df, model_name, spec, task, cv_name, target, group_col)
                prediction_frames.append(predictions)
                score_rows.append(score)
    predictions = pd.concat([frame for frame in prediction_frames if not frame.empty], ignore_index=True)
    scores = add_improvement_columns(pd.DataFrame(score_rows))
    coefficients = fit_coefficients(df)
    calibration_df = calibration(predictions)

    scores.to_csv(SCORES_OUT, index=False)
    coefficients.to_csv(COEFFICIENTS_OUT, index=False)
    calibration_df.to_csv(CALIBRATION_OUT, index=False)
    predictions.to_csv(PREDICTIONS_OUT, index=False)
    paired_rmse_decomposition(predictions).to_csv(SCORES_OUT.parent / "pm_prediction_rmse_decomposition.csv", index=False)
    total_improvement_bootstrap(predictions).to_csv(SCORES_OUT.parent / "pm_prediction_improvement_bootstrap_ci.csv", index=False)
    plot(scores, predictions, calibration_df)
    self_check(scores, predictions)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    from reproducibility import write_run_record
    main()
    write_run_record(VALIDATION_DIR / "pm_prediction_validation.run.json", [PM_PATH, REGIME_PATH, VERTICAL_PATH, LATENT_PATH, Path(__file__)],
                     seed=20260922, specification="Nested aerosol / aerosol+meteorology / aerosol+meteorology+vertical-regime ridge models on identical rows and folds; 5000 paired held-out-group bootstrap draws for the RMSE decomposition.")
