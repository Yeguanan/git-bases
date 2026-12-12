"""Reproduce the revised esophageal early-mortality analysis from the raw SEER CSV.

Run with Python 3.11+ and numpy, pandas, scipy, scikit-learn, statsmodels,
xgboost, matplotlib and joblib. All random operations use SEED. The original
export is read-only. Results are written alongside this script.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from harmonize_fields import harmonize, EXTRA_COLUMNS
from split_design import assign_split, training_oof_probabilities

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

SEED = 20261117
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "2004-2023食管部位肿瘤.csv"
OUT = Path(__file__).resolve().parent
DATA = OUT / "data_verified"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
MODELS = OUT / "models"
for folder in (DATA, TABLES, FIGURES, MODELS):
    folder.mkdir(exist_ok=True)

COL = {
    "age": "Age recode with single ages and 90+",
    "sex": "Sex",
    "year": "Year of diagnosis",
    "race": "Race and origin recode (NHW, NHB, NHAIAN, NHAPI, Hispanic)",
    "site": "Primary Site",
    "hist": "Histologic Type ICD-O-3",
    "behavior": "Behavior recode for analysis",
    "grade_old": "Grade Recode (thru 2017)",
    "grade_new": "Derived Summary Grade 2018 (2018+)",
    "confirm": "Diagnostic Confirmation",
    "summary_stage": "Combined Summary Stage with Expanded Regional Codes (2004+)",
    "s6": "Derived AJCC Stage Group, 6th ed (2004-2015)",
    "t6": "Derived AJCC T, 6th ed (2004-2015)",
    "n6": "Derived AJCC N, 6th ed (2004-2015)",
    "m6": "Derived AJCC M, 6th ed (2004-2015)",
    "s7": "Derived AJCC Stage Group, 7th ed (2010-2015)",
    "t7": "Derived AJCC T, 7th ed (2010-2015)",
    "n7": "Derived AJCC N, 7th ed (2010-2015)",
    "m7": "Derived AJCC M, 7th ed (2010-2015)",
    "s16": "7th Edition Stage Group Recode (2016-2017)",
    "t16": "Derived SEER Combined T (2016-2017)",
    "n16": "Derived SEER Combined N (2016-2017)",
    "m16": "Derived SEER Combined M (2016-2017)",
    "s8": "Derived EOD 2018 Stage Group Recode (2018+)",
    "t8": "Derived EOD 2018 T Recode (2018+)",
    "n8": "Derived EOD 2018 N Recode (2018+)",
    "m8": "Derived EOD 2018 M Recode (2018+)",
    "size_old": "Tumor Size Over Time Recode (1988+)",
    "size_new": "Tumor Size Summary (2016+)",
    "days": "Survival Days",
    "months": "Survival months",
    "flag": "Survival months flag",
    "vital": "Vital status recode (study cutoff used)",
    "seq": "Sequence number",
    "primary": "Primary by international rules",
    "report": "Type of Reporting Source",
    "marital": "Marital status at diagnosis",
    "income": "Median household income inflation adj to 2024",
    "urban": "Rural-Urban Continuum Code",
}


def broad_stage(s: pd.Series) -> pd.Series:
    text = s.str.strip().str.upper()
    roman = text.str.extract(r"^(IV|III|II|I)(?:[ABC]|NOS)?$", expand=False)
    numeric = text.str.extract(r"^([1-4])(?:[ABC]|NOS)?$", expand=False).map({"1": "I", "2": "II", "3": "III", "4": "IV"})
    return roman.fillna(numeric).fillna("Unknown")


def normalized_tnm(s: pd.Series, letter: str) -> pd.Series:
    text = s.str.strip().str.upper().str.replace(r"^[CP]", "", regex=True)
    text = text.where(text.str.match(rf"^{letter}[0-4X](?:[AB]|NOS)?$"), "Unknown")
    if letter == "M":
        text = text.replace({"M1A": "M1", "M1B": "M1"})
    return text


def extract_stage(raw: pd.DataFrame, out: pd.DataFrame) -> None:
    year = out["year"]
    source = pd.Series("Unknown", index=raw.index)
    stage = pd.Series("Unknown", index=raw.index)
    t = pd.Series("Unknown", index=raw.index)
    n = pd.Series("Unknown", index=raw.index)
    m = pd.Series("Unknown", index=raw.index)
    eras = [
        (year.between(2004, 2009), "6", "AJCC 6"),
        (year.between(2010, 2015), "7", "AJCC 7"),
        (year.between(2016, 2017), "16", "SEER AJCC 7 recode"),
        (year.between(2018, 2023), "8", "EOD 2018 stage recode"),
    ]
    for mask, suffix, label in eras:
        source.loc[mask] = label
        stage.loc[mask] = broad_stage(raw.loc[mask, COL["s" + suffix]])
        for target, key in ((t, "t"), (n, "n"), (m, "m")):
            target.loc[mask] = normalized_tnm(raw.loc[mask, COL[key + suffix]], key.upper())
    fallback = year.between(2010, 2015) & stage.eq("Unknown")
    stage6 = broad_stage(raw[COL["s6"]])
    fallback &= stage6.ne("Unknown")
    stage.loc[fallback] = stage6.loc[fallback]
    source.loc[fallback] = "AJCC 6 fallback in 2010-2015"
    for target, key in ((t, "t"), (n, "n"), (m, "m")):
        target.loc[fallback] = normalized_tnm(raw.loc[fallback, COL[key + "6"]], key.upper())
    out["stage"] = stage
    out["stage_source"] = source
    out["stage_raw"] = np.select(
        [year.between(2004, 2009), year.between(2010, 2015) & ~fallback, fallback, year.between(2016, 2017), year.between(2018, 2023)],
        [raw[COL["s6"]], raw[COL["s7"]], raw[COL["s6"]], raw[COL["s16"]], raw[COL["s8"]]], default="Unknown",
    )
    out["T"] = t
    out["N"] = n
    out["M"] = m
    out["stage_fallback"] = fallback


def prepare() -> pd.DataFrame:
    raw = pd.read_csv(SOURCE, usecols=list(dict.fromkeys(list(COL.values()) + EXTRA_COLUMNS)), dtype=str, keep_default_na=False, low_memory=False)
    d = pd.DataFrame(index=raw.index)
    d["record_id"] = np.arange(len(raw)) + 1
    d["year"] = pd.to_numeric(raw[COL["year"]], errors="coerce")
    d["age"] = pd.to_numeric(raw[COL["age"]].str.extract(r"(\d+)", expand=False), errors="coerce")
    d["sex"] = raw[COL["sex"]]
    race = raw[COL["race"]]
    d["race"] = np.select([race.eq("Non-Hispanic White"), race.eq("Non-Hispanic Black"), race.eq("Non-Hispanic Unknown Race")], ["White", "Black", "Unknown"], default="Other")
    marital = raw[COL["marital"]]
    d["marital"] = np.select([marital.isin(["Married (including common law)", "Unmarried or Domestic Partner"]), marital.isin(["Single (never married)", "Divorced", "Separated", "Widowed"])], ["Married/cohabiting", "Single/unmarried"], default="Unknown")
    income = raw[COL["income"]].str.extract(r"\$(\d{2,3}),000", expand=False).astype(float)
    d["income"] = np.select([income.lt(45), income.between(45, 74), income.ge(75)], ["<45,000", "45,000-74,999", ">=75,000"], default="Unknown")
    urban = raw[COL["urban"]]
    d["residence"] = np.select([urban.str.startswith("Counties in metropolitan areas"), urban.str.startswith("Nonmetropolitan counties")], ["Metropolitan", "Non-metropolitan"], default="Unknown")
    d["site"] = raw[COL["site"]].map({"150": "Cervical esophagus", "151": "Thoracic esophagus NOS", "152": "Abdominal esophagus", "153": "Upper third", "154": "Middle third", "155": "Lower third", "158": "Overlapping lesion", "159": "Esophagus NOS"}).fillna("Unknown")
    hist = pd.to_numeric(raw[COL["hist"]], errors="coerce")
    d["histology_code"] = hist
    d["histology"] = np.select([hist.between(8050, 8084), hist.between(8140, 8389) | hist.isin([8480, 8481, 8490, 8560, 8570, 8571, 8572, 8573, 8574, 8575, 8576])], ["Squamous cell carcinoma", "Adenocarcinoma"], default="Other histology")
    d["neuroendocrine_smallcell"] = hist.between(8013, 8015) | hist.between(8041, 8045) | hist.between(8240, 8249)
    grade = raw[COL["grade_new"]].where(raw[COL["grade_new"]].ne("Blank(s)"), raw[COL["grade_old"]]).str.lower()
    d["grade"] = np.select([grade.str.contains(r"category \(1\)|well differentiated", regex=True), grade.str.contains(r"category \(2\)|moderately differentiated", regex=True), grade.str.contains(r"category \(3\)|poorly differentiated|undifferentiated|anaplastic|grade iv", regex=True)], ["G1", "G2", "G3"], default="GX/unknown")
    extract_stage(raw, d)
    size = pd.to_numeric(raw[COL["size_new"]].where(raw[COL["size_new"]].ne("Blank(s)"), raw[COL["size_old"]]), errors="coerce")
    d["tumor_size_mm"] = size.where(size.between(1, 400))
    d["tumor_size_missing"] = d["tumor_size_mm"].isna().astype(int)
    d = harmonize(raw, d)
    d["survival_days"] = pd.to_numeric(raw[COL["days"]], errors="coerce")
    d["survival_months"] = pd.to_numeric(raw[COL["months"]], errors="coerce")
    d["survival_flag"] = raw[COL["flag"]]
    d["vital"] = raw[COL["vital"]]
    d["sequence"] = raw[COL["seq"]]
    d["exclusion_site"] = ~d["site_code"].isin(["C15.0", "C15.1", "C15.2", "C15.3", "C15.4", "C15.5", "C15.8", "C15.9"])
    d["exclusion_age"] = d["age"].lt(18) | d["age"].isna()
    d["exclusion_primary_rule"] = raw[COL["primary"]].ne("Yes")
    d["exclusion_prior_primary"] = ~raw[COL["seq"]].isin(["One primary only", "1st of 2 or more primaries"])
    in_situ_t = pd.Series(False, index=raw.index)
    for key in ("t6", "t7", "t16", "t8"):
        in_situ_t |= raw[COL[key]].str.upper().isin(["TIS", "PTIS", "CTIS"])
    d["exclusion_noninvasive"] = ~raw[COL["behavior"]].str.contains("Malignant", case=False) | raw[COL["summary_stage"]].str.contains("in situ", case=False) | d["stage_raw"].isin(["0", "0A", "0IS"]) | in_situ_t
    d["exclusion_nonhistologic"] = raw[COL["confirm"]].ne("Positive histology")
    d["exclusion_dco_autopsy"] = raw[COL["report"]].isin(["Death certificate only", "Autopsy only"])
    d["exclusion_incomplete_dates"] = ~d["survival_flag"].isin(["Complete dates are available and there are more than 0 days of survival", "Complete dates are available and there are 0 days of survival"])
    d["exclusion_missing_survival"] = (d["survival_days"].isna() | d["survival_days"].lt(0) | ~d["vital"].isin(["Alive", "Dead"]))
    d["exclusion_year"] = ~d["year"].between(2004, 2022)
    exclusion_cols = [c for c in d if c.startswith("exclusion_")]
    remaining = pd.Series(True, index=d.index)
    flow = [{"step": "Source records", "excluded": 0, "remaining": len(d)}]
    for col in exclusion_cols:
        excluded = int((remaining & d[col]).sum())
        remaining &= ~d[col]
        flow.append({"step": col, "excluded": excluded, "remaining": int(remaining.sum())})
    pd.DataFrame(flow).to_csv(TABLES / "cohort_flow.csv", index=False)
    d["base_eligible"] = remaining
    d.to_csv(DATA / "processed_with_stage_source.csv", index=False, encoding="utf-8-sig")
    stage_summary = d.loc[remaining].groupby([pd.cut(d.loc[remaining, "year"], [2003, 2009, 2015, 2017, 2022], labels=["2004-2009", "2010-2015", "2016-2017", "2018-2022"]), "stage_source", "stage"], observed=True).size().rename("n").reset_index()
    stage_summary.to_csv(TABLES / "stage_by_era_and_source.csv", index=False)
    d.loc[remaining & d["histology"].eq("Other histology"), "histology_code"].value_counts().rename_axis("ICDO3_histology").reset_index(name="n").to_csv(TABLES / "other_histology_codes.csv", index=False)
    return d


CATEGORICAL = ["sex", "race", "marital", "income", "residence", "site", "histology", "grade", "stage"]
NUMERIC = ["age", "tumor_size_mm", "tumor_size_missing"]
FEATURES = CATEGORICAL + NUMERIC


def preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [x for x in CATEGORICAL if x in features]
    transformers = [("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical)]
    if "age" in features:
        transformers.append(("age", Pipeline([("impute", SimpleImputer(strategy="median")), ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False))]), ["age"]))
    if "tumor_size_mm" in features:
        transformers.append(("size", Pipeline([("impute", SimpleImputer(strategy="median")), ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False))]), ["tumor_size_mm"]))
    if "tumor_size_missing" in features:
        transformers.append(("size_missing", "passthrough", ["tumor_size_missing"]))
    return ColumnTransformer(transformers, sparse_threshold=0)


def candidates(features: list[str]) -> dict[str, tuple[Pipeline, dict]]:
    def pipe(model):
        return Pipeline([("prep", preprocessor(features)), ("model", model)])
    return {
        "Logistic regression": (pipe(LogisticRegression(max_iter=1000)), {"model__C": [0.1, 1.0]}),
        "Random forest": (pipe(RandomForestClassifier(n_estimators=160, min_samples_leaf=10, n_jobs=2, random_state=SEED)), {"model__max_depth": [8, 14]}),
        "Extra Trees": (pipe(ExtraTreesClassifier(n_estimators=160, min_samples_leaf=10, n_jobs=2, random_state=SEED)), {"model__max_depth": [8, 14]}),
        "Gradient boosting": (pipe(GradientBoostingClassifier(n_estimators=100, random_state=SEED)), {"model__learning_rate": [0.04, 0.1]}),
        "Histogram gradient boosting": (pipe(HistGradientBoostingClassifier(max_iter=130, random_state=SEED)), {"model__max_leaf_nodes": [15, 31]}),
        "XGBoost": (pipe(XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.05, eval_metric="logloss", n_jobs=2, random_state=SEED)), {"model__min_child_weight": [3, 10]}),
        "Neural network": (Pipeline([("prep", preprocessor(features)), ("scale", StandardScaler()), ("model", MLPClassifier(hidden_layer_sizes=(32,), early_stopping=False, max_iter=250, random_state=SEED))]), {"model__alpha": [0.001, 0.01]}),
    }


def fit_calibration(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    x = np.column_stack([np.ones(len(z)), z])
    def objective(beta):
        eta = x @ beta
        return np.logaddexp(0, eta).sum() - y @ eta
    def gradient(beta):
        return x.T @ (expit(x @ beta) - y)
    result = minimize(objective, [0.0, 1.0], jac=gradient, method="BFGS", options={"gtol": 1e-5})
    beta = result.x
    weight = expit(x @ beta) * (1 - expit(x @ beta))
    information = x.T @ (x * weight[:, None])
    se = np.sqrt(np.diag(np.linalg.pinv(information)))
    return beta, se


def calibration(y: np.ndarray, p: np.ndarray) -> dict:
    beta, se = fit_calibration(y, p)
    return {"calibration_intercept": float(beta[0]), "intercept_low": float(beta[0] - 1.96 * se[0]), "intercept_high": float(beta[0] + 1.96 * se[0]), "calibration_slope": float(beta[1]), "slope_low": float(beta[1] - 1.96 * se[1]), "slope_high": float(beta[1] + 1.96 * se[1]), "oe_ratio": float(y.sum() / p.sum())}


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    positive = p >= threshold
    return float((positive & (y == 1)).mean() - (positive & (y == 0)).mean() * threshold / (1 - threshold))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"n": len(y), "events": int(y.sum()), "event_rate": float(y.mean()), "auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p)), "net_benefit_10pct": net_benefit(y, p, 0.1), **calibration(y, p)}


def bootstrap_comparison(y: np.ndarray, prediction: dict[str, np.ndarray], baseline: str = "Logistic regression", iterations: int = 250) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    sample_indices = [rng.integers(0, len(y), len(y)) for _ in range(iterations)]
    rows = []
    reference = prediction[baseline]
    for name, p in prediction.items():
        stats = []
        for ix in sample_indices:
            yy = y[ix]
            if yy.min() == yy.max():
                continue
            stats.append([roc_auc_score(yy, p[ix]) - roc_auc_score(yy, reference[ix]), brier_score_loss(yy, p[ix]) - brier_score_loss(yy, reference[ix]), net_benefit(yy, p[ix], 0.1) - net_benefit(yy, reference[ix], 0.1)])
        ar = np.asarray(stats)
        row = {"model_minus_logistic": name}
        observed = [roc_auc_score(y,p)-roc_auc_score(y,reference), brier_score_loss(y,p)-brier_score_loss(y,reference), net_benefit(y,p,0.1)-net_benefit(y,reference,0.1)]
        for j, label in enumerate(("auc", "brier", "net_benefit_10pct")):
            row[label + "_difference"] = float(observed[j])
            row[label + "_low"] = float(np.percentile(ar[:, j], 2.5))
            row[label + "_high"] = float(np.percentile(ar[:, j], 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_calibration(y: np.ndarray, predictions: dict[str, np.ndarray], horizon: int) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot([0, 0.4], [0, 0.4], color="black", linestyle="--", linewidth=1)
    for name in ("Logistic regression", "Random forest", "XGBoost"):
        p = predictions[name]
        bins = pd.qcut(p, q=20, duplicates="drop")
        x = pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
        ax.scatter(x.p, x.y, s=8, alpha=0.5)
        # Local linear tricube smoother, evaluated on a fixed probability grid.
        grid = np.linspace(0.005, 0.4, 100)
        smooth = []
        for target in grid:
            bandwidth = max(np.quantile(np.abs(p - target), 0.3), 0.01)
            distance = np.abs(p - target) / bandwidth
            weight = np.maximum(0, 1 - np.minimum(distance, 1) ** 3) ** 3
            design = np.column_stack([np.ones(len(p)), p - target])
            coefficient = np.linalg.lstsq(design * np.sqrt(weight[:, None]), y * np.sqrt(weight), rcond=None)[0]
            smooth.append(np.clip(coefficient[0], 0, 1))
        ax.plot(grid, smooth, label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed event proportion", xlim=(0, 0.4), ylim=(0, 0.4), title=f"{horizon}-day temporal calibration")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / f"calibration_{horizon}d.png", dpi=300)
    plt.close(fig)


def plot_decision_curve(y: np.ndarray, predictions: dict[str, np.ndarray], horizon: int) -> None:
    thresholds = np.linspace(0.02, 0.3, 80)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(thresholds, [net_benefit(y, predictions["Logistic regression"], t) for t in thresholds], label="Logistic regression", linewidth=2)
    for name in ("Random forest", "XGBoost"):
        ax.plot(thresholds, [net_benefit(y, predictions[name], t) for t in thresholds], label=name)
    ax.plot(thresholds, [y.mean() - (1 - y.mean()) * t / (1 - t) for t in thresholds], label="Treat all", linestyle="--")
    ax.axhline(0, label="Treat none", color="black", linestyle=":")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title=f"{horizon}-day decision curve", xlim=(0.02, 0.3))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / f"decision_curve_{horizon}d.png", dpi=300)
    plt.close(fig)


def run_endpoint(base: pd.DataFrame, horizon: int) -> None:
    eligible = base["base_eligible"] & ~((base["vital"] == "Alive") & base["survival_days"].lt(horizon))
    d = base.loc[eligible].copy()
    d["event"] = ((d["vital"] == "Dead") & d["survival_days"].le(horizon)).astype(int)
    d = assign_split(d)
    d[["record_id", "year", "stage", "stage_source", "event", "split", "survival_days", "survival_flag"]].to_csv(DATA / f"analytic_{horizon}d.csv", index=False)
    d.groupby("split").event.agg(["size", "sum", "mean"]).to_csv(TABLES / f"split_counts_{horizon}d.csv")
    dev, test = (d[d.split == group] for group in ("training", "validation"))
    x_fit, y_fit = dev[FEATURES], dev.event
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    predictions = {}
    pre_calibration = {}
    models = {}
    tuning_rows = []
    for name, (model, grid) in candidates(FEATURES).items():
        print(horizon, name, flush=True)
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=cv, n_jobs=2, refit=True)
        search.fit(x_fit, y_fit)

        model = search.best_estimator_
        model.fit(dev[FEATURES], dev.event)

        p_test = model.predict_proba(test[FEATURES])[:, 1]
        pre_calibration[name] = p_test
        if name == "Logistic regression":
            p_calib = training_oof_probabilities(model, dev, FEATURES)
            beta, _ = fit_calibration(dev.event.to_numpy(), p_calib)
            pd.DataFrame({"record_id":dev.record_id,"event":dev.event,"oof_probability":p_calib}).to_csv(DATA/f"training_oof_logistic_{horizon}d.csv",index=False)
            offset, slope = map(float, beta)
            p_test = expit(offset + slope * logit(np.clip(p_test, 1e-6, 1-1e-6)))
            (MODELS / f"logistic_recalibration_{horizon}d.json").write_text(json.dumps({"intercept": offset, "slope": slope}, indent=2), encoding="utf-8")
        predictions[name] = p_test
        models[name] = model
        joblib.dump(model, MODELS / f"{name.lower().replace(' ', '_')}_{horizon}d.joblib")
        tuning_rows.append({"model": name, "best_cv_auc": search.best_score_, "best_parameters": json.dumps(search.best_params_)})
    pd.DataFrame(tuning_rows).to_csv(TABLES / f"tuning_{horizon}d.csv", index=False)
    pred = test[["record_id", "year", "event", "race", "sex", "stage", "tumor_size_missing", "survival_flag"]].copy()
    for name, p in predictions.items():
        pred[name] = p
    pred.to_csv(DATA / f"test_predictions_{horizon}d.csv", index=False)
    test_y = test.event.to_numpy()
    pd.DataFrame([{"model": name, "probability": "recalibrated" if name == "Logistic regression" else "original", **metrics(test_y, p)} for name, p in predictions.items()]).to_csv(TABLES / f"test_performance_{horizon}d.csv", index=False)
    pd.DataFrame([{"model": name, **metrics(test_y, p)} for name, p in pre_calibration.items()]).to_csv(TABLES / f"test_performance_before_recalibration_{horizon}d.csv", index=False)
    bootstrap_comparison(test_y, predictions).to_csv(TABLES / f"paired_comparisons_{horizon}d.csv", index=False)
    plot_calibration(test_y, predictions, horizon)
    plot_decision_curve(test_y, predictions, horizon)
    subgroup_rows = []
    masks = {"complete_staging": test.stage.ne("Unknown"), "complete_stage_and_size": test.stage.ne("Unknown") & test.tumor_size_mm.notna(), "no_neuroendocrine_smallcell": ~test.neuroendocrine_smallcell}
    for group_col in ("year", "race", "sex"):
        for value in test[group_col].unique():
            masks[f"{group_col}_{value}"] = test[group_col].eq(value)
    for label, mask in masks.items():
        yy = test.loc[mask, "event"].to_numpy()
        if len(yy) < 30 or len(np.unique(yy)) < 2:
            continue
        for name in ("Logistic regression", "XGBoost"):
            p = predictions[name][mask.to_numpy()]
            subgroup_rows.append({"subgroup": label, "model": name, **metrics(yy, p)})
    pd.DataFrame(subgroup_rows).to_csv(TABLES / f"subgroups_{horizon}d.csv", index=False)
    missing_rows = [{"variable": c, "missing_in_training": int(dev[c].isna().sum()), "missing_in_validation": int(test[c].isna().sum())} for c in FEATURES]
    pd.DataFrame(missing_rows).to_csv(TABLES / f"missing_values_{horizon}d.csv", index=False)
    # Sensitivity fit removes stage and tumour-size information entirely, including missingness indicators.
    neutral_features = [x for x in FEATURES if x not in {"stage", "tumor_size_mm", "tumor_size_missing"}]
    neutral = Pipeline([("prep", preprocessor(neutral_features)), ("model", LogisticRegression(C=1.0, max_iter=1000))])
    neutral.fit(dev[neutral_features], dev.event)
    neutral_beta, _ = fit_calibration(dev.event.to_numpy(), training_oof_probabilities(neutral,dev,neutral_features))
    neutral_p = neutral.predict_proba(test[neutral_features])[:, 1]
    neutral_p = expit(neutral_beta[0] + neutral_beta[1] * logit(neutral_p.clip(1e-6,1-1e-6)))
    (MODELS / f"logistic_without_stage_size_recalibration_{horizon}d.json").write_text(json.dumps({'intercept':float(neutral_beta[0]),'slope':float(neutral_beta[1])}),encoding='utf8')
    pd.DataFrame([{"model": "Logistic without stage or size", **metrics(test_y, neutral_p)}]).to_csv(TABLES / f"unknown_signal_sensitivity_{horizon}d.csv", index=False)
    joblib.dump(neutral, MODELS / f"logistic_without_stage_size_{horizon}d.joblib")
    # Regression coefficient file is the complete reproducible final specification.
    log_model = models["Logistic regression"]
    names = log_model.named_steps["prep"].get_feature_names_out()
    pd.DataFrame({"term": names, "coefficient": log_model.named_steps["model"].coef_[0]}).to_csv(TABLES / f"logistic_coefficients_{horizon}d.csv", index=False)
    (MODELS / f"logistic_intercept_{horizon}d.json").write_text(json.dumps({"intercept": float(log_model.named_steps["model"].intercept_[0])}, indent=2), encoding="utf-8")


def main() -> None:
    d = prepare()
    for horizon in (30, 60):
        run_endpoint(d, horizon)
    print("Finished", OUT)


if __name__ == "__main__":
    main()
