"""Create publication-ready numerical summaries from reanalyze.py outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from reanalyze import prepare, net_benefit, OUT, TABLES, DATA, FIGURES

SEED = 20261117


def confidence_interval(y: np.ndarray, p: np.ndarray, iterations: int = 400) -> dict:
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(iterations):
        ix = rng.integers(0, len(y), len(y))
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        estimates.append([roc_auc_score(yy, p[ix]), brier_score_loss(yy, p[ix]), net_benefit(yy, p[ix], 0.1)])
    values = np.asarray(estimates)
    result = {}
    for j, name in enumerate(("auc", "brier", "net_benefit_10pct")):
        result[name + "_low"] = np.percentile(values[:, j], 2.5)
        result[name + "_high"] = np.percentile(values[:, j], 97.5)
    return result


def main() -> None:
    d = prepare()
    base = d[d.base_eligible]
    stage_era = pd.cut(base.year, [2003, 2009, 2015, 2017, 2022], labels=["2004-2009", "2010-2015", "2016-2017", "2018-2022"])
    stage_missing = pd.crosstab(stage_era, base.stage.eq("Unknown"))
    stage_missing.columns = ["known", "unknown"]
    stage_missing["unknown_percent"] = 100 * stage_missing.unknown / stage_missing.sum(axis=1)
    stage_missing.to_csv(TABLES / "stage_unknown_by_era.csv")
    mapping = base.groupby(["stage_source", "stage_raw", "stage"], dropna=False).size().rename("n").reset_index()
    mapping.to_csv(TABLES / "direct_stage_mapping.csv", index=False)
    print("base cohort", len(base), "date complete only")
    for horizon in (30, 60):
        eligible = base.loc[~((base.vital == "Alive") & base.survival_days.lt(horizon))].copy()
        eligible["event"] = ((eligible.vital == "Dead") & eligible.survival_days.le(horizon)).astype(int)
        test = pd.read_csv(DATA / f"test_predictions_{horizon}d.csv")
        rows = []
        for name in ["Logistic regression", "Random forest", "Extra Trees", "Gradient boosting", "Histogram gradient boosting", "XGBoost", "Neural network"]:
            ci = confidence_interval(test.event.to_numpy(), test[name].to_numpy())
            rows.append({"model": name, **ci})
        pd.DataFrame(rows).to_csv(TABLES / f"test_performance_ci_{horizon}d.csv", index=False)
        not_observed = base.loc[(base.vital == "Alive") & base.survival_days.lt(horizon)].groupby("year").size().rename("excluded_alive_insufficient_followup")
        not_observed.to_csv(TABLES / f"short_followup_by_year_{horizon}d.csv")
        yearly = eligible.groupby("year").event.agg(n="size", deaths="sum", rate="mean")
        yearly.to_csv(TABLES / f"annual_mortality_{horizon}d.csv")
        selected = ["sex", "race", "marital", "site", "histology", "grade", "stage", "T", "N", "M"]
        baseline = []
        for var in selected:
            for level, subset in eligible.groupby(var, dropna=False):
                baseline.append({"variable": var, "level": level, "n": len(subset), "percent": 100 * len(subset) / len(eligible), "deaths": int(subset.event.sum()), "death_rate": float(subset.event.mean())})
        for label, mask in (("age_under_60", eligible.age.lt(60)), ("age_60_75", eligible.age.between(60, 75)), ("age_over_75", eligible.age.gt(75)), ("tumor_size_over_40mm", eligible.tumor_size_mm.gt(40)), ("tumor_size_unknown", eligible.tumor_size_mm.isna())):
            subset = eligible.loc[mask]
            baseline.append({"variable": label, "level": label, "n": len(subset), "percent": 100 * len(subset) / len(eligible), "deaths": int(subset.event.sum()), "death_rate": float(subset.event.mean())})
        pd.DataFrame(baseline).to_csv(TABLES / f"baseline_{horizon}d.csv", index=False)
        print(horizon, "cohort", len(eligible), "events", int(eligible.event.sum()), "test", len(test))
    print("done", OUT)


if __name__ == "__main__":
    main()
