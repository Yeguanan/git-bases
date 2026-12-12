"""Targeted sensitivity fits for stage era and prior primary restrictions."""

import pandas as pd
from split_design import assign_split,training_oof_probabilities
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from reanalyze import FEATURES, TABLES, fit_calibration, metrics, prepare, preprocessor


def evaluate(d: pd.DataFrame, horizon: int, label: str) -> dict:
    eligible = d.loc[~((d.vital == "Alive") & d.survival_days.lt(horizon))].copy()
    eligible["event"] = ((eligible.vital == "Dead") & eligible.survival_days.le(horizon)).astype(int)
    eligible=assign_split(eligible)
    dev=eligible[eligible.split.eq("training")]
    test=eligible[eligible.split.eq("validation")]
    model = Pipeline([("prep", preprocessor(FEATURES)), ("model", LogisticRegression(C=1.0, max_iter=1000))])
    model.fit(dev[FEATURES], dev.event)
    p_calib = training_oof_probabilities(model,dev,FEATURES)
    beta, _ = fit_calibration(dev.event.to_numpy(), p_calib)
    p = model.predict_proba(test[FEATURES])[:, 1]
    p = expit(beta[0] + beta[1] * logit(p.clip(1e-6, 1 - 1e-6)))
    return {"analysis": label, "horizon_days": horizon, "training_n": len(dev), "calibration_oof_n": len(dev), **metrics(test.event.to_numpy(), p)}


def main() -> None:
    d = prepare()
    rows = []
    for horizon in (30, 60):
        rows.append(evaluate(d[d.base_eligible & d.year.ge(2010)], horizon, "2010 onward cohort"))
        without_prior = ~d[[c for c in d if c.startswith('exclusion_') and c != 'exclusion_prior_primary']].any(axis=1)
        rows.append(evaluate(d[without_prior], horizon, "Including patients with prior primaries"))
    pd.DataFrame(rows).to_csv(TABLES / "additional_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
