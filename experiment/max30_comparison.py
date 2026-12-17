"""Score frozen M4 on the earlier, broader validation population for context."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from numbered_training import Features, F4, TARGET, mixtures, root, load_inputs, VALIDATION_START
from max30_data import load_max30, _evidence_population
from numbered_evaluation import _intervals

ARCHIVE = root / "experiment/previous_experiments_1_to_4_before_max30.zip"


def compare(data, out):
    _, train, _, retained, _, _, config = load_max30(root)
    all_rows = _evidence_population(config)
    later = all_rows.loc[all_rows.prediction_at.ge(VALIDATION_START)].copy()
    for name in ("created_at","resolved_at","prediction_at"):
        later[name] = later[name].dt.as_unit("ns")
    inputs = load_inputs(root, all_rows, config)
    with threadpool_limits(limits=1):
        x = Features(inputs, train, later, VALIDATION_START).matrix(F4)
        new = mixtures(x, train[TARGET].to_numpy())["M4"]
    with ZipFile(ARCHIVE) as archive:
        with archive.open("experiment/1_experiment_model_robustness_validation_results/predictions.csv") as f:
            old = pd.read_csv(f)
    old = old.loc[old.window.eq("validation")].set_index("issue_key",verify_integrity=True)
    assert len(old)==265 and set(old.index)==set(later.issue_key)
    paired = old.loc[later.issue_key, ["prediction_at","actual_days","E0","M4"]].copy()
    paired.prediction_at = pd.to_datetime(paired.prediction_at, format="mixed", utc=True)
    assert paired.prediction_at.tolist()==later.prediction_at.tolist()
    np.testing.assert_allclose(paired.actual_days, later[TARGET], atol=1e-8, rtol=0)
    paired["filtered_M4"] = new
    paired["filtered_median"] = train[TARGET].median()
    paired["retained"] = paired.index.isin(retained.issue_key)
    main = data[data.window.eq("validation")].set_index("issue_key")
    np.testing.assert_allclose(paired.loc[main.index,"filtered_M4"],main.M4,atol=1e-6,rtol=0)
    paired.to_csv(out/"matched_forecasts.csv")
    records, intervals = [], []
    for group, rows in [("All",paired),("Retained",paired[paired.retained]),
                        ("Excluded",paired[~paired.retained]), ("Up to 30 days",paired[paired.actual_days<=30]),
                        ("Over 30 days",paired[paired.actual_days>30])]:
        err = rows[["E0","M4","filtered_median","filtered_M4"]].sub(rows.actual_days,axis=0).abs()
        records.append(dict(group=group,n=len(rows),**err.mean().to_dict()))
        # Pair the same tasks within each sampled week, using old M4 as the reference.
        tmp = rows.drop(columns="E0").rename(columns={"M4":"E0"})
        for r in _intervals(tmp,["E0","filtered_M4"]):
            intervals.append(dict(group=group,**{**r,"reference":"previous_M4"}))
    summary = pd.DataFrame(records)
    summary.to_csv(out/"matched_errors.csv",index=False)
    pd.DataFrame(intervals).to_csv(out/"matched_intervals.csv",index=False)
    return summary
