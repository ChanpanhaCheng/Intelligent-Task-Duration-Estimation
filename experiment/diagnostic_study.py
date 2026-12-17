"""Matched training and later errors for the original M4 and one change at a time."""
from pathlib import Path
import json
from hashlib import sha256
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from numbered_training import TARGET, F4, F2, CORE, EXTRA
from diagnostic_windows import windows
from diagnostic_model import fit_m4

HERE = Path(__file__).resolve().parent
NAME = "3_experiment_underfitting_and_overfitting"
OUT = HERE / (NAME + "_results")
REFERENCE = HERE / "1_experiment_model_robustness_validation_results/predictions.csv"
# Only the original model scores the outer validation period.
SETTINGS = {"Original": {}, "Depth 1": {"depth": 1}, "Depth 4": {"depth": 4},
            "20 trees": {"trees": 20}, "150 trees": {"trees": 150},
            "C 0.025": {"C": .025}, "C 2.5": {"C": 2.5}}
REMOVE = {"No text": (*F2, "Text lengths", "Description state", "Semantic neighbors"),
          "No history": (*CORE, *EXTRA, "Semantic neighbors"),
          "No categories": ("Categories",)}
TESTS = [*SETTINGS, *REMOVE, "Recent 50%", "Recent 75%"]


def metrics(frame, median):
    y = frame.actual.to_numpy()
    pred = frame.prediction.to_numpy()
    err = pred - y
    long = y > 10
    tail = y > 20
    flag = frame[["p_short", "p_medium", "p_long"]].to_numpy().argmax(1) == 2
    def mean(a):
        return np.mean(a) if len(a) else np.nan
    return dict(n=len(y), mae=mean(abs(err)), median_mae=mean(abs(median-y)),
                bias=mean(err), rmse=np.sqrt(mean(err**2)), prediction_max=pred.max(),
                actual_max=y.max(), pred_over20=sum(pred > 20), n_over10=sum(long),
                n_over20=sum(tail), mae_over20=mean(abs(err[tail])), bias_over20=mean(err[tail]),
                long_expert_mae=mean(abs(frame.long_only.to_numpy()[long]-y[long])), long_majority=sum((frame.p_long.to_numpy() > .5) & long),
                long_group_first=sum(flag & long), long_group_recall=mean(flag[long]),
                long_group_precision=mean(long[flag]), long_share=long.mean(),
                long_average_precision=average_precision_score(long, frame.p_long) if long.any() else np.nan,
                over20_group_first=sum(flag & tail), over20_majority=sum((frame.p_long.to_numpy() > .5) & tail),
                over20_forecast_gt10=sum((pred > 10) & tail), over20_forecast_gt20=sum((pred > 20) & tail),
                over20_long_only_gt20=sum((frame.long_only.to_numpy() > 20) & tail),
                over20_long_only_mae=mean(abs(frame.long_only.to_numpy()[tail]-y[tail])))


def run():
    OUT.mkdir(exist_ok=True)
    old = pd.read_csv(REFERENCE).set_index("issue_key", verify_integrity=True)
    records, scores, checks = [], [], []
    with threadpool_limits(limits=1):
        for key, fraction, fit, score, features in windows():
            key = str(key)
            ref = old.loc[score.issue_key]
            assert set(ref.window) == {key} and len(ref) == (old.window == key).sum()
            np.testing.assert_allclose(score[TARGET], ref.actual_days, atol=1e-8, rtol=0)
            assert pd.to_datetime(ref.prediction_at, utc=True, format="mixed").tolist() == score.prediction_at.tolist()
            y = fit[TARGET].to_numpy()
            median = np.median(y)
            cases = ["Original"] if key=="validation" else [*SETTINGS, *REMOVE]
            if fraction < 1:
                cases = [f"Recent {fraction:.0%}"]
            full = features.matrix(F4)
            for case in cases:
                x = features.matrix([b for b in F4 if b not in REMOVE[case]]) if case in REMOVE else full
                forecast = fit_m4(x, y, **SETTINGS.get(case, {})).reset_index(drop=True)
                assert forecast.shape[0] == len(fit)+len(score)
                np.testing.assert_allclose(forecast[["p_short","p_medium","p_long"]].sum(axis=1), 1)
                assert np.isfinite(forecast.to_numpy(dtype=float)).all()
                forecast["actual"] = np.r_[y, score[TARGET].to_numpy()]
                train, later = forecast.iloc[:len(y)], forecast.iloc[len(y):].copy()
                later["issue_key"] = score.issue_key.to_numpy()
                later["window"], later["case"], later["mature"] = key, case, ref.mature.to_numpy()
                if case == "Original":
                    diff = abs(later.prediction.to_numpy() - ref.M4.to_numpy())
                    np.testing.assert_allclose(diff, 0, atol=1e-6)
                    np.testing.assert_allclose(median, ref.E0, atol=1e-8)
                    checks.append(dict(window=key, n=len(diff), maximum_difference=diff.max()))
                scores.append(later)
                counts = np.bincount(np.searchsorted([2,10], y), minlength=3)
                subsets = {"train": train, "later": later}
                if key == "validation":
                    subsets["mature"] = later.loc[later.mature]
                for split, frame in subsets.items():
                    records.append(dict(window=key, case=case, split=split, fraction=fraction,
                                        train_n=len(y), train_first=fit.prediction_at.min(),
                                        score_first=score.prediction_at.min(), train_short=counts[0], train_medium=counts[1], train_over10=counts[2],
                                        fallback_groups=int(sum(counts < 20)), **metrics(frame, median)))
            print(f"Period {key} · {len(y)} training tasks · {len(score)} later tasks · {len(cases)} fits",flush=True)
    details = pd.DataFrame(records)
    forecasts = pd.concat(scores, ignore_index=True)
    assert not forecasts.duplicated(["case","issue_key"]).any()
    cv = details.loc[details.window != "validation"]
    errors = cv.pivot(index="window", columns=["split","case"], values="mae")
    assert errors.shape == (5, 2*len(TESTS)) and errors.notna().all().all()
    summary = pd.DataFrame(index=pd.Index(TESTS, name="case"))
    for split in ["train", "later"]:
        values = errors[split]
        summary[split+"_mae"] = values.mean()
        summary[split+"_gain"] = values.rsub(values.Original, axis=0).mean()
        summary[split+"_wins"] = values.lt(values.Original, axis=0).sum()
        part = cv[cv.split==split].groupby("case")
        summary[split+"_median_mae"] = part.median_mae.mean()
        summary[split+"_tail_mae"] = part.mae_over20.mean()
        summary[split+"_recall"] = part.long_group_recall.mean()
        summary[split+"_expert_mae"] = part.long_expert_mae.mean()
        summary[split+"_ap"] = part.long_average_precision.mean()
    # Reduced histories use different training rows. Only later scores are paired.
    summary.loc[["Recent 50%", "Recent 75%"], ["train_gain", "train_wins"]] = np.nan
    summary.to_csv(OUT/"comparison.csv")
    details.to_csv(OUT/"periods.csv", index=False)
    forecasts.to_csv(OUT/"forecasts.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"replay.csv",index=False)
    sources = [REFERENCE, HERE/"max30_data.py", HERE/"numbered_training.py", *sorted(HERE.glob("diagnostic_*.py"))]
    from max30_data import SOURCE
    meta = dict(dataset=SOURCE.name, dataset_sha256=sha256(SOURCE.read_bytes()).hexdigest(),seed=42, python=sys.version.split()[0], packages={p:version(p) for p in
                ["numpy","pandas","scikit-learn","scipy","matplotlib","sentence-transformers"]},
                defaults=dict(depth=2,C=.25,trees=55), settings=SETTINGS, remove=REMOVE,
                hashes={str(f.relative_to(HERE)):sha256(f.read_bytes()).hexdigest() for f in sources})
    (OUT/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
    return summary, details, forecasts
