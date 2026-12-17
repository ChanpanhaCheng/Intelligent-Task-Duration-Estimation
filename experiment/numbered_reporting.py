"""Checks and plain-language reports for the two numbered notebooks."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from max30_data import SOURCE, ROOT, load_max30
from max30_comparison import ARCHIVE

HERE = Path(__file__).resolve().parent
NAMES = {1: "1_experiment_model_robustness_validation",
         2: "2_experiment_advanced_feature_engineering"}
VARIANTS = {"FE0": (), "FE1": ("no_neighbors",),
            **{f"FE{i}": (f"FE{i}",) for i in range(2, 8)}}
MODELS = ["E0", "Ridge", "M1", "E6-median", "M3", "M4"]


def check_source(data):
    """Verify all scores against the selected file and the retained time splits."""
    _, train, mature, observed, folds, _, _ = load_max30(ROOT)
    rows = []
    for key, fit, score in [(str(i), a, b) for i,(a,b,_) in enumerate(folds,1)] + [("validation",train,observed)]:
        part = data[data.window.eq(key)].set_index("issue_key",verify_integrity=True)
        assert set(part.index) == set(score.issue_key)
        part = part.loc[score.issue_key]
        assert part.actual_start_date.tolist() == score.actual_start_date.tolist()
        np.testing.assert_allclose(part.actual_days,score.actual_completion_duration_days,atol=1e-9,rtol=0)
        np.testing.assert_allclose(part.E0,fit.actual_completion_duration_days.median())
        if key == "validation":
            assert set(part[part.mature].index)==set(mature.issue_key)
        rows.append(dict(period=key, training=len(fit), scored=len(part)))
    assert data.issue_key.is_unique and len(data)==sum(r["scored"] for r in rows)
    return pd.DataFrame(rows)


def rank_features(cv, variants):
    """Each time period counts once. The simpler M3 determines the ranking."""
    assert set(cv.window.astype(str)) == set("12345")
    losses = pd.DataFrame({name: (cv[name+"_M3"] - cv.actual_days).abs()
                           for name in variants})
    assert np.isfinite(losses).all().all()
    by_fold = losses.groupby(cv.window).mean()
    gain = by_fold.rsub(by_fold.FE0, axis=0)
    result = pd.DataFrame({"cv_mae": by_fold.mean(), "gain_vs_FE0": gain.mean(),
                           "wins_vs_FE0": gain.gt(0).sum()})
    return result.sort_values("cv_mae", kind="stable")


def combination(ranks):
    return tuple(block for key, blocks in VARIANTS.items()
                 if ranks.loc[key, "gain_vs_FE0"] > 0 and ranks.loc[key, "wins_vs_FE0"] >= 3
                 for block in blocks)


def table(frame):
    def row(values):
        return "| " + " | ".join(str(v).replace("|", "/") for v in values) + " |"
    def fmt(x):
        if pd.isna(x):
            return "—"
        return f"{x:.3f}" if isinstance(x, float) else str(x)
    return "\n".join([row(frame.columns), row(["---"] * len(frame.columns)),
                      *(row(map(fmt, r)) for r in frame.itertuples(index=False, name=None))])


def save_run(out, data, choices):
    out.mkdir(exist_ok=True)
    assert not data.duplicated(["window", "issue_key"]).any()
    data.to_csv(out/"predictions.csv", index=False)
    files = [SOURCE, *sorted(HERE.glob("max30_*.py")), *sorted(HERE.glob("numbered_*.py"))]
    if choices.get("candidate") == "M4":
        files.append(ARCHIVE)
    info = {"dataset": SOURCE.name, "split": load_max30(ROOT)[-2], "python": sys.version.split()[0], "packages": {p: version(p) for p in
            ("numpy","scipy","pandas","scikit-learn","xgboost","torch","sentence-transformers")},
            "seed": 42, "choices": choices, "sha256": {
                str(p.relative_to(HERE.parent)): sha256(p.read_bytes()).hexdigest() for p in files}}
    (out/"run.json").write_text(json.dumps(info, indent=2)+"\n")


def report(number, results, out, checks, leader, descriptions=None, ranks=None):
    name = NAMES[number]
    summary = results["summary"]
    mature, observed = [summary.loc[summary.cohort.eq(c)].set_index("model")
                        for c in ("mature", "observed")]
    cv = results["cv"].set_index("model")
    gains = results["gains"]
    def interval(model, cohort="mature", reference="E0", weeks=1):
        rows = gains.loc[gains.cohort.eq(cohort) & gains.model.eq(model) &
                         gains.reference.eq(reference) & gains.block_weeks.eq(weeks)]
        r = rows.iloc[0]
        return f"{r.gain:+.3f} days (95% range {r.low:+.3f} to {r.high:+.3f})"
    def scores(models):
        return table(pd.DataFrame({
            "Model": models, "Five-fold MAE": cv.loc[models,"cv_mae"].values,
            "227 MAE": mature.loc[models,"mae"].values, "231 MAE": observed.loc[models,"mae"].values,
            "231 RMSE": observed.loc[models,"rmse"].values,
            "231 bias": observed.loc[models,"bias"].values,
            "Over 20 days MAE (4 tasks)": observed.loc[models,"mae_gt20"].values}))
    title = "Do the predictions hold up when late tasks finish?" if number == 1 else "Which extra inputs help predict task duration?"
    m, o = mature.loc[leader], observed.loc[leader]
    lower = gains.loc[gains.cohort.eq("mature") & gains.model.eq(leader) &
                      gains.reference.eq("E0") & gains.block_weeks.eq(1),"low"].item()
    passed = cv.loc[leader,"wins_vs_E0"] >= 4 and lower > .5
    decision = ("The candidate cleared the development check. Confirm on new tasks before using it." if passed
                else "Keep the training median (E0) as the reference. The candidate did not meet the 0.5-day improvement rule.")
    parts = [f"# Experiment {number} · {title}", f"**{decision}**",
             f"{leader} missed by {m.mae:.3f} days on average on the 227 tasks that finished before the cutoff. "
             f"When we included the 4 tasks that finished later, the average error was {o.mae:.3f} days. "
             "Only four of the 231 tasks took over 20 days. Both groups come from the same start period and overlap.",
             f"[Run the notebook]({name}.ipynb) · [Detailed results]({out.name}/summary.csv) · [Run settings]({out.name}/run.json)"]
    parts.insert(2, "We used [cleaned_data_max30days.csv](../artifacts/preprocessing/cleaned_data_max30days.csv). "
                 "Of 1,296 tasks, 1,063 were eligible for training. Two had no known finish by the training cutoff. "
                 "This file was filtered using actual duration before splitting. Scores describe retained tasks and may look better than future performance. "
                 "The file calls work start prediction_at. We validated it against actual_start_date and kept the time of day.")
    parts += ["## Training and scoring counts", table(checks)]
    if number == 1:
        parts += ["## The six forecasts",
                  "E0 always predicts the training median. Ridge is a linear model. M1 is the earlier XGBoost model. "
                  "E6-median combines two duration groups. M3 and M4 estimate the chance of each of three groups "
                  "(up to 2 days, over 2 through 10, over 10). M3 uses group medians and M4 uses boosted trees. "
                  "Both combine the group estimates into one forecast. M4 was chosen in the earlier training comparison.",
                  "## Errors in days", scores(MODELS),
                  f"On all 231 tasks, the difference in average error between M3 and M4 was "
                  f"{abs(observed.loc['M3','mae']-o.mae):.3f} days. On tasks over 20 days, M4's bias was {o.bias_gt20:+.2f} days. "
                  f"These four tasks accounted for {o.error_share_gt20_pct:.1f}% of M4's total absolute error."]
    else:
        parts += ["## What we changed", "Each row tests one change to the original inputs (FE0) unless it is a combined run. "
                  "M3 uses group medians. M4 uses boosted trees as a separate check. Both estimate chances for the same three duration groups with boundaries at 2 and 10 days.",
                  table(pd.DataFrame(descriptions.items(),columns=["Run","Change"])),
                  "## Choose using earlier tasks only",
                  "We ranked M3 by its average error across five time periods, giving each period equal weight. "
                  "A change could join FE8 if it reduced average error and won at least three periods. "
                  "We only run FE8 when at least two changes qualify. This rule screens ideas and does not establish a reliable gain.",
                  table(ranks.rename_axis("Run").reset_index().set_axis(["Run","Average error","Days saved vs FE0","Periods won"],axis=1)),
                  f"We fixed **{leader}** before scoring the later tasks. Its gain over FE0_M3 on all 231 tasks was "
                  f"{interval(leader,'observed','FE0_M3') if leader != 'FE0_M3' else 'zero because the original inputs ranked first'}.",
                  "## Errors in days", scores(["E0"]+[k+"_M3" for k in descriptions]),
                  "### Check with boosted trees", scores([k+"_M4" for k in descriptions]),
                  "Recent rates use only completions in the frozen training window. More than 90 days after the cutoff all these rates are zero, even if the team is busy. We cannot tell how many tasks were open or blocked. "
                  "Text patterns are rough clues about scope. They do not measure actual effort."]
    if number == 1:
        paired = pd.read_csv(out/"matched_errors.csv")
        ci = pd.read_csv(out/"matched_intervals.csv").query("group == 'All' and block_weeks == 1").iloc[0]
        parts += ["## Same 265 tasks, different training data",
                  "This separate check keeps all 265 earlier validation tasks, including those excluded from the new CSV. "
                  "E0 and M4 are the previous forecasts. The filtered columns use the new training file. All columns show average absolute error in days.",
                  table(paired),
                  f"On the same 265 tasks, the new M4 changed average error by {-ci.gain:+.3f} days per task relative to the earlier M4 "
                  f"(weekly 95% range {-ci.high:+.3f} to {-ci.low:+.3f}). Positive means more error. "
                  "The CSV removed 34 validation tasks, including 16 that lasted 30 days or less. The scores cannot isolate the effect of the 30-day cutoff. "
                  "This is a retrospective check. We made no model choices from these 265 scores.",
                  f"[Matched forecasts]({out.name}/matched_forecasts.csv) · [Paired ranges]({out.name}/matched_intervals.csv)"]
    else:
        top = ranks.iloc[0]
        gap = o.mae - observed.loc["FE0_M3","mae"]
        parts.insert(2, f"**Earlier periods.** {ranks.index[0]} ({descriptions[ranks.index[0]]}) ranked first. "
                     f"It saved {top.gain_vs_FE0:.3f} days against FE0 and beat it in {int(top.wins_vs_FE0)} of 5 periods. "
                     f"On 231 later tasks the error changed by {gap:+.3f} days. Positive means worse. "
                     + ("We skipped FE8 because fewer than two changes qualified." if "FE8" not in descriptions else "FE8 tested the qualifying changes together."))
    parts += ["## How much confidence should we have?",
              f"Against E0, {leader} won {int(cv.loc[leader,'wins_vs_E0'])} of 5 earlier periods. Positive gains mean less error. "
              f"Resampling whole start weeks gave a gain of {interval(leader)} on 227 tasks and "
              f"{interval(leader,'observed')} on 231. Using two-week blocks on 227 tasks gave {interval(leader,weeks=2)}.",
              "We borrowed the earlier Phase 4 rule for this filtered group of tasks. It requires wins in at least four periods and a lower weekly bound above 0.5 days on the 227 tasks. "
              "A range crossing zero leaves open the possibility that E0 performs better. The ranges apply to these fitted models and dates. "
              "We have examined these tasks before, so we still need a fresh test.",
              "MAE is the average size of a miss in days. RMSE gives more weight to large misses. Negative bias means predictions were too short on average. "
              "We measured elapsed time from recorded work start to resolution, including any waiting. We cannot judge reliability above 30 days from the filtered file.",
              "## Charts"]
    for path in sorted((out/"plots").glob("*.png")):
        parts.append(f"![{path.stem.replace('_',' ')}]({out.name}/plots/{path.name})")
    parts += ["## Reproduce the comparison",
              "Run the linked notebook from this repository with the project environment and the original local data, "
              "work-start evidence, embedding cache and the archived previous results. The five training periods move forward in time. "
              "Only earlier training completions supply historical durations. The historical holdout and prospective test stay separate.",
              f"[Errors by group]({out.name}/groups.csv) · [Paired comparisons]({out.name}/gains.csv) · [Training periods]({out.name}/folds.csv) · [Evaluation rules](../TRAINING_EVALUATION_STRATEGY.md#L214)"]
    text = "\n\n".join(parts)+"\n"
    (HERE/(name+"_report.md")).write_text(text)
    return text.split("## Charts")[0]
