"""Training helpers used by the missing-description experiment notebook."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from text_features import ML, TextPreprocessor, predict_days, with_history
from preprocessing import TARGET
from shared.data_preprocessing import HISTORY_COLUMNS
from duration_experiments import DEFAULTS, ESTIMATORS
from evaluation import GROUPS, metrics

SEED = 42
FOLDS = 5
DRAWS = 5000
CACHE = ML.parent / "artifacts/missing-text-experiments/embeddings"
PREVIOUS = ML / "model-improvement/results/test_predictions.csv"
SCALES = ("days", "log1p")
VARIANTS = {
    "Ridge": [{"alpha": a} for a in (10., .1, 1., 100.)],
    "Random Forest": [{}, {"max_depth": 3, "min_samples_leaf": 12}, {"max_features": .20}],
    "Gradient Boosting": [
        {}, {"max_depth": 1, "min_samples_leaf": 10}, {"loss": "absolute_error"},
    ],
    "XGBoost": [
        {}, {"max_depth": 1, "reg_lambda": 8.},
        {"n_estimators": 100, "learning_rate": .05, "min_child_weight": 2, "subsample": 1.,
         "colsample_bytree": .5, "reg_alpha": .1, "reg_lambda": 8., "objective": "reg:absoluteerror"},
    ],
}
GRID = {model: [DEFAULTS[model] | variant for variant in variants] for model, variants in VARIANTS.items()}


@dataclass
class Window:
    name: str
    cutoff: pd.Timestamp
    fit: pd.DataFrame
    score: pd.DataFrame
    outcomes: pd.DataFrame

    @property
    def median(self):
        return float(self.fit[TARGET].median())


def before(tasks, cutoff):
    return tasks.loc[tasks.resolved_at.lt(cutoff), HISTORY_COLUMNS]


def make_window(tasks, name, cutoff, fit, score):
    assert fit.prediction_at.lt(cutoff).all() and fit.resolved_at.lt(cutoff).all()
    assert score.prediction_at.ge(cutoff).all() and len(score) and len(fit)
    outcomes = before(tasks, cutoff)
    return Window(name, cutoff, with_history(fit, outcomes), with_history(score, outcomes), outcomes)


def build_folds(tasks, val_start):
    earlier = tasks.loc[tasks.prediction_at.lt(val_start)]
    starts = earlier.prediction_at.drop_duplicates().reset_index(drop=True)
    windows, audits = [], []
    for index, (train, score) in enumerate(TimeSeriesSplit(n_splits=FOLDS).split(starts), 1):
        fit_cutoff = starts.iloc[score[0]]
        fit_candidates = earlier.loc[earlier.prediction_at.isin(starts.iloc[train])]
        score_candidates = earlier.loc[earlier.prediction_at.isin(starts.iloc[score])]
        fit = fit_candidates.loc[fit_candidates.resolved_at.lt(fit_cutoff)]
        eligible = score_candidates.loc[score_candidates.resolved_at.lt(val_start)]
        name = f"CV {index}"
        windows.append(make_window(tasks, name, fit_cutoff, fit, eligible))
        audits.append(dict(fold=name, fit_cutoff=fit_cutoff, last_score_start=starts.iloc[score[-1]],
                           score_label_cutoff=val_start, fit_rows=len(fit), score_rows=len(eligible),
                           fit_labels_unavailable=len(fit_candidates) - len(fit),
                           score_labels_unavailable=len(score_candidates) - len(eligible)))
    return windows, audits


def prepare(window, experiment, representation, embeddings, positions):
    preprocessor = TextPreprocessor(experiment, representation).fit(window.fit)

    def transform(rows):
        blocks = {}
        if representation != "TF-IDF":
            take = positions.loc[rows.index].to_numpy()
            blocks = {field: embeddings[field][take] for field in preprocessor.fields}
        return preprocessor.transform(rows, blocks)

    fit_x, _, _ = transform(window.fit)
    score_x, names, groups = transform(window.score)
    return preprocessor, fit_x, score_x, names, groups


def fit_model(family, setting, scale, matrix, y):
    model = ESTIMATORS[family](random_state=SEED, **GRID[family][setting])
    return model.fit(matrix, np.log1p(y) if scale == "log1p" else y)


def predict_frame(window, predictions):
    columns = ["issue_key", "project_id", "prediction_at", "resolved_at", "has_description",
               "description_length", "title_length", "history_last_resolved_at", TARGET]
    rows = window.score[columns].rename(columns={TARGET: "actual_days"}).copy()
    return rows.assign(predicted_days=predictions, median_days=window.median,
                       error_days=predictions - rows.actual_days)


def validation_importance(model, score_x, predictions, score_y, spans, scale):
    rng = np.random.default_rng(SEED)
    mae = np.abs(predictions - score_y).mean()
    shuffled = score_x.copy()
    rows = []
    for name, columns in spans.items():
        gains = []
        for _ in range(12):
            shuffled[:, columns] = score_x[rng.permutation(len(shuffled)), columns]
            prediction, _ = predict_days(model, shuffled, scale)
            gains.append(np.abs(prediction - score_y).mean() - mae)
        shuffled[:, columns] = score_x[:, columns]
        rows.append(dict(feature_group=name, mae_increase_days=np.mean(gains),
                         shuffle_std_days=np.std(gains, ddof=1)))
    return pd.DataFrame(rows)


def model_metadata(experiment, representation, model, target, setting):
    return dict(experiment=experiment, representation=representation, model=model, target=target,
                setting=setting, parameters=json.dumps(GRID[model][setting], sort_keys=True))


def compare_panel(experiment, representation, folds, validation, embeddings, positions):
    """Tune each model and scale by mean expanding-window MAE, then validate."""
    trials, fixed, comparison, groups = [], [], [], []
    fold_scores = {(model, scale, setting): [] for model, settings in GRID.items()
                   for scale in SCALES for setting in range(len(settings))}
    for window in folds:
        _, train_x, score_x, _, _ = prepare(window, experiment, representation, embeddings, positions)
        train_y, score_y = window.fit[TARGET].to_numpy(), window.score[TARGET].to_numpy()
        for (model, scale, setting), scores in fold_scores.items():
            fitted = fit_model(model, setting, scale, train_x, train_y)
            predicted, clipped = predict_days(fitted, score_x, scale)
            result = metrics(score_y, predicted, window.median)
            scores.append(result["mae_days"])
            trials.append(dict(**model_metadata(experiment, representation, model, scale, setting),
                               fold=window.name, clipped=clipped, **result))

    _, train_x, score_x, _, _ = prepare(validation, experiment, representation, embeddings, positions)
    train_y, score_y = validation.fit[TARGET].to_numpy(), validation.score[TARGET].to_numpy()
    for model, settings in GRID.items():
        for scale in SCALES:
            scores = [np.mean(fold_scores[model, scale, setting]) for setting in range(len(settings))]
            selected = int(np.argmin(scores))
            for setting in sorted({0, selected}):
                fitted = fit_model(model, setting, scale, train_x, train_y)
                predicted, clipped = predict_days(fitted, score_x, scale)
                info = model_metadata(experiment, representation, model, scale, setting)
                result = metrics(score_y, predicted, validation.median)
                if setting == 0:
                    fixed.append(dict(**info, **result))
                if setting == selected:
                    comparison.append(dict(**info, cv_mae_days=scores[setting], clipped=clipped, **result))
                    frame = predict_frame(validation, predicted)
                    for group, mask in GROUPS.items():
                        subset = frame.loc[mask(frame)]
                        groups.append(dict(**info, group=group,
                                           **metrics(subset.actual_days, subset.predicted_days, subset.median_days)))
    print(f"Finished {experiment} / {representation}", flush=True)
    return trials, fixed, comparison, groups


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")


def save_native_importance(directory, models):
    frames = []
    for name, model, features in models:
        if hasattr(model, "coef_"):
            values, measure = model.coef_, "Signed coefficient on fitted target scale"
        else:
            values = model.feature_importances_
            measure = "Normalized gain" if name == "XGBoost" else "Impurity decrease"
        frames.append(pd.DataFrame(dict(model=name, feature=features, measure=measure, value=values)))
    pd.concat(frames, ignore_index=True).to_csv(directory / "native_feature_importance.csv", index=False)
