"""Run the five-fold work-start duration improvement study."""

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import perf_counter
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from duration_features import (
    CATEGORY, HISTORY_SHRINKAGE, K_VALUES, MIN_COSINE, MIN_GROUP, SIMILARITIES, TEXT_COUNTS, category_blocks,
    completion_mask, cosine_blocks, encode_in_worker, fit_lexical, group_median, historical_blocks,
    normalized_inputs, reduced_text_blocks, similarity_features, training_mask, transform_lexical,
    verified_assignees,
)
from development_experiment import RIDGE_PARAMS, SEED
from preprocessing import TARGET, _clean_text
from subset_data import prepare_subset, utc_weeks
from subset_evaluation import _resampled_losses
from subset_experiment import MODEL_REVISION, MODEL_CACHE, _checkpoint_files

REGIMES = ("all", "iqr")
TREE_IDS = {"E6": "forest", "E7": "boosting", "E8": "xgboost"}
DEPTHS = (2, 4)
N_ESTIMATORS = 48
THREADS = 4


@dataclass(frozen=True)
class Candidate:
    experiment: str
    variant: str
    family: str
    blocks: tuple = ()
    regime: str = "all"
    target: str = "raw"
    loss: str = "absolute"
    depth: int = 2
    alpha: float = 0.01
    similarity: str = ""
    k: int = 0

    @property
    def key(self):
        return f"{self.experiment} {self.variant} | {self.regime} | {self.target}"


class Window:
    def __init__(self, fit, score, cutoff, config, assignees, embeddings, regime):
        started = perf_counter()
        if (not fit.index.intersection(score.index).empty
                or not score["prediction_at"].ge(cutoff).all()):
            raise ValueError("Fit and score must be disjoint and respect the scoring cutoff.")
        self.rows = pd.concat([fit, score], verify_integrity=True)
        self.target = self.rows[TARGET].to_numpy()
        self.n_fit = len(fit)
        self.fit_mask, self.iqr = training_mask(fit[TARGET].to_numpy(), regime == "iqr")
        self.fit_positions = np.flatnonzero(self.fit_mask)
        self.cutoff = cutoff
        features = normalized_inputs(self.rows, config)
        active = features.iloc[self.fit_positions]
        fitting_targets = self.target[self.fit_positions]
        self.baselines = {"median": np.full(len(self.rows), np.median(fitting_targets)),
                          "mean": np.full(len(self.rows), np.mean(fitting_targets))}
        self.baselines["type"] = group_median(active, features, fitting_targets, CATEGORY[:1],
                                               self.baselines["median"])
        self.baselines["type_priority"] = group_median(active, features, fitting_targets, CATEGORY,
                                                        self.baselines["type"])

        eligibility = completion_mask(self.rows, fit, cutoff)
        history, assignment, past_median = historical_blocks(
            features, features.iloc[:self.n_fit], assignees.loc[self.rows.index],
            assignees.loc[fit.index], eligibility, self.target[:self.n_fit],
        )
        self.assignee_counts = assignment["assignee_prior_count"].to_numpy()
        self.has_verified_assignee = assignees.loc[self.rows.index].notna().to_numpy()
        self.features = features
        lexical = transform_lexical(fit_lexical(active), features)
        embedded = {field: vectors.loc[self.rows.index].to_numpy() for field, vectors in embeddings.items()}
        self.lexical_title = lexical["title_clean"]
        self.lexical = sparse.hstack(list(lexical.values()), format="csr")
        cosines = cosine_blocks(lexical, embedded, np.arange(self.n_fit))
        self.similarity = {kind: similarity_features(scores, eligibility, self.target[:self.n_fit], past_median)
                           for kind, scores in cosines.items()}
        self.blocks = {
            "structured": category_blocks(active, features),
            "counts": (features[TEXT_COUNTS].to_numpy(), TEXT_COUNTS),
            "category_history": (history.to_numpy(), history.columns.tolist()),
            "assignee_history": (assignment.to_numpy(), assignment.columns.tolist()),
            **reduced_text_blocks(lexical, embedded, self.fit_positions),
        }
        self.preparation_seconds = perf_counter() - started

    def matrix(self, candidate):
        if candidate.family in ("quantile", "ridge"):
            return self.lexical if candidate.blocks == ("both",) else self.lexical_title
        blocks = [self.blocks[name][0] for name in candidate.blocks if name != "similarity"]
        if "similarity" in candidate.blocks:
            blocks.append(self.similarity[candidate.similarity][candidate.k])
        return np.column_stack(blocks)


def estimator(candidate):
    if candidate.family == "quantile":
        return QuantileRegressor(quantile=.5, alpha=candidate.alpha, solver="highs")
    if candidate.family == "ridge":
        return Ridge(**RIDGE_PARAMS, random_state=SEED)
    kwargs = dict(n_estimators=N_ESTIMATORS, max_depth=candidate.depth, random_state=SEED)
    absolute = candidate.loss == "absolute"
    if candidate.family == "forest":
        return RandomForestRegressor(**kwargs, min_samples_leaf=8, n_jobs=1,
                                     criterion="absolute_error" if absolute else "squared_error")
    if candidate.family == "boosting":
        return GradientBoostingRegressor(**kwargs, min_samples_leaf=8, learning_rate=.05,
                                         loss="absolute_error" if absolute else "squared_error")
    if candidate.family == "xgboost":
        return XGBRegressor(**kwargs, min_child_weight=8, learning_rate=.05, n_jobs=1,
                            objective="reg:absoluteerror" if absolute else "reg:squarederror")
    raise ValueError(candidate.family)


def evaluate(candidate, window, *, fit_predictions=False):
    started = perf_counter()
    if candidate.family == "neighbor":
        return window.similarity[candidate.similarity][candidate.k][:, 0], 0.0, None, None
    if candidate.family in window.baselines:
        return window.baselines[candidate.family], 0.0, None, None
    matrix = window.matrix(candidate)
    actual = window.target[window.fit_positions]
    model = estimator(candidate)
    model.fit(matrix[window.fit_positions], np.log1p(actual) if candidate.target == "log1p" else actual)
    seconds = perf_counter() - started
    predictions = np.full(len(window.rows), np.nan)
    section = slice(None) if fit_predictions else slice(window.n_fit, None)
    predictions[section] = predict_days(model, matrix[section], candidate.target)
    return predictions, seconds, model, matrix


def predict_days(model, matrix, target):
    predicted = model.predict(matrix)
    if target == "log1p":
        predicted = np.expm1(predicted)
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite duration prediction.")
    return np.maximum(predicted, 0.0)



def sparse_text_matrix(blocks, candidate):
    return sparse.hstack(list(blocks.values()), format="csr") if candidate.blocks == ("both",) else blocks["title_clean"]


def fit_text_predictor(protocol, key=None):
    """Refit a ranked text-only linear predictor with a title and optional description."""
    key = key or next(key for key in protocol["ranking"]
                      if protocol["configurations"][key]["family"] in {"ridge", "quantile"})
    candidate = Candidate(**protocol["configurations"][key])
    if candidate.family not in {"ridge", "quantile"}:
        raise ValueError("Title-only prediction requires a text-only Ridge or quantile configuration.")
    candidate = replace(candidate, blocks=tuple(candidate.blocks))
    config, partitions, _, _, manifest, _, _ = prepare_subset()
    if manifest != protocol["cohort"]:
        raise ValueError("Recorded fit cohort differs from the current verified data.")
    rows = partitions["train"]
    targets = rows[TARGET].to_numpy()
    included, _ = training_mask(targets, candidate.regime == "iqr")
    features = normalized_inputs(rows.loc[included], config)
    lexical = fit_lexical(features)
    matrix = sparse_text_matrix(transform_lexical(lexical, features), candidate)
    target = targets[included]
    model = estimator(candidate).fit(matrix, np.log1p(target) if candidate.target == "log1p" else target)

    def estimate(title, description=None):
        cleaned_title = _clean_text(title)
        if not cleaned_title:
            raise ValueError("Provide a title with readable text.")
        request = pd.DataFrame({"title_clean": [cleaned_title], "description_clean": [_clean_text(description)]})
        prediction = sparse_text_matrix(transform_lexical(lexical, request), candidate)
        return float(predict_days(model, prediction, candidate.target)[0])

    return estimate


def base_candidates():
    yield Candidate("E0", "Global median", "median")
    yield Candidate("B1", "Global mean", "mean", loss="squared")
    yield Candidate("E1", "Type median", "type")
    yield Candidate("E2", "Type + priority median", "type_priority")
    for experiment, kind in zip(("E3", "E4", "E4H"), SIMILARITIES, strict=True):
        for k in K_VALUES:
            yield Candidate(experiment, f"{kind} K={k}", "neighbor", similarity=kind, k=k)
    for block in ("title", "both"):
        for alpha in (.001, .01):
            yield Candidate("E5", f"Quantile {block} alpha={alpha}", "quantile", (block,), alpha=alpha)
        yield Candidate("B2", f"Ridge {block}", "ridge", (block,), loss="squared")
    for experiment, family in TREE_IDS.items():
        for depth in DEPTHS:
            for loss in ("absolute", "squared"):
                yield Candidate(experiment, f"{family} {loss} depth={depth}", family, ("structured",),
                                depth=depth, loss=loss)


def feature_candidates(tree, neighbor):
    structure = ("structured",)
    categories = ("category_history",)
    histories = (*categories, "assignee_history")
    similarity = {"similarity": neighbor.similarity, "k": neighbor.k}

    def feature(experiment, label, blocks):
        return replace(tree, experiment=experiment, variant=label, blocks=(*structure, *blocks), **similarity)

    return [
        feature("E9C", "Category history", categories),
        feature("E9", "Category + assignee history", histories),
        feature("E10C", "Text counts and missingness", ("counts",)),
        feature("E10", "Text counts + TF-IDF", ("counts", "tfidf")),
        feature("E10", "Text counts + MiniLM", ("counts", "minilm")),
        feature("E10", "Text counts + hybrid", ("counts", "tfidf", "minilm")),
        feature("E11S", "Similarity", ("similarity",)),
        feature("E11", "History + similarity", (*histories, "similarity")),
    ]


def compatible_runtime():
    from packaging.version import Version

    installed = {name: version(name) for name in (
        "scikit-learn", "xgboost", "numpy", "pandas", "scipy", "torch", "sentence-transformers", "matplotlib")}
    if Version(installed["xgboost"]) < Version("1.7") or Version(installed["scikit-learn"]) < Version("1.1"):
        raise RuntimeError("Absolute-error tree models require newer libraries. Use requirements.txt.")
    return installed


def paired_intervals(rows, predictions, baseline, challengers):
    losses = predictions[[baseline, *challengers]].sub(rows[TARGET], axis=0).abs()
    weeks = utc_weeks(rows["prediction_at"]).astype("int64")
    rng = np.random.default_rng(SEED)
    draws, n_weeks = _resampled_losses(losses, weeks, rng, 5000)
    sensitivity, n_fortnights = _resampled_losses(losses, (weeks - weeks.min()) // 2, rng, 5000)
    return pd.DataFrame([
        {
            "candidate": key, "gain_days": (losses[baseline] - losses[key]).mean(),
            "weekly_lower": np.quantile(draws[baseline] - draws[key], .025),
            "weekly_upper": np.quantile(draws[baseline] - draws[key], .975),
            "fortnightly_lower": np.quantile(sensitivity[baseline] - sensitivity[key], .025),
            "fortnightly_upper": np.quantile(sensitivity[baseline] - sensitivity[key], .975),
            "weeks": n_weeks, "fortnights": n_fortnights, "replicates": 5000,
        }
        for key in challengers
    ])


def run(output):
    from duration_reporting import write_outputs

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    versions = compatible_runtime()
    config, partitions, folds, split, manifest, _, cohorts = prepare_subset()
    assignments = verified_assignees(cohorts["Validated candidates"], config)
    train, validation = partitions["train"], partitions["val"]
    with threadpool_limits(limits=THREADS):
        started = perf_counter()
        train_embeddings = encode_in_worker(normalized_inputs(train, config))
        train_embedding_seconds = perf_counter() - started
        windows = {
            regime: [Window(fit, score, cutoff, config, assignments, train_embeddings, regime)
                     for fit, score, cutoff in folds]
            for regime in REGIMES
        }
        cv_rows, candidates = [], {}

        def screen(candidate):
            if candidate.key in candidates:
                raise ValueError(f"Duplicate configuration {candidate.key}")
            candidates[candidate.key] = candidate
            for fold, window in enumerate(windows[candidate.regime], 1):
                predictions, duration, _, _ = evaluate(candidate, window)
                point = slice(window.n_fit, None)
                cv_rows.append({
                    "candidate": candidate.key, "fold": fold, "fit_before_utc": window.cutoff.isoformat(),
                    "fit_n": len(window.fit_positions), "score_n": len(window.target[point]),
                    "mae": mean_absolute_error(window.target[point], predictions[point]),
                    "training_seconds": duration,
                    "shared_feature_seconds": window.preparation_seconds,
                    "iqr_lower_days": window.iqr[0] if window.iqr else None,
                    "iqr_upper_days": window.iqr[1] if window.iqr else None,
                })

        def best(predicate):
            averages = pd.DataFrame(cv_rows).groupby("candidate")["mae"].mean()
            return min((candidate for candidate in candidates.values() if predicate(candidate)),
                       key=lambda candidate: (averages[candidate.key], candidate.key))

        original = list(base_candidates())
        for candidate in original:
            for regime in REGIMES:
                screen(replace(candidate, regime=regime))

        tree = best(lambda c: c.regime == "all" and c.experiment in TREE_IDS and c.loss == "absolute")
        neighbor = best(lambda c: c.regime == "all" and c.family == "neighbor")
        extensions = feature_candidates(tree, neighbor)
        for candidate in extensions:
            for regime in REGIMES:
                screen(replace(candidate, regime=regime))
        text = best(lambda c: c.regime == "all" and c.experiment == "E10")
        all_features = replace(text, experiment="E12", variant="History + text + similarity",
                               blocks=(*text.blocks, "category_history", "assignee_history", "similarity"))
        for regime in REGIMES:
            screen(replace(all_features, regime=regime))
            screen(replace(all_features, experiment="E12H", variant="Text + similarity", regime=regime,
                           blocks=(*text.blocks, "similarity")))
            screen(replace(all_features, experiment="E12S", variant="History + text", regime=regime,
                           blocks=(*text.blocks, "category_history", "assignee_history")))

        # Freeze the raw-model choices for matched target-transform comparisons.
        log_controls = [best(lambda c: c.regime == "all" and c.experiment == experiment and c.loss == "absolute")
                        for experiment in TREE_IDS]
        log_controls.extend([text, all_features, best(lambda c: c.regime == "all" and c.experiment == "E5")])
        log_controls.extend(c for c in original if c.experiment == "B2")
        for candidate in log_controls:
            for regime in REGIMES:
                screen(replace(candidate, regime=regime, target="log1p"))

        cv = pd.DataFrame(cv_rows)
        averages = cv.groupby("candidate")["mae"].mean().sort_index().sort_values(kind="stable")
        baseline = next(c for c in original if c.experiment == "E0")
        challengers = [key for key in averages.index if candidates[key].experiment not in {"E0", "B1"}]
        protocol = {
            "seed": SEED, "python": python_version(), "packages": versions, "split": split, "cohort": manifest,
            "training_settings": {
                "rare_category_min_count": MIN_GROUP, "history_prior_weight": HISTORY_SHRINKAGE,
                "retrieval_k": K_VALUES, "min_neighbor_cosine": MIN_COSINE, "prediction_floor_days": 0,
                "estimators": {key: {name: "NaN" if isinstance(value, float) and np.isnan(value) else value
                                     for name, value in estimator(candidate).get_params().items()}
                               for key, candidate in candidates.items()
                               if candidate.family not in {"neighbor", "median", "mean", "type", "type_priority"}},
            },
            "minilm_revision": MODEL_REVISION, "minilm_checkpoint_files_sha256": _checkpoint_files(MODEL_CACHE),
            "ranking": averages.index.tolist(), "cv_selection": averages.index[0], "cv_challengers": challengers[:3],
            "baseline": baseline.key, "tree": tree.key, "neighbor": neighbor.key, "text": text.key,
            "all_features": all_features.key, "train_embedding_seconds": train_embedding_seconds,
            "training_only_iqr_regime": "Global 1.5×IQR on the current fit-window targets.",
            "configurations": {key: asdict(candidate) for key, candidate in candidates.items()},
        }
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

        started = perf_counter()
        val_embeddings = encode_in_worker(normalized_inputs(validation, config))
        protocol["validation_embedding_seconds"] = perf_counter() - started
        embeddings = {field: pd.concat([vectors, val_embeddings[field]], verify_integrity=True)
                      for field, vectors in train_embeddings.items()}
        outer = {regime: Window(train, validation, pd.Timestamp(split["validation_start_utc"]),
                                config, assignments, embeddings, regime) for regime in REGIMES}
        val_predictions, rows = {}, []
        baseline_cv = cv.loc[cv["candidate"].eq(baseline.key)].set_index("fold")["mae"]
        base_prediction = outer["all"].baselines["median"][len(train):]
        base_mae = mean_absolute_error(validation[TARGET], base_prediction)
        fitted_tree = None
        for key, candidate in candidates.items():
            window = outer[candidate.regime]
            predictions, seconds, model, matrix = evaluate(candidate, window, fit_predictions=True)
            holdout = predictions[len(train):]
            val_predictions[key] = holdout
            actual = validation[TARGET].to_numpy()
            mae = mean_absolute_error(actual, holdout)
            fold_values = cv.loc[cv["candidate"].eq(key)].set_index("fold")["mae"]
            rows.append({
                "candidate": key, **asdict(candidate),
                "cv_mae_mean": fold_values.mean(), "cv_mae_std": fold_values.std(ddof=1),
                "training_mae": mean_absolute_error(train[TARGET], predictions[:len(train)]),
                "validation_mae": mae, "validation_rmse": root_mean_squared_error(actual, holdout),
                "validation_r2": r2_score(actual, holdout),
                "validation_spearman": spearmanr(actual, holdout).statistic if np.ptp(holdout) > 0 else np.nan,
                "improvement_pct": 100 * (base_mae - mae) / base_mae,
                "folds_beating_median": int((fold_values < baseline_cv).sum()),
                "training_seconds": seconds, "shared_feature_seconds": window.preparation_seconds,
                "training_fit_n": len(window.fit_positions), "training_scored_n": len(train),
                "validation_n": len(validation), "cv_rank": protocol["ranking"].index(key) + 1,
            })
            if key == all_features.key:
                fitted_tree = (model, matrix[len(train):], candidate)
        predictions = pd.DataFrame(val_predictions, index=validation.index)
        intervals = paired_intervals(validation, predictions, baseline.key, challengers[:3])
        protocol["outer_windows"] = {
            regime: {"fit_n": int(len(window.fit_positions)), "iqr_fence": window.iqr,
                     "shared_feature_seconds": window.preparation_seconds}
            for regime, window in outer.items()
        }
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        return write_outputs(output, pd.DataFrame(rows).sort_values("cv_rank"), cv, predictions,
                             validation, outer, protocol, intervals, fitted_tree)
