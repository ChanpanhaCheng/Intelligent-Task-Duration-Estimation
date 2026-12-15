"""Train and compare hybrid NLP duration pipelines on the frozen Jira C-Subset."""

from dataclasses import asdict, dataclass, replace
from functools import cached_property
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import importlib
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from development_experiment import RIDGE_PARAMS, SEED
from duration_features import completion_mask, training_mask, verified_assignees
from hybrid_features import (
    K_VALUES, SCOPE_PROMPTS, FittedFeatures, Representation, Retrieval,
    historical_features, retrieval_summary, semantic_scope, task_features,
)
from preprocessing import TARGET
from semantic import ROOT, encode
from subset_data import prepare_subset
from subset_experiment import MODEL_CACHE, MODEL_REVISION, _checkpoint_files

FIT_CACHE = ROOT / "artifacts" / "hybrid-duration" / "embeddings"
MEDIAN, INCUMBENT, PRIOR_TUNED = "E0", "E1", "E2"
THREADS = 4
PRACTICAL_GAIN = .5


@dataclass(frozen=True)
class Trial:
    key: str
    label: str
    groups: tuple = ("lexical",)
    rep: Representation = Representation()
    regime: str = "iqr"
    target: str = "log1p"
    model: str = "ridge"
    loss: str = "squared"
    alpha: float = 1.
    similarity: str = "semantic"
    k: int = 20


class Window:
    """One chronological split; score outcomes never enter the feature bank."""

    def __init__(self, fit, score, cutoff, features, vectors, assigned, prompts):
        self.fit = fit
        self.cutoff = cutoff
        metadata = ["issue_key", "prediction_at"]
        self.requests = pd.concat([fit[metadata], score[metadata]], verify_integrity=True)
        if (not fit["resolved_at"].lt(cutoff).all() or not fit["prediction_at"].lt(cutoff).all()
                or not score["prediction_at"].ge(cutoff).all()):
            raise ValueError("Invalid chronological feature window.")
        self.frame = features.loc[self.requests.index]
        self.vectors = vectors
        self.assigned = assigned.loc[self.requests.index]
        self.prompts = prompts
        self.actual = fit[TARGET].to_numpy()
        self.n = len(fit)
        self.fitting_mask, self.fence = training_mask(self.actual, True)
        self.matrices, self.retrieval_indices, self.similarities = {}, {}, {}

    def training(self, trial):
        if trial.regime == "iqr":
            positions = np.flatnonzero(self.fitting_mask)
            return positions, self.actual[positions]
        if trial.regime == "winsor":
            return np.arange(self.n), np.clip(self.actual, *self.fence)
        return np.arange(self.n), self.actual

    @cached_property
    def history(self):
        return historical_features(self.requests, self.frame, self.assigned, self.fit, self.frame.iloc[:self.n],
                                   self.assigned.iloc[:self.n], self.cutoff)

    @cached_property
    def eligible(self):
        return completion_mask(self.requests, self.fit, self.cutoff)

    def retrieval(self, trial):
        active, _ = self.training(trial)
        rep = replace(trial.rep, mini_layout="separate", mini_mode="truncate", mini_pca=0,
                      lexical_weight=1., semantic_weight=1., description_weight=1., tree=False)
        key = (tuple(active), rep)
        if key not in self.retrieval_indices:
            index = Retrieval(self.frame.iloc[active], self.frame.iloc[:self.n], self.vectors, rep)
            self.retrieval_indices[key] = index, index.scores(self.frame, self.vectors)
        index, similarities = self.retrieval_indices[key]
        selected = (key, trial.similarity, trial.k)
        if selected not in self.similarities:
            self.similarities[selected] = retrieval_summary(
                similarities[trial.similarity], self.eligible, self.actual, trial.k,
            )
        return index, self.similarities[selected]

    def matrix(self, trial):
        cache_key = (trial.rep, trial.groups, trial.regime == "iqr",
                     trial.similarity if "retrieval" in trial.groups else "",
                     trial.k if "retrieval" in trial.groups else 0)
        if cache_key in self.matrices:
            return self.matrices[cache_key]
        active, _ = self.training(trial)
        extra, index = {}, None
        if "history" in trial.groups:
            extra["history"] = self.history[0]
        if "retrieval" in trial.groups:
            index, extra["retrieval"] = self.retrieval(trial)
        if "semantic_scope" in trial.groups:
            extra["semantic_scope"] = semantic_scope(self.frame, self.vectors, self.prompts)
        pipeline = FittedFeatures(self.frame.iloc[active], self.vectors,
                                  {name: values[active] for name, values in extra.items()},
                                  trial.groups, trial.rep)
        matrix = pipeline.transform(self.frame, self.vectors, extra)
        self.matrices[cache_key] = matrix, pipeline, index
        return self.matrices[cache_key]


def model_for(trial):
    absolute = trial.loss == "absolute"
    common = dict(n_estimators=48, max_depth=3, random_state=SEED)
    if trial.model == "ridge":
        return Ridge(**{**RIDGE_PARAMS, "alpha": trial.alpha}, random_state=SEED)
    if trial.model == "huber":
        return HuberRegressor(alpha=.001, epsilon=1.35, max_iter=2000, tol=1e-5)
    if trial.model == "quantile":
        return QuantileRegressor(quantile=.5, alpha=.001, solver="highs")
    if trial.model == "forest":
        return RandomForestRegressor(**common, min_samples_leaf=8, n_jobs=1,
                                     criterion="absolute_error" if absolute else "squared_error")
    if trial.model == "boosting":
        return GradientBoostingRegressor(**common, min_samples_leaf=8, learning_rate=.05,
                                         loss="absolute_error" if absolute else "squared_error")
    if trial.model == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(**common, learning_rate=.05, min_child_weight=8, n_jobs=1,
                            objective="reg:absoluteerror" if absolute else "reg:squarederror")
    if trial.model == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**common, learning_rate=.05, min_child_samples=8, n_jobs=1, verbosity=-1,
                            objective="regression_l1" if absolute else "regression")
    if trial.model == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(iterations=48, depth=3, random_seed=SEED, learning_rate=.05, thread_count=1,
                                 verbose=False, allow_writing_files=False, loss_function="MAE" if absolute else "RMSE")
    raise ValueError(trial.model)


def forecast(model, matrix, target):
    if isinstance(model, float):
        return np.full(len(matrix), model)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
        result = model.predict(matrix)
    if target == "log1p":
        result = np.expm1(result)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite duration forecast.")
    return np.maximum(result, 0.)


def evaluate(trial, window, score):
    started = perf_counter()
    locations, labels = window.training(trial)
    if trial.model == "median":
        model = float(np.median(labels))
        predictions = np.full(len(window.requests), model)
        matrix, pipeline, index, converged = None, None, None, True
    elif trial.model == "retrieval":
        index, extras = window.retrieval(trial)
        predictions = extras[:, 0]
        model, matrix, pipeline, converged = None, extras, None, True
    else:
        matrix, pipeline, index = window.matrix(trial)
        model = model_for(trial)
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(matrix[locations], np.log1p(labels) if trial.target == "log1p" else labels)
        converged = not any(issubclass(record.category, ConvergenceWarning) for record in log)
        predictions = forecast(model, matrix, trial.target)
    seconds = perf_counter() - started
    actual = score[TARGET].to_numpy()
    held = predictions[window.n:]
    metrics = {
        "experiment": trial.key, "mae": mean_absolute_error(actual, held),
        "rmse": root_mean_squared_error(actual, held), "r2": r2_score(actual, held),
        "spearman": spearmanr(actual, held).statistic if np.ptp(held) > 0 else np.nan,
        "training_mae": mean_absolute_error(window.actual, predictions[:window.n]),
        "fit_n": len(locations), "common_training_n": window.n, "score_n": len(actual),
        "feature_dimensions": matrix.shape[1] if matrix is not None else 0,
        "semantic_dimensions": json.dumps(pipeline.semantic_dimensions) if pipeline else "{}",
        "training_seconds": seconds, "converged": converged, "cutoff": window.cutoff.isoformat(),
        "tail_n": int((actual > 20).sum()),
        "tail_mae": mean_absolute_error(actual[actual > 20], held[actual > 20]) if (actual > 20).any() else np.nan,
    }
    return metrics, held, (model, pipeline, index)


def make_bundle(trial, fitted, window, config, checkpoint):
    model, pipeline, retrieval = fitted
    include_history = "history" in trial.groups or "retrieval" in trial.groups or trial.model == "retrieval"
    return {
        "trial": trial, "model": model, "transformer": pipeline, "retrieval": retrieval,
        "reference": window.fit[[TARGET, "issue_key", "prediction_at", "resolved_at"]].copy() if include_history else None,
        "reference_features": window.frame.iloc[:window.n].copy() if include_history else None,
        "reference_identities": window.assigned.iloc[:window.n].copy() if include_history else None,
        "scope_prompts": window.prompts if "semantic_scope" in trial.groups else None,
        "cutoff": window.cutoff, "config": config, "checkpoint": checkpoint,
    }


def predict_verified(bundle, rows, assignees=None, *, cache=FIT_CACHE):
    """Score verified work-start requests, including verified blank descriptions."""
    rows = rows.assign(prediction_at=pd.to_datetime(rows["prediction_at"], utc=True, format="mixed"))
    if not rows["prediction_at"].ge(bundle["cutoff"]).all():
        raise ValueError("Prediction timestamps must be at or after the training cutoff.")
    trial = bundle["trial"]
    if trial.model == "median":
        return forecast(bundle["model"], rows, trial.target)
    features = task_features(rows, bundle["config"], development_only=False)
    vectors = (encode(features, cache, bundle["checkpoint"])
               if any(group in trial.groups for group in ("semantic", "semantic_scope", "retrieval"))
               or trial.model == "retrieval" else {})
    extra = {}
    reference = bundle["reference"]
    if "history" in trial.groups:
        ids = assignees.reindex(rows.index) if assignees is not None else pd.Series(pd.NA, index=rows.index, dtype="string")
        extra["history"], _ = historical_features(rows, features, ids, reference, bundle["reference_features"],
                                                  bundle["reference_identities"], bundle["cutoff"])
    if "retrieval" in trial.groups or trial.model == "retrieval":
        eligible = completion_mask(rows, reference, bundle["cutoff"])
        scores = bundle["retrieval"].scores(features, vectors)[trial.similarity]
        extra["retrieval"] = retrieval_summary(scores, eligible, reference[TARGET].to_numpy(), trial.k)
        if trial.model == "retrieval":
            return extra["retrieval"][:, 0]
    if "semantic_scope" in trial.groups:
        extra["semantic_scope"] = semantic_scope(features, vectors, bundle["scope_prompts"])
    matrix = bundle["transformer"].transform(features, vectors, extra)
    return forecast(bundle["model"], matrix, trial.target)


def installed_models():
    optional_path = os.environ.get("HYBRID_OPTIONAL_PATH")
    if optional_path:
        sys.path.insert(0, optional_path)
    versions, unavailable = {}, {}
    for name in ("xgboost", "lightgbm", "catboost"):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as error:
            unavailable[name] = str(error)
        else:
            versions[name] = module.__version__
    return versions, unavailable


def combined_assets(train, validation):
    return {key: pd.concat([values, validation[key]], verify_integrity=True) for key, values in train.items()}


def learning_curve(trial, fit, holdout, cutoff, inputs, assets, assignees, prompts):
    rows = []
    for fraction in (.25, .5, .75, 1.):
        end = fit["prediction_at"].iloc[int(np.ceil(len(fit) * fraction)) - 1]
        prefix = fit.loc[fit["prediction_at"].le(end)]
        window = Window(prefix, holdout, cutoff, inputs, assets, assignees, prompts)
        for candidate in (Trial(MEDIAN, "Global median", regime="all", target="raw", model="median"), trial):
            if candidate.key == MEDIAN and trial.key == MEDIAN and rows and rows[-1]["fraction"] == fraction:
                continue
            metric, _, _ = evaluate(candidate, window, holdout)
            rows.append({"fraction": fraction, "prefix_n": len(prefix), **metric})
    return pd.DataFrame(rows)


def permutation_importance(trial, fitted, window, actual):
    model, pipeline, _ = fitted
    if pipeline is None:
        return pd.DataFrame(columns=["block", "mae_increase_mean", "mae_increase_sd"])
    from scipy import sparse

    matrix = window.matrix(trial)[0][window.n:]
    baseline = mean_absolute_error(actual, forecast(model, matrix, trial.target))
    names, widths = [], []
    if pipeline.lexical:
        names.append("Lexical")
        widths.append(pipeline.lexical_svd.n_components if pipeline.lexical_svd is not None else
                      sum(len(vectorizer.vocabulary_) for _, vectorizer in pipeline.lexical))
    if pipeline.semantic:
        names.append("Semantic")
        widths.append(sum(pipeline.semantic_dimensions.values()))
    if pipeline.categories is not None:
        names.append("Categorical")
        widths.append(sum(map(len, pipeline.categories.categories_)))
    if pipeline.scaler is not None:
        names.append("Numeric")
        widths.append(pipeline.scaler.n_features_in_)
    if sum(widths) != matrix.shape[1]:
        return pd.DataFrame(columns=["block", "mae_increase_mean", "mae_increase_sd"])
    rng = np.random.default_rng(SEED)
    rows, start = [], 0
    for label, width in zip(names, widths, strict=True):
        end = start + width
        shifts = []
        for _ in range(20):
            pieces = [matrix[:, :start], matrix[rng.permutation(len(actual)), start:end], matrix[:, end:]]
            modified = sparse.hstack(pieces, format="csr") if sparse.issparse(matrix) else np.column_stack(pieces)
            shifts.append(mean_absolute_error(actual, forecast(model, modified, trial.target)) - baseline)
        rows.append({"block": label, "mae_increase_mean": np.mean(shifts), "mae_increase_sd": np.std(shifts, ddof=1)})
        start = end
    return pd.DataFrame(rows)


def run(output):
    from hybrid_reporting import feature_audit, publish

    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    available, unavailable = installed_models()
    config, partitions, folds, split, manifest, _, cohorts = prepare_subset()
    fit, validation = partitions["train"], partitions["val"]
    assignments = verified_assignees(cohorts["Validated candidates"], config)
    fit_features = task_features(fit, config)
    checkpoint_files = _checkpoint_files(MODEL_CACHE)
    checkpoint = sha256(json.dumps(checkpoint_files, sort_keys=True).encode()).hexdigest()
    audit = feature_audit(partitions, cohorts, assignments, fit_features)
    audit.to_csv(directory / "feature_audit.csv", index=False)
    prompt_text = pd.Series(list(SCOPE_PROMPTS.values()))
    prompt_frame = pd.DataFrame({"title": prompt_text, "description": "", "combined": prompt_text})
    trials, fold_rows, phase_notes = {}, [], []
    with threadpool_limits(limits=THREADS):
        assets = encode(fit_features, FIT_CACHE, checkpoint)
        prompts = encode(prompt_frame, FIT_CACHE, checkpoint)["combined:truncate"].to_numpy()
        windows = [(Window(train, holdout, cutoff, fit_features, assets, assignments, prompts), holdout)
                   for train, holdout, cutoff in folds]

        def screen(trial):
            if trial.key in trials:
                raise ValueError(f"Repeated study key {trial.key}.")
            trials[trial.key] = trial
            for fold, (window, holdout) in enumerate(windows, 1):
                metrics, _, _ = evaluate(trial, window, holdout)
                fold_rows.append({"fold": fold, **metrics})

        def best(keys):
            stats = pd.DataFrame(fold_rows)
            stats = stats.loc[stats["experiment"].isin(keys)].groupby("experiment").agg(
                mae=("mae", "mean"), converged=("converged", "all"),
            )
            feasible = stats.loc[stats["converged"]]
            if feasible.empty:
                raise ValueError("Study stage has no converged configuration.")
            return trials[feasible.sort_values("mae", kind="stable").index[0]]

        def cv_mae(key):
            return float(np.mean([row["mae"] for row in fold_rows if row["experiment"] == key]))

        screen(Trial(MEDIAN, "Unfiltered fit median", groups=(), regime="all", target="raw", model="median"))
        benchmark = Representation(cleaner="baseline", max_features=1200, min_df=1)
        screen(Trial(INCUMBENT, "A3 Ridge exact replay", rep=benchmark))
        screen(Trial(PRIOR_TUNED, "L1 Ridge exact replay", rep=replace(benchmark, description_weight=2.)))
        lexical = Trial("T00", "Technical-aware word TF-IDF")
        lexical_variants = [
            ("Minimal cleaning", {"cleaner": "minimal"}), ("Title only", {"layout": "title"}),
            ("Description only", {"layout": "description"}), ("Combined text", {"layout": "combined"}),
            ("Words 1–1", {"word_ngram": (1, 1)}), ("Words 1–3", {"word_ngram": (1, 3)}),
            ("Characters 3–5", {"analyzer": "char"}), ("Characters 3–6", {"analyzer": "char", "char_ngram": (3, 6)}),
            ("Words and characters", {"analyzer": "both"}),
        ]
        screen(lexical)
        first = ["T00"]
        for index, (label, settings) in enumerate(lexical_variants, 1):
            key = f"T{index:02}"
            screen(replace(lexical, key=key, label=label, rep=replace(lexical.rep, **settings)))
            first.append(key)
        lexical_base = best(first)
        second = [lexical_base.key]
        for index, (field, value) in enumerate(
            [("max_features", 500), ("max_features", 2000), ("max_features", 5000),
             ("min_df", 3), ("min_df", 5), ("sublinear", False)], 10
        ):
            key = f"T{index:02}"
            screen(replace(lexical_base, key=key, label=f"{lexical_base.key} · {field}={value}",
                           rep=replace(lexical_base.rep, **{field: value})))
            second.append(key)
        lex = replace(best(second), key="E3", label="CV-selected TF-IDF")
        screen(lex)
        phase_notes.append({"phase": "Text cleaning and lexical search", "carried": best(second).key,
                            "mean_cv_mae": cv_mae(lex.key)})

        semantic_trial = Trial("M00", "Separate MiniLM with truncation", groups=("semantic",))
        screen(semantic_trial)
        semantic_screen = ["M00"]
        for index, layout in enumerate(("title", "description", "combined"), 1):
            key = f"M{index:02}"
            screen(replace(semantic_trial, key=key, label=f"{layout} MiniLM",
                           rep=replace(semantic_trial.rep, mini_layout=layout)))
            semantic_screen.append(key)
        training_long = int(assets["description:tokens"].gt(256).sum())
        mini_base = best(semantic_screen)
        if training_long:
            for number, mode in enumerate(("chunk", "length_weighted"), 4):
                for suffix, layout in (("s", "separate"), ("c", "combined")):
                    key = f"M{number:02}{suffix}"
                    screen(replace(semantic_trial, key=key, label=f"{layout} MiniLM · {mode}",
                                   rep=replace(semantic_trial.rep, mini_layout=layout, mini_mode=mode)))
                    semantic_screen.append(key)
        semantic_full = best(semantic_screen)
        mini_all = [semantic_full.key]
        for size in (32, 64, 128):
            key = f"MP{size}"
            screen(replace(semantic_full, key=key, label=f"{semantic_full.key} · PCA {size}",
                           rep=replace(semantic_full.rep, mini_pca=size)))
            mini_all.append(key)
        mini = replace(best(mini_all), key="E4", label="CV-selected MiniLM")
        screen(mini)
        phase_notes.append({"phase": "Frozen MiniLM", "carried": best(mini_all).key, "mean_cv_mae": cv_mae("E4"),
                            "train_long_descriptions": training_long, "truncation_anchor": mini_base.key})

        hybrid_rep = replace(lex.rep, mini_layout=semantic_full.rep.mini_layout, mini_mode=semantic_full.rep.mini_mode)
        hybrid = Trial("E5", "Unit-block TF-IDF + MiniLM", groups=("lexical", "semantic"), rep=hybrid_rep)
        screen(hybrid)
        weight_keys = []
        for field, values in [("lexical_weight", (.25, .5, 2., 4.)), ("semantic_weight", (.25, .5, 2., 4.)),
                              ("description_weight", (.5, 2.))]:
            prefix = {"lexical_weight": "WL", "semantic_weight": "WM", "description_weight": "WD"}[field]
            for number, value in enumerate(values, 1):
                key = f"{prefix}{number}"
                screen(replace(hybrid, key=key, label=f"{field}={value:g}",
                               rep=replace(hybrid.rep, **{field: value})))
                weight_keys.append(key)
        strongest_weight = best(weight_keys)
        for alpha in (.1, 10.):
            key = f"WA{alpha:g}"
            screen(replace(strongest_weight, key=key, label=f"{strongest_weight.key} · alpha={alpha:g}", alpha=alpha))
            weight_keys.append(key)
        weighted = replace(best(weight_keys), key="E6", label="CV-selected weighted fusion")
        screen(weighted)
        best_reduced = min((f"MP{dimension}" for dimension in (32, 64, 128)), key=cv_mae)
        reduced = replace(hybrid, key="E7", label="Unit hybrid with reduced MiniLM",
                          rep=replace(hybrid.rep, mini_pca=trials[best_reduced].rep.mini_pca))
        screen(reduced)
        phase_notes.append({"phase": "Feature fusion and weights", "carried": best(["E3", "E4", "E5", "E6", "E7"]).key,
                            "mean_cv_mae": min(cv_mae(key) for key in ("E3", "E4", "E5", "E6", "E7"))})

        for key, group, label in [
            ("X1", "complexity", "Complexity counts only"),
            ("X2", "indicators", "Task keyword indicators only"),
            ("X3", "semantic_scope", "MiniLM task-prompt similarities only"),
            ("X4", "structured", "Structured context only"),
            ("X5", "history", "Robust causal history only"),
        ]:
            screen(Trial(key, label, groups=(group,)))

        for key, anchor, feature, label in [
            ("E8", lex, "complexity", "TF-IDF + complexity counts"),
            ("E9", mini, "complexity", "MiniLM + complexity counts"),
            ("E10", hybrid, "complexity", "Hybrid + complexity counts"),
            ("S1", hybrid, "indicators", "Hybrid + task keyword indicators"),
            ("S2", hybrid, "semantic_scope", "Hybrid + MiniLM task-prompt similarities"),
            ("E11", hybrid, "structured", "Hybrid + verified structure and project"),
            ("E12", hybrid, "history", "Hybrid + causal robust history"),
        ]:
            screen(replace(anchor, key=key, label=label, groups=(*anchor.groups, feature)))
        phase_notes.append({"phase": "Complexity, structure and history", "carried": best(
            ["E5", "E10", "S1", "S2", "E11", "E12"]).key})

        retrieval_keys = []
        for similarity in ("lexical", "semantic", "hybrid"):
            for k in K_VALUES:
                key = f"N-{similarity}-{k}"
                screen(Trial(key, f"{similarity} causal neighbor median, K={k}", groups=("retrieval",),
                             rep=hybrid.rep, model="retrieval", similarity=similarity, k=k))
                retrieval_keys.append(key)
        retrieval_best = best(retrieval_keys)
        screen(replace(hybrid, key="E13", label="Hybrid + CV-selected causal retrieval",
                       groups=(*hybrid.groups, "retrieval"), similarity=retrieval_best.similarity, k=retrieval_best.k))
        # Require a positive CV margin and directionally consistent folds before adding a group.
        frame = pd.DataFrame(fold_rows).pivot(index="fold", columns="experiment", values="mae")
        options = {"E10": "complexity", "S1": "indicators", "S2": "semantic_scope",
                   "E11": "structured", "E12": "history", "E13": "retrieval"}
        supported = [group for key, group in options.items() if cv_mae("E5") - cv_mae(key) > .01
                     and int((frame[key] < frame["E5"]).sum()) >= 3]
        screen(replace(hybrid, key="E14", label="Hybrid + CV-supported groups", groups=(*hybrid.groups, *supported),
                       similarity=retrieval_best.similarity, k=retrieval_best.k))
        phase_notes.append({"phase": "As-of similarity and selected groups", "carried": retrieval_best.key,
                            "selected_extra_groups": supported, "mean_cv_mae": cv_mae(retrieval_best.key)})

        feature_winner = best([f"E{i}" for i in range(3, 15)] + ["S1", "S2"])
        for regime in ("all", "winsor", "iqr"):
            for target in ("raw", "log1p"):
                key = f"R-{regime}-{target}"
                screen(replace(feature_winner, key=key, label=f"{feature_winner.key} · {regime} / {target}",
                               regime=regime, target=target))
        screen(replace(feature_winner, key="H1", label=f"Huber on {feature_winner.key}", model="huber"))
        screen(replace(feature_winner, key="Q1", label=f"Median quantile on {feature_winner.key}",
                       model="quantile", loss="absolute"))
        reduced_rep = replace(feature_winner.rep, tree=True)
        screen(replace(feature_winner, key="R-tree-control", label="Ridge with matched tree representation",
                       rep=reduced_rep))
        for family in ("forest", "boosting", *available):
            for loss in ("squared", "absolute"):
                key = f"G-{family}-{loss}"
                screen(replace(feature_winner, key=key, label=f"{family} · {loss} objective",
                               model=family, loss=loss, rep=reduced_rep))

        fold_table = pd.DataFrame(fold_rows)
        ranking = fold_table.groupby("experiment")["mae"].mean().sort_index().sort_values(kind="stable")
        champion = best(list(trials))
        new_challenger = best([key for key in trials if key not in (MEDIAN, INCUMBENT, PRIOR_TUNED)])
        frozen_challenger = best([key for key in trials if key != MEDIAN])
        if champion.key == MEDIAN:
            champion = frozen_challenger
        phase_notes.append({"phase": "Target treatment and regression families", "carried": frozen_challenger.key,
                            "mean_cv_mae": cv_mae(frozen_challenger.key)})
        protocol = {
            "phase_notes": phase_notes, "seed": SEED, "cohort": manifest, "split": split,
            "minilm_revision": MODEL_REVISION, "checkpoint_files": checkpoint_files, "checkpoint_hash": checkpoint,
            "versions": {**available, **{name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "sentence-transformers", "torch")}},
            "skipped_optional_families": unavailable, "ranking": ranking.index.tolist(),
            "cv_leader": best(list(trials)).key, "frozen_challenger": frozen_challenger.key,
            "best_new_cv_candidate": new_challenger.key, "best_new_representation": feature_winner.key,
            "lexical_search_winner": best(second).key, "semantic_search_winner": best(mini_all).key, "semantic_fusion_anchor": semantic_full.key,
            "lexical_screen_anchor": lexical_base.key, "weighted_screen_winner": best(weight_keys).key,
            "retrieval_search_winner": retrieval_best.key, "support_threshold_days": .01,
            "practical_threshold_days": PRACTICAL_GAIN, "trials": {key: asdict(t) for key, t in trials.items()},
            "semantic_scope_prompts": SCOPE_PROMPTS,
            "training_policy": {"tail_threshold_days": 20, "history_recent_days": 90, "neighbors": K_VALUES,
                                "ridge": {**RIDGE_PARAMS, "random_state": SEED}, "tree_iterations": 48,
                                "tree_depth": 3, "main_comparison_regime": "train-only IQR + log1p"},
        }
        (directory / "experiment_config.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

        validation_features = task_features(validation, config)
        validation_assets = encode(validation_features, FIT_CACHE, checkpoint)
        feature_frame = pd.concat([fit_features, validation_features], verify_integrity=True)
        embeddings = combined_assets(assets, validation_assets)
        cutoff = pd.Timestamp(split["validation_start_utc"])
        outer = Window(fit, validation, cutoff, feature_frame, embeddings, assignments, prompts)
        predictions, measurements, saved, importance = {}, [], {}, None
        save_keys = {MEDIAN, INCUMBENT, PRIOR_TUNED, frozen_challenger.key, new_challenger.key, feature_winner.key}
        for key, trial in trials.items():
            metrics, held, fitted = evaluate(trial, outer, validation)
            measurements.append(metrics)
            predictions[key] = held
            if key in save_keys:
                saved[key] = make_bundle(trial, fitted, outer, config, checkpoint)
            if key == frozen_challenger.key:
                importance = permutation_importance(trial, fitted, outer, validation[TARGET].to_numpy())
        predictions = pd.DataFrame(predictions, index=validation.index)
        previous = pd.read_csv(ROOT / "experiment" / "ridge_validation" / "validation_predictions.csv")
        for current, old in ((MEDIAN, "Median"), (INCUMBENT, "A3"), (PRIOR_TUNED, "L1")):
            old_predictions = previous.loc[previous["experiment"].eq(old)]
            if old_predictions["issue_key"].tolist() != validation["issue_key"].tolist():
                raise AssertionError(f"Replay cohort changed for {old}.")
            np.testing.assert_allclose(predictions[current], old_predictions["prediction_days"], rtol=0, atol=1e-10)
        model_path = directory / "selected_models.joblib"
        joblib.dump(saved, model_path, compress=3)
        loaded = joblib.load(model_path)
        # Deterministic predictions on a small replay batch with both description conditions.
        replay = validation.loc[validation_features["has_description"].eq(0)].head(2)
        replay = pd.concat([replay, validation.loc[validation_features["has_description"].eq(1)].head(2)])
        request = replay.drop(columns=[TARGET, "resolved_at"])
        blank_request = request.loc[validation_features.loc[request.index, "has_description"].eq(0)].drop(columns="Description")
        described_request = request.loc[validation_features.loc[request.index, "has_description"].eq(1)]
        for key in loaded:
            for batch in (blank_request, described_request):
                restored = predict_verified(loaded[key], batch, assignments)
                np.testing.assert_allclose(restored, predictions.loc[batch.index, key], rtol=0, atol=2e-5)
        (directory / "saved_model_verification.json").write_text(json.dumps({
            "sha256": sha256(model_path.read_bytes()).hexdigest(), "saved_models": sorted(loaded),
            "verified_title_only_requests": int(validation_features.loc[replay.index, "has_description"].eq(0).sum()),
            "verified_with_description_requests": int(validation_features.loc[replay.index, "has_description"].eq(1).sum()),
            "prediction_tolerance_days": 2e-5,
        }, indent=2) + "\n", encoding="utf-8")
        curves = learning_curve(champion, fit, validation, cutoff, feature_frame, embeddings, assignments, prompts)
        return publish(directory, protocol, trials, pd.DataFrame(measurements), fold_table, predictions,
                       validation, outer, audit, curves, importance, assets, validation_assets)
