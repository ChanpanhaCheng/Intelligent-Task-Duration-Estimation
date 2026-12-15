"""Verified work-start inputs and fold-fitted feature blocks."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from cohorts import HISTORICAL_KEYS, VALIDATION_START
from duration_features import completion_mask, verified_assignees
from feature_configuration import load_config
from hybrid_features import Representation, clean_technical, fit_lexical, lexical_text
from preprocessing import (TARGET, PRIORITY_MAPPING, TYPE_MAPPING, _categories, _read_development_rows,
                           chronological_folds, development_partitions, load_development, validate_tasks)
import semantic
from subset_data import _verified_fields
from subset_experiment import MODEL_CACHE, MODEL_REVISION, _checkpoint_files

SEED = 42
CATEGORIES = ["task_type_standard", "priority_standard", "project_id", "description state"]
FEATURES = {
    "F1": ("structured",),
    "F2": ("assignee", "task_project", "recent_completion"),
    "F3": ("structured", "assignee", "task_project", "recent_completion"),
    "F4": ("structured", "assignee", "task_project", "recent_completion", "description MiniLM"),
    "F5": ("structured", "assignee", "task_project", "recent_completion", "title MiniLM"),
    "F6": ("structured", "assignee", "task_project", "recent_completion", "TF-IDF"),
    "F7": ("structured", "assignee", "task_project", "recent_completion", "TF-IDF", "title MiniLM", "description MiniLM"),
    "F8": ("structured", "assignee", "task_project", "recent_completion", "SVD", "PCA"),
    "F8-select": ("structured", "assignee", "task_project", "recent_completion", "selected TF-IDF", "PCA"),
    "F3 minus assignee": ("structured", "task_project", "recent_completion"),
    "F3 minus task/project": ("structured", "assignee", "recent_completion"),
    "F3 minus completions": ("structured", "assignee", "task_project"),
}


def load_study(root):
    """Match the prior study's pre-IQR export by issue, archive fields and exact fold boundaries."""
    config = load_config("C-Subset")
    original, audit = load_development()
    assert audit["dataset_sha256"] == config["dataset_sha256"]
    parent, _ = _read_development_rows(root / "artifacts/preprocessing/cleaned.csv")
    alias = {"target_exported": TARGET, "assignee_average_exported": "assignee_average_completion_days",
             "prior_count_exported": "prior_completed_tasks_used", "average_source_exported": "average_source"}
    columns = ["issue_key", "title", "Description", "task_type", "Priority", "priority_value",
               "actual_start_date", "assignee_id", "Created", "Resolved", "Resolution", *alias]
    archived, _ = validate_tasks(parent[columns].rename(columns=alias))
    fields = list(original.columns.drop("issue_key"))
    pd.testing.assert_frame_equal(original.set_index("issue_key")[fields].sort_index(),
                                  archived.set_index("issue_key")[fields].sort_index(),
                                  check_exact=False, atol=5.1e-9, rtol=0)
    rows = original.sort_values(["prediction_at", "issue_key"]).reset_index(drop=True)
    assert not rows["issue_key"].isin(HISTORICAL_KEYS).any()
    parts, split = development_partitions(rows)
    train, mature = parts["train"], parts["val"]
    observed = rows.loc[rows["prediction_at"].ge(VALIDATION_START)]
    assert [len(x) for x in (rows, train, mature, observed)] == [1501, 1222, 251, 265]
    # Recreate prior membership independently from the archived pre-IQR rows and compare exact IDs.
    archive_parts, _ = development_partitions(archived)
    assert train["issue_key"].tolist() == archive_parts["train"]["issue_key"].tolist()
    assert mature["issue_key"].tolist() == archive_parts["val"]["issue_key"].tolist()
    archive_observed = archived.loc[archived["prediction_at"].ge(VALIDATION_START)]
    assert set(observed["issue_key"]) == set(archive_observed["issue_key"])
    folds = list(chronological_folds(train, 5))
    dates = ["2024-05-23 09:31:14.920", "2024-10-15 06:10:09.293", "2025-01-09 14:12:49.199",
             "2025-03-13 13:23:55.176", "2025-07-14 05:56:50.285"]
    assert [cut for _, _, cut in folds] == list(pd.to_datetime(dates, utc=True))
    assert [(len(f), len(v)) for f, v, _ in folds] == [(n, 203) for n in (189, 391, 594, 790, 1004)]
    for (fit, score, _), (old_fit, old_score, _) in zip(folds, chronological_folds(archive_parts["train"], 5), strict=True):
        assert fit["issue_key"].tolist() == old_fit["issue_key"].tolist()
        assert score["issue_key"].tolist() == old_score["issue_key"].tolist()
    return rows, train, mature, observed, folds, split, config


def load_inputs(root, rows, config):
    verified, _ = _verified_fields(rows, config)
    ids = verified_assignees(rows, config)
    title = verified["title"].where(verified["title_evidence"].notna(), "").fillna("").str.strip()
    desc = verified["Description"].where(verified["Description_evidence"].notna(), "").fillna("").str.strip()
    state = pd.Series("Unknown", index=rows.index)
    state.loc[verified["Description_evidence"].notna()] = "Verified blank"
    state.loc[verified["Description_evidence"].notna() & desc.ne("")] = "Verified present"
    categories = pd.DataFrame({
        CATEGORIES[0]: _categories(verified["task_type"], TYPE_MAPPING, "Other").where(
            verified["task_type_evidence"].notna(), "Unverified"),
        CATEGORIES[1]: _categories(verified["Priority"], PRIORITY_MAPPING, "Unknown").where(
            verified["Priority_evidence"].notna(), "Unverified"),
        CATEGORIES[2]: rows["project_id"], CATEGORIES[3]: state,
    })
    words = pd.DataFrame({"title words": np.log1p(title.str.split().str.len().astype(float)),
                          "description words": np.log1p(desc.str.split().str.len().astype(float))})
    clock = pd.DataFrame({
        "start weekday": rows["prediction_at"].dt.day_of_week,
        "start month": rows["prediction_at"].dt.month,
        "weekend": rows["prediction_at"].dt.day_of_week.ge(5).astype(int),
        "creation to start": np.log1p((rows["prediction_at"] - rows["created_at"]).dt.total_seconds() / 86400),
    })
    text = pd.DataFrame({"title": title.map(clean_technical), "description": desc.map(clean_technical)})
    text["combined"] = (text["title"] + " " + text["description"]).str.strip()
    hybrid = json.loads((root / "experiment/hybrid_duration/experiment_config.json").read_text())
    params = hybrid["trials"]["E6"]["rep"]
    rep = Representation(**{**params, "word_ngram": tuple(params["word_ngram"]), "char_ngram": tuple(params["char_ngram"])})
    checkpoint = sha256(json.dumps(_checkpoint_files(MODEL_CACHE), sort_keys=True).encode()).hexdigest()
    assert checkpoint == hybrid["checkpoint_hash"] and MODEL_REVISION == hybrid["minilm_revision"]
    old_cache = root / "artifacts/hybrid-duration/embeddings"
    payload = text[list(semantic.FIELDS)].to_json(orient="records", force_ascii=False)
    digest = sha256((checkpoint + sha256(Path(semantic.__file__).read_bytes()).hexdigest() + payload).encode()).hexdigest()
    if (old_cache / f"{digest}.npz").is_file():
        vectors = semantic.encode(text, old_cache, checkpoint)
    else:
        with TemporaryDirectory(prefix="duration-embeddings-") as temporary:
            vectors = semantic.encode(text, temporary, checkpoint)
    return SimpleNamespace(ids=ids, title=title, desc=desc, state=state, categories=categories,
                           words=words, clock=clock, text=text, rep=rep, vectors=vectors)


def rich_history(data, rows, fit, cutoff):
    """Use only verified, strictly prior, fold-fit completions with shrinkage toward broader pools."""
    eligible = completion_mask(rows, fit, cutoff)
    labels = fit[TARGET].to_numpy()
    sorted_resolution = np.argsort(fit["resolved_at"].array.asi8, kind="stable")
    # Normalize storage units explicitly before timestamp subtraction.
    age_days = ((rows["prediction_at"].dt.as_unit("ns").array.asi8[:, None]
                 - fit["resolved_at"].dt.as_unit("ns").array.asi8[None, :]) / 86_400_000_000_000)
    categories = data.categories.loc[rows.index, CATEGORIES[:3]]
    types, priorities, projects = categories.loc[fit.index].to_numpy().T
    people = data.ids.loc[fit.index].fillna("").to_numpy()
    result = []

    def smooth(values, prior, statistic=np.median):
        return (len(values) * statistic(values) + 5 * prior) / (len(values) + 5) if len(values) else prior

    for i, ((kind, priority, project), person) in enumerate(zip(
            categories.itertuples(index=False, name=None), data.ids.loc[rows.index].fillna(""), strict=True)):
        past = eligible[i]
        global_values = labels[past]
        personal = past & (people == person) & bool(person)
        own = labels[personal]
        own_recent = labels[sorted_resolution[personal[sorted_resolution]]]
        kind_mask = past & (types == kind) & (kind != "Unverified")
        priority_mask = past & (priorities == priority) & (priority != "Unverified")
        project_mask = past & (projects == project)
        median = np.median(global_values) if len(global_values) else 0.
        rate = np.mean(global_values > 3) if len(global_values) else 0.
        mean = np.mean(global_values) if len(global_values) else 0.
        sd = np.std(global_values) if len(global_values) else 0.
        personal_median = smooth(own, median)
        type_median, priority_median, project_median = [
            smooth(labels[mask], median) for mask in (kind_mask, priority_mask, project_mask)]
        result.append({
            "assignee_count": len(own), "assignee_type_count": int((personal & kind_mask).sum()),
            "assignee_median": personal_median, "assignee_mean": smooth(own, mean, np.mean),
            "assignee_sd": smooth(own, sd, np.std),
            **{f"assignee_p{q}": smooth(own, np.percentile(global_values, q) if len(global_values) else 0.,
                                       lambda values: np.percentile(values, q)) for q in (25, 75, 90)},
            "assignee_long_rate": smooth(own > 3, rate, np.mean),
            **{f"assignee_recent_{n}_median": smooth(own_recent[-n:], personal_median) for n in (5, 10, 20)},
            "assignee_type_median": smooth(labels[personal & kind_mask], (personal_median + type_median) / 2),
            "assignee_identity_verified": bool(person),
            "global_count": len(global_values), "global_median": median, "global_long_rate": rate,
            "type_median": type_median, "priority_median": priority_median, "project_median": project_median,
            "type_priority_median": smooth(labels[kind_mask & priority_mask], (type_median + priority_median) / 2),
            "project_type_median": smooth(labels[kind_mask & project_mask], (type_median + project_median) / 2),
            **{f"{level}_long_rate": smooth(labels[mask] > 3, rate, np.mean) for level, mask in
               (("type", kind_mask), ("priority", priority_mask), ("project", project_mask))},
            **{f"{level}_completions_per_day_{n}d": (mask & (age_days[i] <= n)).sum() / n
               for level, mask in (("global", past), ("project", project_mask), ("assignee", personal))
               for n in (7, 30)},
        })
    history = pd.DataFrame(result, index=rows.index).astype(float)
    assert (history.loc[~data.ids.loc[rows.index].notna(), "assignee_count"] == 0).all()
    return history


class Window:
    def __init__(self, data, fit, score, cutoff):
        assert not len(score) or score["prediction_at"].ge(cutoff).all()
        self.rows = pd.concat([fit, score], verify_integrity=True)
        self.n = len(fit)
        self.y = fit[TARGET].to_numpy()
        self.states = data.state.loc[self.rows.index].to_numpy()
        self.history = rich_history(data, self.rows, fit, cutoff)
        self.blocks, self.names = {}, {}

        def add(name, values, labels):
            self.blocks[name] = sparse.csr_matrix(values)
            self.names[name] = list(labels)

        def scale(values):
            return np.clip(StandardScaler().fit(values[:self.n]).transform(values), -8, 8)

        clock_words = pd.concat([data.clock, data.words], axis=1).loc[self.rows.index]
        cats = data.categories.loc[self.rows.index, CATEGORIES]
        categories = OneHotEncoder(handle_unknown="ignore").fit(cats.iloc[:self.n])
        add("structured", sparse.hstack([categories.transform(cats), scale(clock_words)]),
            [*categories.get_feature_names_out(), *clock_words.columns])
        for key, fields in (
            ("assignee", [x for x in self.history if x.startswith("assignee_") and "_completions_" not in x]),
            ("task_project", [x for x in self.history if not x.startswith("assignee_") and "_completions_" not in x]),
            ("recent_completion", [x for x in self.history if "_completions_" in x]),
        ):
            values = self.history[fields].to_numpy()
            add(key, scale(np.log1p(values)), fields)

        both = data.text.loc[self.rows.index]
        lexical_fit = fit_lexical(both.iloc[:self.n], data.rep)
        lexical, lexical_names, svd, pca = [], [], [], []
        for field in ("title", "description"):
            weight = data.rep.description_weight if field == "description" else 1.
            vect = data.vectors[f"{field}:{data.rep.mini_mode}"].loc[self.rows.index].to_numpy()
            add(f"{field} MiniLM", vect * weight * data.rep.semantic_weight,
                [f"{field}_minilm_{i}" for i in range(vect.shape[1])])
            reducer = PCA(n_components=min(16, self.n - 1, vect.shape[1]), svd_solver="randomized", random_state=SEED)
            pca.append(reducer.fit(vect[:self.n]).transform(vect) * weight * data.rep.semantic_weight)
            selected = [vec for key, vec in lexical_fit if key == field]
            if selected:
                columns = [vec.transform(lexical_text(both, data.rep.cleaner, field)) for vec in selected]
                mat = normalize(sparse.hstack(columns, format="csr"))
                lexical.append(mat * weight * data.rep.lexical_weight)
                lexical_names.extend(f"{field}_{vec.analyzer}_{term}" for vec in selected for term in vec.get_feature_names_out())
                if mat.shape[1] > 1:
                    svd_model = TruncatedSVD(min(16, mat.shape[1] - 1, self.n - 1), random_state=SEED)
                    svd.append(svd_model.fit(mat[:self.n]).transform(mat) * weight * data.rep.lexical_weight)
        lexical_mat = sparse.hstack(lexical, format="csr")
        add("TF-IDF", lexical_mat, lexical_names)
        add("SVD", np.column_stack(svd), [f"tfidf_svd_{i}" for i in range(sum(x.shape[1] for x in svd))])
        add("PCA", np.column_stack(pca), [f"minilm_pca_{i}" for i in range(sum(x.shape[1] for x in pca))])
        selector = SelectKBest(f_regression, k=min(128, lexical_mat.shape[1])).fit(
            lexical_mat[:self.n], np.log1p(self.y))
        add("selected TF-IDF", selector.transform(lexical_mat), np.asarray(lexical_names)[selector.get_support()])

    def matrix(self, feature_set):
        return sparse.hstack([self.blocks[name] for name in FEATURES[feature_set]], format="csr")
