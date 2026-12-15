"""Fit-window feature preparation for verified work-start duration experiments."""

from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "machine-learning"))

from development_experiment import SEED, TFIDF_PARAMS
from feature_recovery import reconstruct_development
from preprocessing import TARGET
from subset_experiment import MODEL_CACHE, feature_inputs, frozen_encoder

CATEGORY = ["task_type_standard", "priority_standard"]
CALENDAR = ["start_day_of_week", "start_month", "is_weekend"]
TEXT_COUNTS = ["title_length", "description_length", "description_missing"]
TEXT_FIELDS = ("title_clean", "description_clean")
K_VALUES = (3, 5, 10, 20)
SIMILARITIES = ("tfidf", "minilm", "hybrid")
SIM_COLUMNS = ("median", "mean", "weighted_median", "max_cosine", "mean_cosine", "count", "duration_sd")
MIN_GROUP = 10
HISTORY_SHRINKAGE = 5
MIN_COSINE = 0.05


def verified_assignees(rows, config):
    """Use one pinned collector invocation as the identity namespace."""
    name, digest = next((name, digest) for name, digest in config["reviewed_archives"].items()
                        if "/jira-expanded/" in name)
    snapshot, audit = reconstruct_development(rows, ROOT / name, reviewed_sha256=digest)
    if audit["rejected_evidence_chains"]["assignee_id"]:
        raise ValueError("Reviewed assignment evidence failed replay.")
    ids = snapshot["assignee_id"].dropna()
    if not ids.str.fullmatch(r"jira-phase3-hmac:[0-9a-f]{64}").all():
        raise ValueError("Unrecognized assignment identity namespace.")
    return snapshot["assignee_id"]


def normalized_inputs(rows, config):
    features = feature_inputs(rows, config)
    return features.assign(title_length=features["title_clean"].str.split().str.len())


def frozen_embeddings(features):
    encoder = frozen_encoder(MODEL_CACHE)
    matrices = {}
    for field in TEXT_FIELDS:
        vectors = np.zeros((len(features), encoder.embedding_config["embedding_dimension"]), dtype="float32")
        present = features[field].ne("").to_numpy()
        if present.any():
            codes, texts = pd.factorize(features.loc[present, field], sort=False)
            encoded, _ = encoder.encode_texts(texts.tolist())
            vectors[present] = encoded[codes]
        matrices[field] = pd.DataFrame(vectors, index=features.index)
    return matrices



def encode_in_worker(features):
    """Keep the PyTorch and XGBoost OpenMP runtimes in separate processes."""
    with TemporaryDirectory(prefix="duration-minilm-") as directory:
        directory = Path(directory)
        requests, encoded = directory / "requests.json", directory / "vectors.npz"
        features[list(TEXT_FIELDS)].reset_index(drop=True).to_json(requests, orient="records")
        run([sys.executable, str(Path(__file__).resolve()), str(requests), str(encoded)],
            cwd=ROOT, check=True)
        with np.load(encoded, allow_pickle=False) as vectors:
            return {field: pd.DataFrame(vectors[field], index=features.index) for field in TEXT_FIELDS}

def training_mask(target, use_iqr):
    if not use_iqr:
        return np.ones(len(target), dtype=bool), None
    q1, q3 = np.quantile(target, [.25, .75])
    width = 1.5 * (q3 - q1)
    bounds = float(q1 - width), float(q3 + width)
    return (target >= bounds[0]) & (target <= bounds[1]), bounds


def category_blocks(fit, requests):
    """Share a rare bucket per categorical field, including unseen levels."""
    known = {field: fit[field].value_counts().loc[lambda counts: counts.ge(MIN_GROUP)].index
             for field in CATEGORY}
    grouped = requests[CATEGORY].copy()
    for field in CATEGORY:
        grouped[field] = grouped[field].where(grouped[field].isin(known[field]), "Rare or unseen")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(grouped.loc[fit.index])
    structure = np.column_stack([requests[CALENDAR], encoder.transform(grouped)])
    return structure, [*CALENDAR, *encoder.get_feature_names_out().tolist()]


def group_median(fit, requests, targets, columns, fallback):
    source = fit.assign(duration=targets)
    groups = source.groupby(columns)["duration"].agg(["size", "median"])
    stable = groups.loc[groups["size"].ge(MIN_GROUP), "median"]
    keys = requests[columns[0]] if len(columns) == 1 else pd.MultiIndex.from_frame(requests[columns])
    values = stable.reindex(keys).to_numpy()
    return np.where(np.isfinite(values), values, fallback)


def completion_mask(requests, reference, cutoff):
    if not (reference["resolved_at"].lt(cutoff).all()
            and reference["prediction_at"].lt(cutoff).all()):
        raise ValueError("Reference includes rows or outcomes from outside fitting cutoff.")
    if not reference["issue_key"].is_unique or not requests["issue_key"].is_unique:
        raise ValueError("Completion history requires unique issue keys.")
    return (
        (reference["resolved_at"].array.asi8[None, :] < requests["prediction_at"].array.asi8[:, None])
        & (reference["issue_key"].to_numpy()[None, :] != requests["issue_key"].to_numpy()[:, None])
    )


def historical_blocks(features, reference_features, assignees, reference_ids, eligible, durations):
    """Build smoothed histories with past-only global and hierarchical fallbacks."""
    category_values, assignment_values, prior_medians = [], [], []
    category_names = ["prior_global_median", "prior_global_count", "type_prior_median",
                      "priority_prior_median", "type_priority_prior_median"]
    assignment_names = ["assignee_prior_median", "assignee_prior_mean",
                        "assignee_prior_count", "assignee_type_prior_median"]
    ref_type, ref_priority = reference_features[CATEGORY].to_numpy().T
    ref_ids = reference_ids.fillna("").to_numpy()

    def estimate(pool, fallback, aggregate=np.median):
        values = durations[pool]
        weight = len(values) / (len(values) + HISTORY_SHRINKAGE)
        return weight * aggregate(values) + (1 - weight) * fallback if len(values) else fallback

    for i, (task_type, priority) in enumerate(features[CATEGORY].itertuples(index=False, name=None)):
        past = eligible[i]
        global_median = float(np.median(durations[past])) if past.any() else 0.0
        global_mean = float(np.mean(durations[past])) if past.any() else 0.0
        past_type = past & (ref_type == task_type)
        past_priority = past & (ref_priority == priority)
        type_median = estimate(past_type, global_median)
        priority_median = estimate(past_priority, global_median)
        pair_median = estimate(past_type & past_priority, (type_median + priority_median) / 2)
        identity = assignees.iloc[i]
        assigned = past & (ref_ids == identity) if pd.notna(identity) else np.zeros_like(past)
        assignee_median = estimate(assigned, global_median)
        assignment_values.append([assignee_median, estimate(assigned, global_mean, np.mean),
                                  assigned.sum(), estimate(assigned & past_type, (type_median + assignee_median) / 2)])
        prior_medians.append(global_median)
        category_values.append([global_median, past.sum(), type_median, priority_median, pair_median])
    return (pd.DataFrame(category_values, columns=category_names, index=features.index),
            pd.DataFrame(assignment_values, columns=assignment_names, index=features.index),
            np.asarray(prior_medians))


def fit_lexical(fit):
    """Fit separate vocabularies and IDF for titles and descriptions."""
    fitted = {}
    for field in TEXT_FIELDS:
        vectorizer = TfidfVectorizer(**TFIDF_PARAMS, dtype=np.float64)
        learn = fit[field]
        analyzer = vectorizer.build_analyzer()
        fitted[field] = vectorizer.fit(learn) if any(analyzer(value) for value in learn) else None
    return fitted


def transform_lexical(fitted, requests):
    return {
        field: vectorizer.transform(requests[field]) if vectorizer is not None
        else sparse.csr_matrix((len(requests), 0), dtype=float)
        for field, vectorizer in fitted.items()
    }


def cosine_blocks(lexical, embeddings, reference_positions):
    """Average field similarities where both records contain comparable text."""
    result = {}

    def combine(fields):
        score = np.zeros((next(iter(fields.values())).shape[0], len(reference_positions)))
        count = np.zeros(score.shape, dtype=np.uint8)
        for block in fields.values():
            norms = (np.asarray(block.getnnz(axis=1)) if sparse.issparse(block)
                     else np.linalg.norm(block, axis=1))
            product = block @ block[reference_positions].T
            score += product.toarray() if sparse.issparse(product) else product
            count += (norms[:, None] > 0) & (norms[reference_positions][None, :] > 0)
        return np.divide(score, count, out=score, where=count > 0)

    result["tfidf"] = combine(lexical)
    result["minilm"] = combine(embeddings)
    result["hybrid"] = (result["tfidf"] + result["minilm"]) / 2
    return result


def similarity_features(cosines, eligible, durations, fallback):
    """Reuse one ranked causal retrieval per query across the four K choices."""
    ranked = np.argsort(-np.where(eligible, cosines, -np.inf), axis=1, kind="stable")[:, :max(K_VALUES)]
    output = {k: np.empty((len(ranked), len(SIM_COLUMNS))) for k in K_VALUES}
    for i, candidates in enumerate(ranked):
        keep = eligible[i, candidates] & (cosines[i, candidates] >= MIN_COSINE)
        neighbors = candidates[keep]
        for k, result in output.items():
            nearest = neighbors[:k]
            if not len(nearest):
                result[i] = [fallback[i], fallback[i], fallback[i], 0, 0, 0, 0]
                continue
            values, weights = durations[nearest], cosines[i, nearest]
            ordered = np.argsort(values, kind="stable")
            middle = np.searchsorted(np.cumsum(weights[ordered]), weights.sum() / 2)
            result[i] = [np.median(values), np.mean(values), values[ordered[middle]], weights.max(),
                         weights.mean(), len(values), np.std(values)]
    return output


def reduced_text_blocks(lexical, embeddings, fit_positions):
    """Fit compact tree inputs per field, using only the active fitting rows."""
    result = {}
    for kind, blocks in (("tfidf", lexical), ("minilm", embeddings)):
        transformed, names = [], []
        for field, matrix in blocks.items():
            components = min(16, len(fit_positions) - 1, matrix.shape[1] - 1)
            if components < 1:
                continue
            dimension_reducer = TruncatedSVD(components, random_state=SEED) if kind == "tfidf" else PCA(
                components, svd_solver="randomized", random_state=SEED)
            dimension_reducer.fit(matrix[fit_positions])
            transformed.append(dimension_reducer.transform(matrix))
            names.extend(f"{kind}_{field}_{i:02d}" for i in range(components))
        result[kind] = (np.column_stack(transformed) if transformed else np.empty((next(iter(blocks.values())).shape[0], 0)), names)
    return result

if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    source, output = map(Path, sys.argv[1:])
    features = pd.read_json(source, orient="records", dtype={field: str for field in TEXT_FIELDS})
    np.savez(output, **{field: vectors.to_numpy() for field, vectors in frozen_embeddings(features).items()})
