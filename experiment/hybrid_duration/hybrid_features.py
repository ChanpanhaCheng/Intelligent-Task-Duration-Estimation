"""Fit-only lexical, semantic, complexity, and causal history features."""

from dataclasses import dataclass
from html import unescape
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from development_experiment import SEED
from duration_features import CATEGORY, MIN_COSINE, MIN_GROUP, completion_mask, normalized_inputs
from preprocessing import TARGET, _clean_text, prepare_features
from semantic import unit

URL = re.compile(r"https?://[^\s<>\[\]\"']+", re.I)
BLOCK = re.compile(r"```[^\n]*\n(.*?)```|\{code(?::[^}]+)?\}(.*?)\{code\}|<pre[^>]*>(.*?)</pre>",
                   re.I | re.S)
ERROR = re.compile(r"\b(?:HTTP\s*[45]\d\d|[A-Z][A-Z_]+(?:_ERROR|_FAILED|_EXCEPTION)|[A-Z]\w*Exception|0x[A-Fa-f0-9]{3,}|ERR[-_]?[\w]+)\b")
TECH_TOKEN = re.compile(r"(?:[A-Za-z][A-Za-z0-9_]*(?:\+\+|#)|[\w]+(?:[.\-:/_][\w]+)+|/[\w.-]+(?:/[\w.-]+)*|\b[\w]+\b)", re.U)
SCOPE_PATTERNS = {
    "bug_fix": r"\b(?:bug|fix(?:ed|es)?|regression|exception|crash|incorrect)\b",
    "feature": r"\b(?:feature|implement|implementation|add support|enhancement)\b",
    "refactoring": r"\b(?:refactor\w*|restructur\w*|code cleanup)\b",
    "testing": r"\b(?:tests?|testing|junit|coverage|assertion)\b",
    "documentation": r"\b(?:docs?|documentation|javadoc|readme|tutorial)\b",
    "database_migration": r"\b(?:database migration|schema migration|sql migration|migrate (?:the )?database)\b",
    "api_integration": r"\b(?:api integration|integrat\w* (?:with )?(?:the )?api|REST|endpoint|webhook)\b",
    "performance": r"\b(?:performance|latency|throughput|optimiz\w*|profiling)\b",
    "security": r"\b(?:security|vulnerability|CVE|authorization|authentication|permission)\b",
    "configuration": r"\b(?:configur\w*|settings|properties file|yaml)\b",
    "dependency_upgrade": r"\b(?:upgrade|bump|update)\b.{0,40}\b(?:dependency|dependencies|version|to \d)",
    "multi_component": r"\b(?:multiple (?:modules|components)|cross.component|across (?:modules|components))\b",
}
SCOPE_PROMPTS = {
    "bug_fix": "Diagnose and fix incorrect software behavior or a crash.",
    "feature": "Implement a new software feature or extend supported behavior.",
    "refactoring": "Refactor or restructure existing code and interfaces.",
    "testing": "Add automated tests, coverage, assertions or test fixtures.",
    "documentation": "Update technical documentation, instructions or examples.",
    "database_migration": "Migrate a database or change a database schema.",
    "api_integration": "Integrate a web API, service endpoint or webhook.",
    "performance": "Optimize runtime performance, latency or resource usage.",
    "security": "Fix a software security, authentication or permissions issue.",
    "configuration": "Change configuration settings or deployment properties.",
    "dependency_upgrade": "Upgrade a third party library or dependency version.",
    "multi_component": "Coordinate changes across multiple software components or modules.",
}
COMPLEXITY = (
    "title_word_count", "description_word_count", "title_character_count", "description_character_count",
    "sentence_count", "unique_word_count", "technical_term_count", "code_block_count", "code_line_count",
    "url_count", "error_code_count", "checklist_item_count", "bullet_point_count", "requirement_count",
    "acceptance_criteria_count", "has_description", "has_code", "has_error_message",
)
CALENDAR = ("start_day_of_week", "start_month", "is_weekend")
CAT_COLUMNS = (*CATEGORY, "project_id")
K_VALUES = (3, 5, 10, 20)


def clean_technical(value):
    raw = unescape(str(value or ""))
    raw = re.sub(r"\{(?:code(?::[^}]+)?|noformat|quote|panel(?::[^}]+)?)\}", " ", raw, flags=re.I)
    raw = re.sub(r"```[\w+-]*", " ", raw)
    raw = re.sub(r"</?(?:a|img|pre|code|table|td|th|tr|ul|ol|p|div|span|li|br|strong|b|i|em|h[1-6])\b[^>]*>",
                 " ", raw, flags=re.I)
    raw = re.sub(r"\[([^|\]]+)\|(https?://[^\]]+)\]", r"\1 \2", raw)

    def compact_url(match):
        value = match.group().rstrip(".,);")
        try:
            parts = urlsplit(value)
        except ValueError:
            return value
        return " " + (parts.hostname or "") + (parts.path or "") + " "

    raw = URL.sub(compact_url, raw)
    raw = re.sub(r"(?m)^\s*(?:h[1-6]\.\s+|[-*+]\s+|\d+[.)]\s+)", " ", raw)
    return _clean_text(raw)


def tech_tokens(text):
    return TECH_TOKEN.findall(text)


def task_features(rows, config, *, development_only=True):
    verified = (normalized_inputs(rows, config) if development_only
                else prepare_features(rows, verified_fields=config["snapshot_fields"]))
    raw = rows.reindex(columns=["title", "Description"]).fillna("").astype(str)
    features = pd.DataFrame(index=rows.index)
    features["minimal_title"] = verified["title_clean"]
    features["minimal_description"] = verified["description_clean"]
    features["title"] = raw["title"].map(clean_technical)
    features["description"] = raw["Description"].map(clean_technical)
    features["combined"] = (features["title"] + " " + features["description"]).str.strip()
    features[list(CATEGORY) + list(CALENDAR)] = verified[list(CATEGORY) + list(CALENDAR)]
    features["project_id"] = rows.get("project_id", pd.Series("Unknown", index=rows.index)).fillna("Unknown").astype(str)
    counts, categories = [], []
    for title, description, original_title, original_description in zip(
        features["title"], features["description"], raw["title"], raw["Description"], strict=True
    ):
        cleaned = f"{title} {description}".strip()
        raw_text = f"{original_title}\n{original_description}"
        raw_text = re.sub(r"<li\b[^>]*>", "\n- ", raw_text, flags=re.I)
        blocks = [next(value for value in match.groups() if value is not None) for match in BLOCK.finditer(raw_text)]
        errors = ERROR.findall(raw_text)
        title_words, des_words = tech_tokens(title), tech_tokens(description)
        words = title_words + des_words
        checklists = re.findall(r"(?m)^\s*(?:[-*+]\s*)?\[[xX ]\]\s+", raw_text)
        bullets = re.findall(r"(?m)^\s*(?:[-*+#]\s+|\d+[.)]\s+)", raw_text)
        acceptance = re.findall(r"(?im)^\s*(?:h[1-6]\.\s*)?(?:acceptance criteria|definition of done|given |when |then )", raw_text)
        requirements = re.findall(r"\b(?:must|shall|required|requirement|needs? to)\b", cleaned, re.I)
        technical = [word for word in words if re.search(r"[+#_/.:\d]|[a-z][A-Z]", word)]
        counts.append((len(title_words), len(des_words), len(title), len(description),
                       len([part for part in re.split(r"[.!?](?:\s|$)", cleaned) if part.strip()]),
                       len(set(word.casefold() for word in words)), len(technical), len(blocks),
                       sum(sum(bool(line.strip()) for line in block.splitlines()) for block in blocks),
                       len(URL.findall(raw_text)), len(errors), len(checklists), len(bullets), len(requirements),
                       len(acceptance), int(bool(original_description.strip() and _clean_text(original_description))),
                       int(bool(blocks or re.search(r"`[^`]+`|\{\{.+?\}\}|<code\b", raw_text, re.I))),
                       int(bool(errors))))
        categories.append([int(bool(re.search(pattern, cleaned, re.I))) for pattern in SCOPE_PATTERNS.values()])
    features[list(COMPLEXITY)] = np.asarray(counts)
    features["has_description"] = verified["description_missing"].eq(0).astype(int)
    features[[f"scope_{name}" for name in SCOPE_PATTERNS]] = np.asarray(categories)
    return features


@dataclass(frozen=True)
class Representation:
    cleaner: str = "technical"
    layout: str = "separate"
    analyzer: str = "word"
    word_ngram: tuple = (1, 2)
    char_ngram: tuple = (3, 5)
    max_features: int = 1000
    min_df: int = 2
    sublinear: bool = True
    mini_layout: str = "separate"
    mini_mode: str = "truncate"
    mini_pca: int = 0
    lexical_weight: float = 1.
    semantic_weight: float = 1.
    description_weight: float = 1.
    tree: bool = False


def lexical_text(frame, cleaner, field):
    prefix = "minimal_" if cleaner in ("baseline", "minimal") else ""
    if field == "combined":
        return (frame[f"{prefix}title"] + " " + frame[f"{prefix}description"]).str.strip()
    return frame[f"{prefix}{field}"]


def fit_lexical(frame, rep):
    fields = ("title", "description") if rep.layout == "separate" else (rep.layout,)
    definitions = ("word", "char") if rep.analyzer == "both" else (rep.analyzer,)
    blocks = []
    for field in fields:
        for analyzer in definitions:
            options = dict(analyzer="char_wb" if analyzer == "char" else "word", norm="l2",
                           ngram_range=rep.char_ngram if analyzer == "char" else rep.word_ngram,
                           max_features=rep.max_features, min_df=rep.min_df, sublinear_tf=rep.sublinear)
            if analyzer == "word" and rep.cleaner == "technical":
                options.update(tokenizer=tech_tokens, token_pattern=None)
            vectorizer = TfidfVectorizer(**options)
            try:
                vectorizer.fit(lexical_text(frame, rep.cleaner, field))
            except ValueError as error:
                if "no terms remain" not in str(error) and "empty vocabulary" not in str(error):
                    raise
                continue
            blocks.append((field, vectorizer))
    return blocks


def lexical_matrix(frame, blocks, rep, *, normalized=True):
    matrices = [vectorizer.transform(lexical_text(frame, rep.cleaner, field))
                * (rep.description_weight if field == "description" else 1) for field, vectorizer in blocks]
    joined = sparse.hstack(matrices, format="csr") if matrices else sparse.csr_matrix((len(frame), 1))
    return normalize(joined) if normalized and rep.cleaner != "baseline" else joined


def fit_semantic(frame, vectors, rep):
    fields = ("title", "description") if rep.mini_layout == "separate" else (rep.mini_layout,)
    blocks = []
    requested = min(rep.mini_pca or 32, 32) if rep.tree else rep.mini_pca
    for field in fields:
        block = vectors[f"{field}:{rep.mini_mode}"].loc[frame.index].to_numpy()
        present = np.any(block != 0, axis=1)
        count = min(requested, max(0, int(present.sum()) - 1), block.shape[1])
        pca = PCA(count, svd_solver="randomized", random_state=SEED).fit(block[present]) if count else None
        blocks.append((field, pca))
    return blocks


def semantic_matrix(frame, vectors, blocks, rep):
    output = []
    for field, pca in blocks:
        matrix = vectors[f"{field}:{rep.mini_mode}"].loc[frame.index].to_numpy()
        if pca is not None:
            present = np.any(matrix != 0, axis=1)
            projected = np.zeros((len(frame), pca.n_components_), dtype="float32")
            if present.any():
                projected[present] = unit(pca.transform(matrix[present]))
            matrix = projected
        output.append(matrix * (rep.description_weight if field == "description" else 1))
    return unit(np.column_stack(output))


def robust_summary(values):
    if not len(values):
        return np.zeros(7)
    q1, median, q3, p90 = np.quantile(values, [.25, .5, .75, .9])
    return np.array([median, q3 - q1, q3, p90, np.mean(values > 7), np.mean(values > 20), len(values)])


def historical_features(rows, frame, identities, reference, reference_frame, reference_id, cutoff):
    eligible = completion_mask(rows, reference, cutoff)
    labels = reference[TARGET].to_numpy()
    typ, pri, project = reference_frame[list(CAT_COLUMNS)].to_numpy().T
    ident = reference_id.fillna("").to_numpy()
    recent_cutoffs = (rows["prediction_at"] - pd.Timedelta(days=90)).array.asi8
    resolved = reference["resolved_at"].array.asi8
    result = []
    for i, (task_type, priority, scope) in enumerate(frame[list(CAT_COLUMNS)].itertuples(index=False, name=None)):
        past = eligible[i]
        baseline = robust_summary(labels[past])
        identity = identities.iloc[i]
        by_assignee = past & (ident == identity) if pd.notna(identity) else np.zeros_like(past)
        by_type = past & (typ == task_type)
        by_priority = past & (pri == priority)
        by_project = past & (project == scope)

        def smoothed(which, prior):
            local = robust_summary(labels[which])
            n = local[-1]
            return np.r_[(n * local[:-1] + 5 * prior[:-1]) / (n + 5), n]

        type_summary = smoothed(by_type, baseline)
        priority_summary = smoothed(by_priority, baseline)
        assignee_summary = smoothed(by_assignee, type_summary)
        assignee_type = smoothed(by_assignee & by_type, assignee_summary)
        period = smoothed(past & (resolved >= recent_cutoffs[i]), baseline)
        result.append(np.r_[baseline, type_summary, priority_summary,
                            smoothed(by_type & by_priority, (type_summary + priority_summary) / 2),
                            smoothed(by_project, baseline), assignee_summary, assignee_type,
                            period[:-1] - baseline[:-1], period[-1], pd.notna(identity)])
    return np.asarray(result), eligible


def retrieval_summary(scores, eligible, labels, k):
    ranked = np.argsort(-np.where(eligible, scores, -np.inf), axis=1, kind="stable")[:, :k]
    output = []
    for i, candidates in enumerate(ranked):
        selected = candidates[eligible[i, candidates] & (scores[i, candidates] >= MIN_COSINE)]
        weights, values = scores[i, selected], labels[selected]
        if len(values):
            summary = robust_summary(values)
            sorted_values = np.argsort(values, kind="stable")
            middle = np.searchsorted(np.cumsum(weights[sorted_values]), weights.sum() / 2)
            weighted = values[sorted_values[middle]]
            output.append(np.r_[summary, weighted, weights.max(), weights.mean()])
        else:
            global_summary = robust_summary(labels[eligible[i]])
            output.append(np.r_[global_summary[:-1], 0, global_summary[0], 0, 0])
    return np.asarray(output)


def numeric_frame(features, groups):
    columns = ["has_description"]
    if "complexity" in groups:
        columns.extend(name for name in COMPLEXITY if name != "has_description")
    if "indicators" in groups:
        columns.extend(f"scope_{name}" for name in SCOPE_PATTERNS)
    if "structured" in groups:
        columns.extend(CALENDAR)
    return features[columns].to_numpy()


class Retrieval:
    """An as-of reference index over original, mature fit-side tasks."""

    def __init__(self, fit_frames, reference_frames, input_vectors, representation):
        self.reference = reference_frames
        vectors = input_vectors
        rep = Representation(**{**representation.__dict__, "layout": "separate", "description_weight": 1.})
        self.rep = rep
        self.lexical = fit_lexical(fit_frames, rep)
        self.ref_vectors = {
            field: vectors[f"{field}:truncate"].loc[reference_frames.index].to_numpy()
            for field in ("title", "description")
        }
        self.ref_lexical = {
            field: self._lex(reference_frames, field) for field in ("title", "description")
        }

    def _lex(self, features, field):
        blocks = [block for block in self.lexical if block[0] == field]
        if not blocks:
            return sparse.csr_matrix((len(features), 1))
        return lexical_matrix(features, blocks, self.rep)

    def scores(self, features, vectors):
        similarities = {}
        for kind in ("lexical", "semantic"):
            values = np.zeros((len(features), len(self.reference)))
            count = np.zeros_like(values)
            for field in ("title", "description"):
                if kind == "lexical":
                    query, ref = self._lex(features, field), self.ref_lexical[field]
                    score = (query @ ref.T).toarray()
                    q_seen, r_seen = query.getnnz(axis=1) > 0, ref.getnnz(axis=1) > 0
                else:
                    query = vectors[f"{field}:truncate"].loc[features.index].to_numpy()
                    ref = self.ref_vectors[field]
                    score = query @ ref.T
                    q_seen, r_seen = np.any(query != 0, axis=1), np.any(ref != 0, axis=1)
                values += score
                count += q_seen[:, None] & r_seen[None, :]
            similarities[kind] = np.divide(values, count, out=values, where=count > 0)
        similarities["hybrid"] = (similarities["lexical"] + similarities["semantic"]) / 2
        return similarities


class FittedFeatures:
    """Learn transforms only from the supplied active fitting features."""

    def __init__(self, fit, vectors, extra, groups, rep):
        self.groups, self.rep = groups, rep
        self.lexical = fit_lexical(fit, rep) if "lexical" in groups else []
        self.semantic = fit_semantic(fit, vectors, rep) if "semantic" in groups else []
        self.lexical_svd = None
        if self.lexical and rep.tree:
            lexical = lexical_matrix(fit, self.lexical, rep)
            components = min(40, lexical.shape[0] - 1, lexical.shape[1] - 1)
            if components > 0:
                self.lexical_svd = TruncatedSVD(components, random_state=SEED).fit(lexical)
        self.category_levels, self.categories = {}, None
        if "structured" in groups:
            self.category_levels = {
                name: fit[name].value_counts().loc[lambda counts: counts.ge(MIN_GROUP)].index
                for name in CAT_COLUMNS
            }
            self.categories = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(self._group(fit))
        numeric = self._numeric(fit, extra)
        self.scaler = StandardScaler().fit(numeric) if numeric.shape[1] else None

    def _group(self, features):
        return pd.DataFrame({name: features[name].where(features[name].isin(levels), "Rare or unseen")
                             for name, levels in self.category_levels.items()}, index=features.index)

    def _numeric(self, features, extra):
        if self.rep.cleaner == "baseline":
            return np.empty((len(features), 0))
        return np.column_stack([numeric_frame(features, self.groups), *[extra[group] for group in self.groups
                                                                      if group in extra]])

    def transform(self, features, vectors, extra):
        parts = []
        if "lexical" in self.groups:
            lexical = lexical_matrix(features, self.lexical, self.rep)
            if self.lexical_svd is not None:
                lexical = self.lexical_svd.transform(lexical)
            parts.append(lexical * self.rep.lexical_weight)
        if "semantic" in self.groups:
            parts.append(semantic_matrix(features, vectors, self.semantic, self.rep) * self.rep.semantic_weight)
        if self.categories is not None:
            parts.append(self.categories.transform(self._group(features)))
        if self.scaler is not None:
            parts.append(self.scaler.transform(self._numeric(features, extra)))
        if self.rep.tree:
            return np.column_stack([part.toarray() if sparse.issparse(part) else part for part in parts])
        return sparse.hstack([sparse.csr_matrix(part) for part in parts], format="csr")

    @property
    def semantic_dimensions(self):
        return {field: int(pca.n_components_) if pca is not None else 384 for field, pca in self.semantic}


def semantic_scope(frame, vectors, prompts):
    matrix = vectors["combined:truncate"].loc[frame.index].to_numpy()
    return matrix @ prompts.T
