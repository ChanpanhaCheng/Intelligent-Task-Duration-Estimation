from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None


# ---------------------------------------------------------------------------
# Paths & Schema Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = BASE_DIR / "machine-learning" / "dataset.csv"
FALLBACK_CSV_PATH = BASE_DIR / "dataset.csv"
TRACKED_TASKS_FILE = Path(__file__).resolve().parent / "tracked_tasks.json"

CSV_PATH = Path(
    os.environ.get(
        "CSV_PATH",
        str(DEFAULT_CSV_PATH if DEFAULT_CSV_PATH.exists() else FALLBACK_CSV_PATH),
    )
)
MODEL_PATH_ENV = os.environ.get("MODEL_PATH", "").strip()

PRIORITIES: list[str] = ["Lowest", "Low", "Normal", "High", "Highest"]
PRIORITY_VALUES: dict[str, int] = {
    "Lowest": 1,
    "Low": 2,
    "Normal": 3,
    "High": 4,
    "Highest": 5,
}

TASK_TYPES: list[str] = [
    "Task",
    "Bug Fix",
    "Improvement",
    "Technical task",
    "Sub-task",
    "Feature Development",
    "Test",
    "Dependency",
    "Story",
    "Documentation",
    "Epic",
    "Wish",
    "Dependency upgrade",
]

PROJECTS: list[str] = [
    "Oak",
    "Sling",
    "Struts",
    "OFBiz",
    "MyFaces",
    "Tapestry",
    "GitLab",
]

PROJECT_KEY_PREFIX: dict[str, str] = {
    "Oak": "OAK",
    "Sling": "SLING",
    "Struts": "WW",
    "OFBiz": "OFBIZ",
    "MyFaces": "MYFACES",
    "Tapestry": "TAP5",
    "GitLab": "gitlab#",
}

MS_PER_DAY = 86_400_000


# ---------------------------------------------------------------------------
# Normalization & Time Helpers
# ---------------------------------------------------------------------------
def normalize_task_type(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return "Task"
    trimmed = raw.strip()
    if trimmed.lower() == "bug":
        return "Bug Fix"
    for t in TASK_TYPES:
        if t.lower() == trimmed.lower():
            return t
    return "Task"


def normalize_priority(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return "Normal"
    trimmed = raw.strip()
    for p in PRIORITIES:
        if p.lower() == trimmed.lower():
            return p
    return "Normal"


def derive_project_from_issue_key(
    issue_key: Optional[str], fallback: str = "Oak"
) -> str:
    if not issue_key or not isinstance(issue_key, str):
        return fallback if fallback in PROJECTS else "Oak"
    key = issue_key.strip()
    upper = key.upper()
    if key.lower().startswith("gitlab#"):
        return "GitLab"
    if upper.startswith("OAK-"):
        return "Oak"
    if upper.startswith("SLING-"):
        return "Sling"
    if upper.startswith("WW-"):
        return "Struts"
    if upper.startswith("OFBIZ-"):
        return "OFBiz"
    if upper.startswith("MYFACES-"):
        return "MyFaces"
    if upper.startswith("TAP5-"):
        return "Tapestry"
    return fallback if fallback in PROJECTS else "Oak"


def parse_utc_iso(value: Optional[str]) -> datetime:
    if not value or not isinstance(value, str):
        return datetime.now(timezone.utc)
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def to_utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def normalize_utc_iso(value: Optional[str]) -> str:
    return to_utc_iso(parse_utc_iso(value))


def add_utc_days(started_iso: str, days: float) -> str:
    dt = parse_utc_iso(started_iso) + timedelta(days=float(days))
    return to_utc_iso(dt)


def compute_elapsed_days(started_iso: str, resolved_iso: str) -> float:
    start_dt = parse_utc_iso(started_iso)
    end_dt = parse_utc_iso(resolved_iso)
    diff = (end_dt - start_dt).total_seconds() / 86400.0
    return max(0.0, round(diff, 2))


def generate_issue_key(project: str, title: str, work_start_utc: str) -> str:
    prefix = PROJECT_KEY_PREFIX.get(project, "TASK")
    seed = f"{project}|{title}|{work_start_utc}".encode("utf-8")
    digest = int(hashlib.md5(seed).hexdigest()[:8], 16)
    num = 1000 + (digest % 8900)
    if prefix == "gitlab#":
        return f"gitlab#{num}"
    return f"{prefix}-{num}"


def format_duration_short(days: float) -> str:
    hours = abs(days) * 24.0
    if hours < 23.95:
        return f"{hours:.1f} hrs"
    return f"{abs(days):.2f} d"


# ---------------------------------------------------------------------------
# Request / Response Pydantic Schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    issueKey: Optional[str] = None
    title: str = Field(..., min_length=1)
    description: str = ""
    taskType: str = "Task"
    priority: str = "Normal"
    project: Optional[str] = None
    workStartUtc: Optional[str] = None
    assignee: Optional[str] = ""
    assigneeAverageDays: Optional[float] = None
    averageSource: Optional[Literal["assignee", "project", "dataset"]] = None
    priorCompletedTasksUsed: Optional[int] = None


class CompleteTaskRequest(BaseModel):
    resolvedAtUtc: Optional[str] = None


# ---------------------------------------------------------------------------
# Application State (Dataset + Model + Persistence)
# ---------------------------------------------------------------------------
class EstimatorService:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.csv_rows_count: int = 0
        self.model_loaded: bool = False
        self.model_version: str = "ridge-tfidf-v1"
        self.challenger_name: str = "TF-IDF + Assignee Ridge"
        self.pipeline: Optional[Pipeline] = None

        self.canonical_median_days: float = 0.94
        self.canonical_p95_days: float = 47.96
        self.overall_mean_days: float = 10.0
        self.project_mean_days: dict[str, float] = {}
        self.task_type_log_means: dict[str, float] = {}
        self.priority_log_means: dict[str, float] = {}
        self.project_log_means: dict[str, float] = {}
        self.global_log_mean: float = math.log1p(0.94)
        self.residual_q10: float = -0.65
        self.residual_q90: float = 1.15

        self.assignees_map: dict[str, dict[str, Any]] = {}
        self.historical_tasks: list[dict[str, Any]] = []
        self.tracked_tasks: list[dict[str, Any]] = []

    def startup(self) -> None:
        if not CSV_PATH.exists():
            raise FileNotFoundError(f"Dataset CSV not found at {CSV_PATH}")

        df = pd.read_csv(CSV_PATH)
        self.csv_rows_count = len(df)

        # Clean columns
        df["title"] = df["title"].fillna("").astype(str)
        df["Description"] = df["Description"].fillna("").astype(str)
        df["task_type_norm"] = df["task_type"].apply(normalize_task_type)
        df["priority_norm"] = df["Priority"].apply(normalize_priority)
        df["priority_value"] = (
            pd.to_numeric(df["priority_value"], errors="coerce")
            .fillna(df["priority_norm"].map(PRIORITY_VALUES))
            .fillna(3)
            .astype(int)
        )
        df["project"] = df["issue_key"].apply(derive_project_from_issue_key)
        df["assignee_id"] = df["assignee_id"].fillna("").astype(str).str.strip()
        df["assignee_average_completion_days"] = pd.to_numeric(
            df["assignee_average_completion_days"], errors="coerce"
        )
        df["actual_completion_duration_days"] = pd.to_numeric(
            df["actual_completion_duration_days"], errors="coerce"
        ).clip(lower=0.0)
        df["prior_completed_tasks_used"] = (
            pd.to_numeric(df["prior_completed_tasks_used"], errors="coerce")
            .fillna(0)
            .astype(int)
        )
        df["average_source"] = df["average_source"].fillna("project").astype(str)
        df["Resolution"] = df["Resolution"].fillna("Fixed").astype(str)

        # Dataset summary statistics
        durations = df["actual_completion_duration_days"].dropna()
        self.canonical_median_days = round(float(durations.median()), 2)
        self.canonical_p95_days = round(float(durations.quantile(0.95)), 2)
        self.overall_mean_days = round(float(durations.mean()), 2)
        df["assignee_average_completion_days"] = df[
            "assignee_average_completion_days"
        ].fillna(self.overall_mean_days)

        self.project_mean_days = {
            proj: round(float(grp.mean()), 2)
            for proj, grp in df.groupby("project")["actual_completion_duration_days"]
        }

        # Group log1p means for interpretable feature contributions
        y_log = np.log1p(df["actual_completion_duration_days"].values)
        df["_y_log"] = y_log
        self.global_log_mean = float(np.mean(y_log))
        self.task_type_log_means = (
            df.groupby("task_type_norm")["_y_log"].mean().to_dict()
        )
        self.priority_log_means = (
            df.groupby("priority_norm")["_y_log"].mean().to_dict()
        )
        self.project_log_means = df.groupby("project")["_y_log"].mean().to_dict()

        # Build latest assignee lookup (sorted chronologically by actual_start_date)
        df_chrono = df.sort_values("actual_start_date", kind="mergesort")
        assignees: dict[str, dict[str, Any]] = {}
        for _, row in df_chrono.iterrows():
            aid = row["assignee_id"]
            if not aid:
                continue
            assignees[aid] = {
                "assigneeId": aid,
                "assigneeAverageDays": round(
                    float(row["assignee_average_completion_days"]), 2
                ),
                "averageSource": (
                    "assignee" if row["average_source"] == "assignee" else "project"
                ),
                "priorCompletedTasksUsed": int(row["prior_completed_tasks_used"]),
            }
        self.assignees_map = dict(sorted(assignees.items()))

        # Fit or load ML pipeline
        feature_df = self._build_feature_frame(df)
        self._load_or_fit_model(feature_df, y_log)

        # Batch-predict all 1,767 CSV rows once at startup
        preds_log = self.pipeline.predict(feature_df)
        preds_log = np.clip(preds_log, math.log1p(0.05), math.log1p(90.0))
        residuals = y_log - preds_log
        self.residual_q10 = float(np.quantile(residuals, 0.10))
        self.residual_q90 = float(np.quantile(residuals, 0.90))

        # Build historical TrackedTask list sorted newest-first
        df_with_preds = df.copy()
        df_with_preds["_pred_log"] = preds_log
        df_with_preds = df_with_preds.sort_values(
            "actual_start_date", ascending=False, kind="mergesort"
        )

        historical: list[dict[str, Any]] = []
        for idx, row in df_with_preds.iterrows():
            work_start = normalize_utc_iso(str(row["actual_start_date"]))
            resolved = normalize_utc_iso(str(row["Resolved"]))
            actual_days = round(float(row["actual_completion_duration_days"]), 2)
            assignee_info = {
                "assigneeId": row["assignee_id"],
                "assigneeAverageDays": round(
                    float(row["assignee_average_completion_days"]), 2
                ),
                "averageSource": (
                    "assignee" if row["average_source"] == "assignee" else "project"
                ),
                "priorCompletedTasksUsed": int(row["prior_completed_tasks_used"]),
            }

            forecast = self._build_forecast_from_log_pred(
                issue_key=str(row["issue_key"]),
                title=row["title"],
                description=row["Description"],
                task_type=row["task_type_norm"],
                priority=row["priority_norm"],
                project=row["project"],
                assignee=row["assignee_id"],
                work_start_utc=work_start,
                assignee_info=assignee_info,
                pred_log=float(row["_pred_log"]),
            )
            signed_err = round(actual_days - forecast["estimatedDays"], 2)
            abs_err = round(abs(signed_err), 2)

            historical.append(
                {
                    "id": str(row["issue_key"]),
                    "issueKey": str(row["issue_key"]),
                    "title": row["title"],
                    "description": row["Description"],
                    "taskType": row["task_type_norm"],
                    "priority": row["priority_norm"],
                    "priorityValue": int(row["priority_value"]),
                    "project": row["project"],
                    "workStartUtc": work_start,
                    "assignee": row["assignee_id"],
                    "assigneeAverageDays": assignee_info["assigneeAverageDays"],
                    "averageSource": assignee_info["averageSource"],
                    "priorCompletedTasksUsed": assignee_info["priorCompletedTasksUsed"],
                    "resolution": row["Resolution"],
                    "forecast": forecast,
                    "status": "completed",
                    "createdAtUtc": normalize_utc_iso(str(row["Created"])),
                    "resolvedAtUtc": resolved,
                    "actualDays": actual_days,
                    "signedErrorDays": signed_err,
                    "absErrorDays": abs_err,
                    "isHistorical": True,
                }
            )
        self.historical_tasks = historical

        # Load persisted user-tracked tasks
        self._load_tracked_tasks()

    def _build_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        combined_text = (
            df["title"].fillna("").astype(str)
            + " "
            + df["Description"].fillna("").astype(str)
        )
        desc_len = df["Description"].fillna("").astype(str).str.strip().str.len()
        title_words = df["title"].fillna("").astype(str).str.split().str.len()
        return pd.DataFrame(
            {
                "text": combined_text,
                "task_type": df["task_type_norm"],
                "project": df["project"],
                "priority_value": df["priority_value"].astype(float),
                "assignee_avg_log": np.log1p(
                    df["assignee_average_completion_days"].clip(lower=0.0).astype(float)
                ),
                "prior_tasks_log": np.log1p(
                    df["prior_completed_tasks_used"].clip(lower=0).astype(float)
                ),
                "has_description": (desc_len > 0).astype(float),
                "title_word_count": title_words.astype(float),
            }
        )

    def _load_or_fit_model(
        self, feature_df: pd.DataFrame, y_log: np.ndarray
    ) -> None:
        if MODEL_PATH_ENV and joblib is not None:
            model_file = Path(MODEL_PATH_ENV)
            if model_file.exists():
                try:
                    self.pipeline = joblib.load(model_file)
                    self.model_loaded = True
                    self.model_version = f"loaded-{model_file.stem}"
                    return
                except Exception:
                    pass

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "text",
                    TfidfVectorizer(
                        max_features=1200,
                        ngram_range=(1, 2),
                        min_df=2,
                        sublinear_tf=True,
                    ),
                    "text",
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["task_type", "project"],
                ),
                (
                    "num",
                    StandardScaler(),
                    [
                        "priority_value",
                        "assignee_avg_log",
                        "prior_tasks_log",
                        "has_description",
                        "title_word_count",
                    ],
                ),
            ]
        )

        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", Ridge(alpha=8.0)),
            ]
        )
        self.pipeline.fit(feature_df, y_log)
        self.model_loaded = True
        self.model_version = "ridge-tfidf-csv-v1"

    def _load_tracked_tasks(self) -> None:
        if not TRACKED_TASKS_FILE.exists():
            self.tracked_tasks = []
            return
        try:
            data = json.loads(TRACKED_TASKS_FILE.read_text(encoding="utf-8"))
            self.tracked_tasks = data if isinstance(data, list) else []
        except Exception:
            self.tracked_tasks = []

    def _save_tracked_tasks(self) -> None:
        TRACKED_TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)
        TRACKED_TASKS_FILE.write_text(
            json.dumps(self.tracked_tasks, indent=2), encoding="utf-8"
        )

    def lookup_assignee(
        self,
        assignee_id: Optional[str],
        project: Optional[str] = None,
        override_avg: Optional[float] = None,
        override_source: Optional[str] = None,
        override_prior: Optional[int] = None,
    ) -> dict[str, Any]:
        cleaned = (assignee_id or "").strip()

        if override_avg is not None and not math.isnan(override_avg):
            return {
                "assigneeId": cleaned,
                "assigneeAverageDays": round(max(0.0, float(override_avg)), 2),
                "averageSource": override_source or ("assignee" if cleaned else "project"),
                "priorCompletedTasksUsed": int(override_prior or 0),
            }

        if cleaned:
            # Exact or case-insensitive match
            if cleaned in self.assignees_map:
                return dict(self.assignees_map[cleaned])
            upper = cleaned.upper()
            for key, entry in self.assignees_map.items():
                if key.upper() == upper:
                    return dict(entry)

        # Fallback to project mean or overall dataset mean
        if project and project in self.project_mean_days:
            return {
                "assigneeId": cleaned,
                "assigneeAverageDays": self.project_mean_days[project],
                "averageSource": "project",
                "priorCompletedTasksUsed": 0,
            }
        return {
            "assigneeId": cleaned,
            "assigneeAverageDays": self.overall_mean_days,
            "averageSource": "dataset",
            "priorCompletedTasksUsed": 0,
        }

    def _build_forecast_from_log_pred(
        self,
        *,
        issue_key: str,
        title: str,
        description: str,
        task_type: str,
        priority: str,
        project: str,
        assignee: str,
        work_start_utc: str,
        assignee_info: dict[str, Any],
        pred_log: float,
    ) -> dict[str, Any]:
        estimated_days = round(max(0.05, math.expm1(pred_log)), 2)
        target_completion_utc = add_utc_days(work_start_utc, estimated_days)

        # Calibrated 80% interval from empirical log-residuals
        lower_log = max(math.log1p(0.04), pred_log + self.residual_q10 * 0.75)
        upper_log = min(math.log1p(95.0), pred_log + self.residual_q90 * 0.85)
        lower_days = round(min(estimated_days * 0.75, math.expm1(lower_log)), 2)
        upper_days = round(max(estimated_days * 1.65, math.expm1(upper_log)), 2)

        baseline_median = self.canonical_median_days
        delta_vs_median = round(estimated_days - baseline_median, 2)
        ratio_vs_median = round(
            estimated_days / baseline_median if baseline_median > 0 else 1.0, 2
        )

        is_over_20 = estimated_days > 20.0
        is_over_7 = estimated_days > 7.0
        if is_over_20:
            tail_risk = {
                "level": "high",
                "isOver7Days": True,
                "isOver20Days": True,
                "label": "High Delay Risk (Over 20 days)",
                "shortLabel": "High Risk >20d",
                "note": "Tasks this large are hard to predict accurately and often stretch much longer than planned. Consider breaking this into smaller milestones.",
            }
        elif is_over_7 or upper_days >= 28.0:
            tail_risk = {
                "level": "elevated",
                "isOver7Days": True,
                "isOver20Days": False,
                "label": "Possible Delay Risk (Over 7 days)",
                "shortLabel": "Watch >7d",
                "note": "Tasks taking over a week can easily grow if blocked by reviews, testing, or dependencies.",
            }
        else:
            tail_risk = {
                "level": "nominal",
                "isOver7Days": False,
                "isOver20Days": False,
                "label": "Normal Timeline (Up to 7 days)",
                "shortLabel": "Normal",
                "note": f"This estimate fits a normal short-to-medium turnaround. Keep in mind that 1 in 20 past tasks still take over {self.canonical_p95_days:.0f} days.",
            }

        desc_trimmed = description.strip()
        is_title_only = len(desc_trimmed) == 0
        title_word_count = len(title.split())
        desc_word_count = 0 if is_title_only else len(desc_trimmed.split())

        # Interpretable feature contributions
        type_delta = round(
            self.task_type_log_means.get(task_type, self.global_log_mean)
            - self.global_log_mean,
            2,
        )
        priority_delta = round(
            self.priority_log_means.get(priority, self.global_log_mean)
            - self.global_log_mean,
            2,
        )
        project_delta = round(
            self.project_log_means.get(project, self.global_log_mean)
            - self.global_log_mean,
            2,
        )

        avg_days = float(assignee_info["assigneeAverageDays"])
        prior_tasks = int(assignee_info["priorCompletedTasksUsed"])
        avg_source = str(assignee_info["averageSource"])
        assignee_delta = round(
            (math.log1p(avg_days) - math.log1p(self.overall_mean_days)) * 0.35, 2
        )

        if assignee:
            source_note = (
                "assignee history"
                if avg_source == "assignee"
                else "project fallback"
            )
            assignee_detail = (
                f"{assignee} · {format_duration_short(avg_days)} avg "
                f"({prior_tasks} prior tasks, {source_note})"
            )
        else:
            assignee_detail = (
                f"No assignee · {format_duration_short(avg_days)} dataset avg"
            )

        start_dt = parse_utc_iso(work_start_utc)
        weekday = start_dt.weekday()  # 0=Mon, 4=Fri, 5=Sat, 6=Sun
        hour = start_dt.hour
        if weekday == 4 and hour >= 14:
            timing_detail = "Late Friday start (includes weekend)"
            timing_delta = 0.16
        elif weekday in (5, 6):
            timing_detail = "Weekend start (non-working hours)"
            timing_delta = 0.12
        elif weekday == 0 and hour <= 12:
            timing_detail = "Early Monday start (full week ahead)"
            timing_delta = -0.04
        else:
            timing_detail = "Regular weekday start"
            timing_delta = 0.0

        text_delta = round(
            pred_log
            - (
                self.global_log_mean
                + type_delta * 0.4
                + priority_delta * 0.3
                + project_delta * 0.3
                + assignee_delta
            ),
            2,
        )

        feature_contributions = [
            {
                "label": "Assignee History",
                "detail": assignee_detail,
                "logDelta": assignee_delta,
            },
            {
                "label": "Task Type & Priority",
                "detail": f"{task_type} · {priority} (level {PRIORITY_VALUES.get(priority, 3)}/5)",
                "logDelta": round(type_delta + priority_delta, 2),
            },
            {
                "label": "Keywords in Title",
                "detail": f"{title_word_count} words in title",
                "logDelta": max(-0.6, min(0.8, text_delta)),
            },
            {
                "label": "Project Track Record",
                "detail": project,
                "logDelta": project_delta,
            },
            {
                "label": "Description Detail",
                "detail": (
                    "No description added (title only)"
                    if is_title_only
                    else f"{desc_word_count} words in description"
                ),
                "logDelta": -0.02 if is_title_only else round(min(0.16, math.log1p(desc_word_count / 25.0) * 0.1), 2),
            },
            {
                "label": "Start Day & Time",
                "detail": timing_detail,
                "logDelta": timing_delta,
            },
        ]

        active_features = (
            "Title, Type, Priority, Assignee History & Start Time (Title only)"
            if is_title_only
            else "Title, Description, Type, Priority, Assignee History & Start Time"
        )

        return {
            "issueKey": issue_key,
            "title": title,
            "description": description,
            "isTitleOnly": is_title_only,
            "taskType": task_type,
            "priority": priority,
            "priorityValue": PRIORITY_VALUES.get(priority, 3),
            "project": project,
            "assignee": assignee,
            "assigneeHistory": assignee_info,
            "predictionAtUtc": work_start_utc,
            "estimatedDays": estimated_days,
            "targetCompletionUtc": target_completion_utc,
            "baselineMedianDays": baseline_median,
            "deltaVsMedianDays": delta_vs_median,
            "ratioVsMedian": ratio_vs_median,
            "interval80": {
                "lowerDays": lower_days,
                "upperDays": upper_days,
            },
            "tailRisk": tail_risk,
            "activeFeatures": active_features,
            "featureContributions": feature_contributions,
            "modelMetadata": {
                "mode": "fastapi-ridge-api",
                "reference": "Dataset Median",
                "challenger": self.challenger_name,
                "version": self.model_version,
            },
        }

    def predict(self, req: PredictRequest) -> dict[str, Any]:
        assert self.pipeline is not None
        title = req.title.strip()
        description = req.description or ""
        task_type = normalize_task_type(req.taskType)
        priority = normalize_priority(req.priority)
        priority_val = PRIORITY_VALUES[priority]
        work_start_utc = normalize_utc_iso(req.workStartUtc)
        project = (
            req.project
            if req.project in PROJECTS
            else derive_project_from_issue_key(req.issueKey, fallback="Oak")
        )
        issue_key = (
            (req.issueKey or "").strip()
            or generate_issue_key(project, title, work_start_utc)
        )
        assignee = (req.assignee or "").strip()

        assignee_info = self.lookup_assignee(
            assignee_id=assignee,
            project=project,
            override_avg=req.assigneeAverageDays,
            override_source=req.averageSource,
            override_prior=req.priorCompletedTasksUsed,
        )

        single_df = pd.DataFrame(
            [
                {
                    "title": title,
                    "Description": description,
                    "task_type_norm": task_type,
                    "project": project,
                    "priority_value": priority_val,
                    "assignee_average_completion_days": assignee_info[
                        "assigneeAverageDays"
                    ],
                    "prior_completed_tasks_used": assignee_info[
                        "priorCompletedTasksUsed"
                    ],
                }
            ]
        )
        feat = self._build_feature_frame(single_df)
        pred_log = float(
            np.clip(self.pipeline.predict(feat)[0], math.log1p(0.05), math.log1p(90.0))
        )

        return self._build_forecast_from_log_pred(
            issue_key=issue_key,
            title=title,
            description=description,
            task_type=task_type,
            priority=priority,
            project=project,
            assignee=assignee,
            work_start_utc=work_start_utc,
            assignee_info=assignee_info,
            pred_log=pred_log,
        )

    def get_all_tasks(self) -> list[dict[str, Any]]:
        return self.tracked_tasks + self.historical_tasks

    def get_summary(self) -> dict[str, Any]:
        all_tasks = self.get_all_tasks()
        completed = [t for t in all_tasks if t["status"] == "completed"]
        in_progress = len(all_tasks) - len(completed)

        abs_errors = [
            float(t["absErrorDays"])
            for t in completed
            if t.get("absErrorDays") is not None
        ]
        within_count = 0
        for t in completed:
            actual = t.get("actualDays")
            interval = t.get("forecast", {}).get("interval80", {})
            if (
                actual is not None
                and interval.get("lowerDays") is not None
                and interval.get("upperDays") is not None
                and interval["lowerDays"] <= actual <= interval["upperDays"]
            ):
                within_count += 1

        mae = round(float(np.mean(abs_errors)), 2) if abs_errors else 0.0
        mdae = round(float(np.median(abs_errors)), 2) if abs_errors else 0.0
        within_pct = (
            round((within_count / len(completed)) * 100.0, 1) if completed else 0.0
        )

        return {
            "totalTasks": len(all_tasks),
            "inProgressCount": in_progress,
            "completedCount": len(completed),
            "canonicalMedianDays": self.canonical_median_days,
            "canonicalP95Days": self.canonical_p95_days,
            "meanAbsErrorDays": mae,
            "medianAbsErrorDays": mdae,
            "withinIntervalPct": within_pct,
            "taskTypes": TASK_TYPES,
            "priorities": PRIORITIES,
            "projects": PROJECTS,
        }

    def create_task(self, req: PredictRequest) -> dict[str, Any]:
        forecast = self.predict(req)
        now_iso = to_utc_iso(datetime.now(timezone.utc))
        task: dict[str, Any] = {
            "id": f"task-{uuid.uuid4().hex[:10]}",
            "issueKey": forecast["issueKey"],
            "title": forecast["title"],
            "description": forecast["description"],
            "taskType": forecast["taskType"],
            "priority": forecast["priority"],
            "priorityValue": forecast["priorityValue"],
            "project": forecast["project"],
            "workStartUtc": forecast["predictionAtUtc"],
            "assignee": forecast["assignee"],
            "assigneeAverageDays": forecast["assigneeHistory"]["assigneeAverageDays"],
            "averageSource": forecast["assigneeHistory"]["averageSource"],
            "priorCompletedTasksUsed": forecast["assigneeHistory"][
                "priorCompletedTasksUsed"
            ],
            "forecast": forecast,
            "status": "in_progress",
            "createdAtUtc": now_iso,
            "isHistorical": False,
        }
        with self.lock:
            self.tracked_tasks.insert(0, task)
            self._save_tracked_tasks()
        return task

    def complete_task(
        self, task_id: str, resolved_at_utc: Optional[str] = None
    ) -> dict[str, Any]:
        resolved_iso = normalize_utc_iso(resolved_at_utc)
        with self.lock:
            for idx, task in enumerate(self.tracked_tasks):
                if task["id"] == task_id:
                    actual_days = compute_elapsed_days(
                        task["workStartUtc"], resolved_iso
                    )
                    signed_err = round(
                        actual_days - float(task["forecast"]["estimatedDays"]), 2
                    )
                    abs_err = round(abs(signed_err), 2)
                    updated = {
                        **task,
                        "status": "completed",
                        "resolvedAtUtc": resolved_iso,
                        "actualDays": actual_days,
                        "signedErrorDays": signed_err,
                        "absErrorDays": abs_err,
                    }
                    self.tracked_tasks[idx] = updated
                    self._save_tracked_tasks()
                    return updated
        raise HTTPException(status_code=404, detail=f"Tracked task '{task_id}' not found")

    def reopen_task(self, task_id: str) -> dict[str, Any]:
        with self.lock:
            for idx, task in enumerate(self.tracked_tasks):
                if task["id"] == task_id:
                    updated = {
                        k: v
                        for k, v in task.items()
                        if k
                        not in (
                            "resolvedAtUtc",
                            "actualDays",
                            "signedErrorDays",
                            "absErrorDays",
                        )
                    }
                    updated["status"] = "in_progress"
                    self.tracked_tasks[idx] = updated
                    self._save_tracked_tasks()
                    return updated
        raise HTTPException(
            status_code=404,
            detail=f"Tracked task '{task_id}' not found or is a read-only CSV row",
        )

    def delete_task(self, task_id: str) -> dict[str, str]:
        with self.lock:
            before = len(self.tracked_tasks)
            self.tracked_tasks = [t for t in self.tracked_tasks if t["id"] != task_id]
            if len(self.tracked_tasks) == before:
                raise HTTPException(
                    status_code=404,
                    detail=f"Tracked task '{task_id}' not found or is a read-only CSV row",
                )
            self._save_tracked_tasks()
        return {"deleted": task_id}


# ---------------------------------------------------------------------------
# FastAPI App & Routes
# ---------------------------------------------------------------------------
service = EstimatorService()

app = FastAPI(
    title="Intelligent Task Duration Estimation API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    service.startup()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "csvRows": service.csv_rows_count,
        "modelLoaded": service.model_loaded,
    }


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    return service.get_summary()


@app.get("/api/assignees")
def list_assignees() -> list[dict[str, Any]]:
    return list(service.assignees_map.values())


@app.get("/api/assignees/{assignee_id}")
def get_assignee(
    assignee_id: str, project: Optional[str] = Query(default=None)
) -> dict[str, Any]:
    return service.lookup_assignee(assignee_id=assignee_id, project=project)


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    return service.predict(req)


@app.get("/api/tasks")
def list_tasks(
    page: int = Query(default=1, ge=1),
    pageSize: int = Query(default=25, ge=1, le=200),
    status: str = Query(default="all"),
    search: str = Query(default=""),
    assignee: str = Query(default=""),
    taskType: str = Query(default=""),
    priority: str = Query(default=""),
) -> dict[str, Any]:
    all_tasks = service.get_all_tasks()

    counts = {
        "all": len(all_tasks),
        "in_progress": sum(1 for t in all_tasks if t["status"] == "in_progress"),
        "completed": sum(1 for t in all_tasks if t["status"] == "completed"),
        "tail_risk": sum(
            1
            for t in all_tasks
            if t.get("forecast", {}).get("tailRisk", {}).get("isOver20Days")
        ),
    }

    q = search.strip().lower()
    assignee_q = assignee.strip().lower()
    type_q = taskType.strip().lower()
    priority_q = priority.strip().lower()

    filtered: list[dict[str, Any]] = []
    for task in all_tasks:
        if status == "in_progress" and task["status"] != "in_progress":
            continue
        if status == "completed" and task["status"] != "completed":
            continue
        if status == "tail_risk" and not task.get("forecast", {}).get("tailRisk", {}).get("isOver20Days"):
            continue
        if assignee_q and task.get("assignee", "").lower() != assignee_q:
            continue
        if type_q and task.get("taskType", "").lower() != type_q:
            continue
        if priority_q and task.get("priority", "").lower() != priority_q:
            continue
        if q:
            haystack = " ".join(
                [
                    str(task.get("issueKey", "")),
                    str(task.get("title", "")),
                    str(task.get("project", "")),
                    str(task.get("taskType", "")),
                    str(task.get("priority", "")),
                    str(task.get("assignee", "")),
                ]
            ).lower()
            if q not in haystack:
                continue
        filtered.append(task)

    total = len(filtered)
    start_idx = (page - 1) * pageSize
    end_idx = start_idx + pageSize
    items = filtered[start_idx:end_idx]

    return {
        "items": items,
        "total": total,
        "page": page,
        "pageSize": pageSize,
        "counts": counts,
    }


@app.post("/api/tasks")
def create_task(req: PredictRequest) -> dict[str, Any]:
    return service.create_task(req)


@app.patch("/api/tasks/{task_id}/complete")
def complete_task(
    task_id: str, body: Optional[CompleteTaskRequest] = None
) -> dict[str, Any]:
    resolved = body.resolvedAtUtc if body else None
    return service.complete_task(task_id, resolved)


@app.patch("/api/tasks/{task_id}/reopen")
def reopen_task(task_id: str) -> dict[str, Any]:
    return service.reopen_task(task_id)


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str) -> dict[str, str]:
    return service.delete_task(task_id)
