# Missing-description duration experiments

This study is archived. For current data preparation and the status of future experiments, see the [Phase 1 report](../../PHASE_1_REPORT.md).

This experiment predicts elapsed calendar days from recorded work start to resolution. It trains on [`artifacts/preprocessing/cleaned.csv`](../../artifacts/preprocessing/cleaned.csv), the saved output of [`data_preprocessing.ipynb`](../data_preprocessing.ipynb). It preserves the [previous experiment](../model-improvement/README.md) and its chronological cutoffs.

## Results

**Combined text with hybrid TF-IDF and MiniLM, using XGBoost trained on `log1p(days)`, won validation at 4.639 days MAE.** The historical training median scored 4.769 days on that validation window. After refitting, the winner scored **5.710 days MAE** on the same 266 historical test tasks used for the previous comparison. Prior tuned XGBoost scored **5.771 days** and the refit median scored **5.679 days**. The new model reduced MAE by 0.061 days versus prior XGBoost. Against the median, the observed MAE improvement was **−0.54%** with a 95% paired interval of **−5.48% to +2.79%**, equivalent to **−0.225 to +0.193 days**. The model's baseline advantage remains unestablished. [Historical comparison](results/historical_comparison.csv) · [Test metrics and intervals](results/test_group_metrics.csv)

| Validation finalist | Experiment | Representation | Target | CV MAE | Validation MAE |
| --- | --- | --- | --- | ---: | ---: |
| XGBoost | E2 | Hybrid | log1p | 7.492 | 4.639 |
| Gradient Boosting | E2 | Hybrid | Days | 7.523 | 4.646 |
| Random Forest | E1 | MiniLM | log1p | 7.598 | 4.881 |
| Ridge | E3 | Hybrid | log1p | 7.548 | 5.253 |
| Training median | — | — | Days | 7.544 | 4.769 |

The CV column averages fold MAE for each validation finalist. Log training lowered CV MAE in 47 of 48 matched experiment, representation and learner pairs and lowered validation MAE in 38 of 48 pairs. The best TF-IDF-only and MiniLM-only models reached 4.656 and 4.660 validation days MAE. The selected XGBoost uses the absolute-error objective with 100 trees, maximum depth 2 and a 0.05 learning rate. [All 96 comparisons](results/model_comparison.csv) · [Tuning trials](results/cv_trials.csv) · [Selection and parameters](results/selection.json)

- **Combined text and count features.** E2 beat E1 in 6 of 24 fixed-setting matches and was 0.198 days worse on average across them. E3 beat E2 in 14 of 24 matches, with a small mean reduction of 0.033 days. The best validation MAE was 4.639 days for E2 and 4.650 for E3. Evidence for adding description presence and length features was mixed.
- **Separate vectors.** At fixed settings, E4 beat E3 in 19 of 24 matches with a mean improvement of 0.105 days. For MiniLM alone, E4 won 6 of 8 matches, with a 0.107-day mean gain. After tuning, the best E4 MiniLM configuration scored 4.680 days versus 4.668 for E3. The best E4 hybrid scored 4.654 versus 4.650 for E3. Separate vectors often helped at fixed settings, while the strongest validation results favored the combined representation. In development, 173 descriptions and 184 combined texts exceeded MiniLM's token limit. [Matched ablations](results/matched_ablations.csv) · [Configuration](results/configuration.json)
- **Title-only tasks.** The winner handled absent, null, empty and whitespace-only descriptions. On 73 naturally title-only test tasks the model achieved 7.261 days MAE versus 7.494 for the median. The paired interval for the 3.10% improvement was −1.68% to +10.87%. This subgroup had a median actual duration of 3.640 days versus 0.536 days for tasks with descriptions, so the raw difference in MAE across groups mixes duration and description effects.
- **Long tasks.** All 21 test issues above 20 days were underestimated. Their mean actual duration was 41.65 days versus a mean prediction of 1.38 days. The largest prediction anywhere on test was 7.15 days. Long outcomes were sparse, and excluding 14 unavailable validation labels lowered that window's mean from 8.680 to 4.976 days. With log training and absolute loss, the selected model favors typical durations. The export has limited information about factors that could explain elapsed time, such as blocking dependencies or work interruptions. [Cohort summary](results/cohort.csv) · [Actual vs. predicted](results/plots/actual_vs_predicted.png)

### Historical test group metrics

Positive improvement indicates lower MAE than the historical training median. R² is calculated around each group's actual mean.

| Group | n | MAE (days) | RMSE (days) | R² | Median MAE (days) | MAE improvement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All tasks | 266 | 5.710 | 13.254 | −0.132 | 5.679 | −0.54% |
| With description | 193 | 5.123 | 12.861 | −0.085 | 4.993 | −2.61% |
| Without description | 73 | 7.261 | 14.240 | −0.301 | 7.494 | +3.10% |
| ≤1 day | 128 | 1.264 | 1.383 | −24.301 | 0.719 | −75.89% |
| >1 to 7 days | 88 | 2.356 | 2.827 | −2.000 | 2.690 | +12.41% |
| >7 to 20 days | 29 | 10.489 | 11.264 | −7.198 | 11.260 | +6.85% |
| >20 days | 21 | 40.265 | 44.773 | −4.272 | 40.735 | +1.16% |

The validation [group permutation analysis](results/validation_feature_importance.csv) increased MAE by 0.107 days when the combined MiniLM block was permuted and by 0.089 days when the combined TF-IDF block was permuted. It measures fitted-model reliance on this validation window. [Native importance and Ridge coefficients](results/native_feature_importance.csv) use different scales and definitions for each family.

- [Validation MAE chart](results/plots/mae_comparison.png) · [Residual distribution](results/plots/error_distribution.png) · [Description subgroup chart](results/plots/description_performance.png) · [Feature importance chart](results/plots/feature_importance.png)
- [Test predictions by issue](results/test_predictions.csv) · [Validation predictions by issue](results/validation_predictions.csv) · [Validation subgroups for all configurations](results/validation_groups.csv)

## Data and design

The export contains 1,767 tasks, including 742 without a usable description (42.0%). Null, absent and whitespace-only descriptions are represented by empty strings. No rows are excluded for missing text. The split still excludes labels that had yet to resolve at a fitting or selection cutoff. Word counts use whitespace-separated tokens after existing text normalization.

| Experiment | Text inputs | Additional structured inputs |
| --- | --- | --- |
| E1 | Title | — |
| E2 | Title and description joined with a space | — |
| E3 | Title and description joined with a space | Presence and word counts |
| E4 | Separate title and description blocks | Presence and word counts |

Every experiment retains standardized task type and priority, assignee history source, prior completion mean, log prior count, start weekday, month and weekend flag. History uses only outcomes resolved strictly before each task starts. Each scoring window uses a store frozen just before its cutoff. The export contains a single snapshot for each resolved issue, so availability of the recorded title, description, type, priority and assignee at work start remains unverified.

TF-IDF uses unigrams and bigrams, minimum document frequency 2, sublinear term frequency and L2 normalization. Its vocabulary budget is 1,200 terms, split evenly between the fields in E4. The frozen MiniLM checkpoint produces 384 normalized dimensions per field, with a 256-token limit. Each blank field maps to an all-zero embedding without being encoded. Blank description TF-IDF values are also zero. The hybrid concatenates lexical and semantic blocks. Each text block receives a weight of $1/\sqrt{k}$ for $k$ fields. E4 changes both the representation layout and the capacity available per text field, so the contrast measures the performance of the full representation.

Ridge, Random Forest, Gradient Boosting and XGBoost each run on the original and `log1p` targets. Inverse-transform log predictions with `expm1` and floor estimates at zero days. Five expanding chronological folds tune each of 96 combinations by mean fold MAE in days across three settings per tree learner and four for Ridge. Each fold learns its own vocabulary, IDF, one-hot categories and scales from eligible training rows. A fixed setting per learner is also scored across E1–E4 for matched ablations.

The original cutoffs give 1,222 fitting rows, 251 validation rows and 266 historical test rows. Choose one finalist per learner and the overall winner by validation MAE, using CV MAE to break ties. Refit those four finalists on 1,486 pre-test tasks whose labels had matured. Score the frozen winner and the refit training median on the historical test. Group intervals are paired percentile intervals from 5,000 UTC calendar-week bootstrap draws on the same test issues. Positive improvement means lower MAE than the median. Small groups and residual dependence across weeks can make these intervals unstable.

The original test window already informed project development. The tracked model export and the raw and cleaned project exports contain the same issue keys after normalization. The separate root export uses creation-to-resolution lead time and lacks work-start timestamps. The original test is therefore used as a retrospective comparison. A fresh chronological cohort would require newer tasks with recorded work-start snapshots and sufficient follow-up time for long-running work.

Descriptions had different effects in the JIRA and SCRAIM duration experiments in Sousa et al. The paper used term counts and a different fold design. See PDF pp. 6–7 and 10. [Applying Machine Learning to Estimate the Effort and Duration of Individual Tasks in Software Projects](../../research/papers/Applying_Machine_Learning_to_Estimate_the_Effort_and_Duration_of_Individual_Tasks_in_Software_Projects.pdf)

## Reproduce and predict

Open [missing_text_experiments.ipynb](missing_text_experiments.ipynb) in Jupyter or VS Code, select the project Python kernel, and run all cells. If `artifacts/preprocessing/cleaned.csv` is missing, run [the preprocessing notebook](../data_preprocessing.ipynb) first. The experiment reads the cleaned text, categories and timestamps from that export and refits all learned feature transformations on the chronological training windows.

If you previously ran the parallel version of the notebook, restart the kernel before running all cells. The setup cell sets the native thread limit before importing the numerical libraries, and the notebook trains one panel at a time to avoid the OpenMP kernel crash observed on macOS.

Use the pinned [requirements](../../requirements.txt). The executed notebook used Python 3.14.1 with the package versions listed in the [results configuration](results/configuration.json). On macOS, XGBoost requires an OpenMP runtime such as Homebrew's `libomp`. The first run can download the pinned MiniLM checkpoint. Set `HF_HUB_OFFLINE=1` when the checkpoint is available under `artifacts/preprocessing/model_cache`.

```sh
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=600 \
    machine-learning/missing-text-experiments/missing_text_experiments.ipynb
```

The notebook saves each family finalist's estimator, fitted preprocessing and frozen history in [models](models/). Load only trusted joblib files. The start timestamp can be supplied by the application. The task text can consist of a title alone, with all other fields optional. Inference reuses the frozen history for parity with evaluation.

```python
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

folder = Path("machine-learning/missing-text-experiments")
sys.path.insert(0, str(folder.resolve()))
selection = json.loads((folder / "results/selection.json").read_text())
model_file = selection["selected"]["model"].lower().replace(" ", "_") + ".joblib"
model = joblib.load(folder / "models" / model_file)

days = model.predict(pd.DataFrame([{
    "title": "Update query planner diagnostics",
    "prediction_at": "2026-12-12T08:00:00Z",
}]))
```

The saved MiniLM and hybrid bundles use the pinned checkpoint on inference. Pass `local_files_only=True` to `predict` in an offline environment, or `model_cache=...` for a different local checkpoint cache. This experiment's Python inference interface is independent of the dashboard's existing sample estimator.
