# Plain-Language Dashboard Copy & Explanation Redesign

Replace all statistical and machine-learning terminology across the Task Duration Estimator with everyday project language any team member can understand immediately, paired with lightweight hover/click help tooltips and plain-English explanations of what makes each task faster or slower.

## User Review & Critical Decisions

> [!IMPORTANT]
> All core preferences were confirmed during discovery and are locked into this plan. Review the terminology mapping and layout notes below before we apply the changes.

- **Confirmed Decision — Everyday Project Tone**: Use clear, practical project management terms (for example, *Typical Task Time*, *Average Difference*, *Likely Time Range*, and *High Delay Risk*) rather than statistical jargon (*Median*, *Mean Absolute Error*, *Val MAE*, *P10–P90*, *A3 TF-IDF Ridge*, or *log1p*).
- **Confirmed Decision — Plain Language with Help Tooltips**: Remove technical model and benchmark names from visible labels and provide small, accessible `?` help tooltips on key metrics and comparisons that explain how each number works in one plain sentence.
- **Confirmed Decision — Plain Reasons in Forecast Card**: Rewrite the bottom factor breakdown into human-readable reasons explaining whether each factor adds time, keeps the task shorter, or has a typical impact, and simplify the footer into plain start time, inputs used, and browser save status.
- **Included Polish — Exact Timeline Label Alignment**: Align the timeline reference labels (*Typical 0.93 d*, *7 d*, *20 d*) directly beneath their corresponding positions on the Likely Time Range bar so the visual scale matches its tick marks accurately.

---

## 1. Overview & Core Concept

- **What It Does**: Keeps every calculation, UTC timestamp check, local save behavior, and task tracking workflow intact while translating the entire interface into approachable, plain-English project language.
- **Target Audience**: Project managers, engineers, product owners, and non-technical stakeholders who want clear turnaround estimates, honest uncertainty ranges, and real-world accuracy tracking without needing a data science background.
- **Key Value**: Eliminates friction and guesswork when reading estimates—users immediately grasp how long a task is likely to take, why it is shorter or longer than usual, and how closely past estimates matched reality.

---

## 2. User Experience & Visual Design

### Plain-Language Terminology Map

| Previous Technical Term | New Plain-Language Label | Tooltip / Helper Clarification |
| :--- | :--- | :--- |
| Reference: Training Median \| Challenger: A3 TF-IDF Ridge | Typical Benchmark vs. Smart Estimate | Compares a typical ~1-day task against an estimate tailored to your task details. |
| Median Benchmark (Canonical Dev Median · P95) | Typical Task Time | Half of past tasks finish in under a day; the slowest 5% take over 49 days. |
| Incumbent Challenger (A3) · Val MAE | Estimator Accuracy (`±4.64 days` avg difference) | Average gap between estimates and actual finish times across historical tasks. |
| Logged Mean Absolute Error · Mean signed error | Your Logged Accuracy | Average difference between your estimates and actual completion times for finished tasks. |
| Prediction-time contract / `prediction_at` | Enter what you know before starting work | Starting timestamp used to calculate the expected finish date. |
| Verified empty state | No description added | Leaving this blank is fine—estimates work from the title alone. |
| Baseline Reference vs. Learned Challenger | Compared to a Typical Task | Shows how your task's estimate compares with the usual 0.93-day benchmark. |
| 80% Prediction Interval (P10 – P90) | Likely Time Range (8 out of 10 tasks) | Most similar tasks finish somewhere inside this shaded window. |
| Work-Start Feature Signals (`log1p contribution`) | Why This Estimate Is Longer or Shorter | Plain impact tags (*Adds major time*, *Adds time*, *Typical impact*, *Keeps it shorter*). |
| Tail Risk >20d | High Delay Risk (Over 20 days) | Large tasks often run much longer; consider splitting into smaller steps. |
| Actual Outcome / Signed error (`err +0.48 d`) | Actual Time (`+0.48 d slower` / `-0.14 d faster`) | Exact elapsed UTC days between work start and completion. |

### Key User Flows

1. **Glance at Overview Metrics**: Four clean cards summarize active tasks, typical task time, historical estimator accuracy, and the user's own logged accuracy—each with a keyboard- and click-accessible `?` tooltip for quick context.
2. **Estimate a New Task**: Users enter a title (plus optional description, type, priority, project, UTC start time, and assignee) using familiar labels and click **Estimate Time Needed** or **Save & Track Task**.
3. **Understand the Forecast & Reasons**: The right-hand forecast card displays **Estimated Time to Finish**, **Expected Finish Date (UTC)**, a side-by-side comparison to a typical task, an aligned **Likely Time Range** bar, a clear risk banner, and plain-English reasons showing what pushed the estimate up or down.
4. **Track & Compare Actual Results**: Clicking any row in **Tracked Tasks & Actual Results** loads its forecast; clicking **Mark Done** lets the user confirm the UTC finish time and immediately displays whether it finished faster or slower than estimated.

### Visual Identity & Theme

- **Aesthetic Direction**: Calm, analytical, high-clarity workspace with zero clutter or technical noise—preserving the strict white-and-teal visual language.
- **Color Palette & Mood**: Pure white (`#FFFFFF`) surfaces on cool alabaster (`#F8FAFC`) canvas; deep teal (`#0D9488`) primary actions and active tabs; dark teal (`#115E59`) hover and key highlights; soft teal tint (`#F0FDFA`) for selected rows and active callouts; muted amber (`#FEF3C7` / `#B45309`) for high delay risk; soft emerald (`#D1FAE5` / `#065F46`) for completed tasks.
- **Typography & Hierarchy**: `Plus Jakarta Sans` headings, `DM Sans` readable labels, and `IBM Plex Mono` with strict `tabular-nums` alignment for all day counts, dates, and accuracy figures.
- **Interactive Feedback**: Tooltips open cleanly on hover, focus, or click/tap (with Escape-to-close support and screen-reader `aria-describedby` wiring) so mobile and keyboard users get the same effortless clarity as desktop pointer users.

---

## 3. Key Product Decisions & Trade-Offs

- **Accessible Click-and-Hover Tooltips Instead of Native `title` Attributes**
  - *Chosen Approach*: Build a lightweight reusable `InfoTooltip` button component with clean white-on-slate bordered popover styling that works on hover, keyboard focus, and touch tap.
  - *Why*: Native browser `title` tooltips have a slow delay, cannot be styled, and do not work reliably on touchscreens or keyboard navigation.
  - *Alternatives Considered*: Inline subtitle paragraphs everywhere (rejected because extra prose would clutter the compact KPI cards and headers).
- **Qualitative Impact Tags Instead of Raw `log1p` Numbers**
  - *Chosen Approach*: Keep the exact deterministic math under the hood, but display plain impact tags (*Adds major time*, *Adds some time*, *Typical impact*, *Shorter turnaround*) alongside human descriptions of each factor (e.g., *Keywords in title*, *Project track record*, *Weekend start delay*).
  - *Why*: Raw log-space coefficients like `+0.34` are meaningless to non-technical users, whereas directional impact labels immediately explain *why* an estimate is 3 days vs. 32 days.
  - *Alternatives Considered*: Converting log deltas into rough day deltas (rejected because additive day approximations do not sum accurately under a nonlinear log transform and could confuse users when totals don't add up).
- **Preserve Exact UTC Math & Future API Hooks Under the Hood**
  - *Chosen Approach*: Keep exact millisecond UTC math and internal research metadata intact inside the estimator engine while exposing plain-English copy fields for UI rendering.
  - *Why*: Users get clear everyday copy without losing accuracy, determinism, or readiness for a future backend inference service.

---

## 4. Technical Architecture & Data Strategy *(Technical Reference)*

### Component & Interaction Flow

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Top Navigation Bar                                                      │
│ [Task Duration Estimator]   [Typical Benchmark vs. Smart Estimate (?)]  │
│                                                            [Demo Mode]  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Overview KPI Strip (4 Cards + Accessible InfoTooltip)                   │
│ [Tracked Tasks] [Typical Task Time (?)] [Estimator Accuracy (?)]        │
│ [Your Logged Accuracy (?)]                                              │
└───────────────────┬───────────────────────────────┬─────────────────────┘
                    │                               │
                    ▼                               ▼
┌───────────────────────────────────┐ ┌───────────────────────────────────┐
│ Estimate a New Task Form          │ │ Live Forecast & Risk Card         │
│ - Task ID, Project, Title         │ │ - Estimated Time & Expected Date  │
│ - Optional Description            │ │ - Compared to Typical Task (?)    │
│ - Type, Priority, Start (UTC)     │ │ - Aligned Likely Time Range (?)   │
│ - [Estimate Time Needed]          │ │ - Delay Risk Banner               │
│ - [Save & Track Task]             │ │ - Plain Reasons (Longer/Shorter)  │
│                                   │ │ - Plain Saved & Start Footer      │
└───────────────────┬───────────────┘ └─────────────────▲─────────────────┘
                    │                                   │
                    └───────────────┬───────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Tracked Tasks & Actual Results (localStorage-persisted)                 │
│ Filters: [All] [In Progress] [Done] [High Risk (>20d)] + Search         │
│ Row Click ──► Inspect Forecast Card  |  [Mark Done] ──► Live Accuracy   │
└─────────────────────────────────────────────────────────────────────────┘
```

### Data & State Mapping

- **Estimator Engine**: Retains deterministic work-start duration calculation, exact UTC arithmetic (`(resolved - started) / 86400000`), and `localStorage` persistence; adds plain-English reason labels, directional impact levels (`adds_major`, `adds_some`, `neutral`, `shortens`), and everyday risk copy.
- **Reusable Tooltip Component**: Self-contained interactive button (`type="button"`) managing hover, focus, tap toggle, outside-click dismissal, and Escape-key dismissal with viewport-safe alignment.
- **Backwards-Compatible Persistence**: Any tasks already saved in `localStorage` seamlessly render with the new plain-language labels without breaking or requiring a manual reset.
