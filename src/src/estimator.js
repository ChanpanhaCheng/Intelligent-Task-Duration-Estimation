/**
 * Deterministic Work-Start Task Duration Estimator (Demo Surrogate for A3 TF-IDF Ridge)
 *
 * All calendar duration arithmetic uses exact UTC epoch milliseconds:
 *   elapsedDays = (Date.parse(resolvedUtc) - Date.parse(startedUtc)) / 86400000
 * rather than naive local calendar-day rounding.
 *
 * -----------------------------------------------------------------------------
 * FUTURE VERSIONED PYTHON INFERENCE API INTEGRATION BOUNDARY
 * -----------------------------------------------------------------------------
 * When connecting this frontend to the production scikit-learn / Python service,
 * replace `estimateWorkStartDuration(payload)` with an async call to the
 * versioned inference endpoints:
 *
 *   1. Work-Start Contract (strictly pre-execution fields):
 *      POST /api/v1/predict_work_start
 *      Body: {
 *        issue_key, title, description, // "" preserved verbatim as verified empty state
 *        task_type, priority, project,
 *        prediction_at_utc, assignee
 *      }
 *
 *   2. Verified Cohort Evaluation / Reconciliation Contract:
 *      POST /api/v1/predict_verified
 *      Body: { ...workStartPayload, resolved_at_utc }
 *
 * See `buildRemoteInferencePayload` and `predictWorkStartRemote` at the bottom
 * of this module for the exact wire contract.
 */

export const MS_PER_DAY = 86_400_000;

export const RESEARCH_BENCHMARKS = Object.freeze({
  canonicalMedianDays: 0.94,
  canonicalP95Days: 47.96,
  challengerName: 'TF-IDF + Assignee Ridge',
  referenceName: 'Dataset Median',
  challengerValMaeDays: 4.635,
  challengerSubsetGainPct: 3.8,
  canonicalCohortCount: 1767,
  verifiedJiraCohortCount: 1767,
  modelVersion: 'ridge-tfidf-csv-v1',
});

export const TASK_TYPES = [
  'Task',
  'Bug Fix',
  'Improvement',
  'Technical task',
  'Sub-task',
  'Feature Development',
  'Test',
  'Dependency',
  'Story',
  'Documentation',
  'Epic',
  'Wish',
  'Dependency upgrade',
];

export const PRIORITIES = ['Lowest', 'Low', 'Normal', 'High', 'Highest'];

export const PRIORITY_VALUES = Object.freeze({
  Lowest: 1,
  Low: 2,
  Normal: 3,
  High: 4,
  Highest: 5,
});

export const PROJECTS = [
  'Oak',
  'Sling',
  'Struts',
  'OFBiz',
  'MyFaces',
  'Tapestry',
  'GitLab',
];

export const PROJECT_KEY_PREFIX = Object.freeze({
  Oak: 'OAK',
  Sling: 'SLING',
  Struts: 'WW',
  OFBiz: 'OFBIZ',
  MyFaces: 'MYFACES',
  Tapestry: 'TAP5',
  GitLab: 'gitlab#',
});

export function normalizeTaskType(raw) {
  if (!raw || typeof raw !== 'string') return 'Task';
  const trimmed = raw.trim();
  if (trimmed.toLowerCase() === 'bug') return 'Bug Fix';
  const match = TASK_TYPES.find((t) => t.toLowerCase() === trimmed.toLowerCase());
  return match || 'Task';
}

export function normalizePriority(raw) {
  if (!raw || typeof raw !== 'string') return 'Normal';
  const trimmed = raw.trim();
  const match = PRIORITIES.find((p) => p.toLowerCase() === trimmed.toLowerCase());
  return match || 'Normal';
}

export function deriveProjectFromIssueKey(issueKey, fallback = 'Oak') {
  if (!issueKey || typeof issueKey !== 'string') {
    return PROJECTS.includes(fallback) ? fallback : 'Oak';
  }
  const trimmed = issueKey.trim();
  const upper = trimmed.toUpperCase();
  if (trimmed.toLowerCase().startsWith('gitlab#')) return 'GitLab';
  if (upper.startsWith('OAK-')) return 'Oak';
  if (upper.startsWith('SLING-')) return 'Sling';
  if (upper.startsWith('WW-')) return 'Struts';
  if (upper.startsWith('OFBIZ-')) return 'OFBiz';
  if (upper.startsWith('MYFACES-')) return 'MyFaces';
  if (upper.startsWith('TAP5-')) return 'Tapestry';
  return PROJECTS.includes(fallback) ? fallback : 'Oak';
}

// Log-space weights calibrated around log1p(0.94) ≈ 0.6627
const BASE_LOG_INTERCEPT = Math.log1p(RESEARCH_BENCHMARKS.canonicalMedianDays);

const TASK_TYPE_LOG_WEIGHTS = Object.freeze({
  'Sub-task': -0.18,
  'Technical task': -0.08,
  Documentation: -0.14,
  Dependency: -0.1,
  'Dependency upgrade': -0.1,
  Test: -0.04,
  Task: 0.04,
  'Bug Fix': 0.2,
  Improvement: 0.28,
  Story: 0.42,
  Wish: 0.35,
  'Feature Development': 0.72,
  Epic: 0.85,
});

const PRIORITY_LOG_WEIGHTS = Object.freeze({
  Lowest: -0.16,
  Low: -0.08,
  Normal: 0.0,
  High: 0.16,
  Highest: 0.24,
});

const PROJECT_LOG_WEIGHTS = Object.freeze({
  Sling: -0.04,
  Oak: 0.14,
  Struts: 0.22,
  OFBiz: 0.26,
  MyFaces: 0.1,
  Tapestry: 0.16,
  GitLab: 0.08,
});

// Deterministic TF-IDF surrogate vocabulary (log-space additive weights)
const SHORT_HORIZON_TOKENS = Object.freeze({
  typo: -0.22,
  docs: -0.16,
  doc: -0.14,
  javadoc: -0.18,
  readme: -0.18,
  pom: -0.14,
  dependency: -0.1,
  dependencies: -0.1,
  bump: -0.16,
  version: -0.08,
  alignment: -0.08,
  rename: -0.12,
  log: -0.1,
  logging: -0.08,
  flaky: -0.04,
  test: -0.06,
  starter: -0.06,
  format: -0.12,
  comment: -0.14,
  trivial: -0.22,
});

const COMPLEXITY_TOKENS = Object.freeze({
  concurrent: 0.32,
  concurrency: 0.32,
  compaction: 0.26,
  checkpoint: 0.18,
  race: 0.3,
  deadlock: 0.36,
  memory: 0.22,
  leak: 0.28,
  cache: 0.16,
  index: 0.22,
  indexing: 0.24,
  query: 0.2,
  security: 0.32,
  regression: 0.2,
  orphaned: 0.16,
  lease: 0.14,
  timeout: 0.12,
  jmx: 0.12,
  metric: 0.14,
  parser: 0.26,
  serialization: 0.24,
});

const LONG_TAIL_TOKENS = Object.freeze({
  migrate: 0.44,
  migration: 0.48,
  jakarta: 0.42,
  architecture: 0.46,
  architectural: 0.46,
  rewrite: 0.52,
  refactor: 0.36,
  refactoring: 0.38,
  pipeline: 0.34,
  evaluator: 0.28,
  ognl: 0.3,
  multipart: 0.26,
  multiparts: 0.26,
  namespace: 0.28,
  compatibility: 0.32,
  framework: 0.36,
  distributed: 0.42,
  protocol: 0.34,
  schema: 0.32,
  redesign: 0.48,
  upgrade: 0.24,
  engine: 0.18,
  overhaul: 0.48,
});

/**
 * Deterministic 32-bit FNV-1a hash for tie-breaking stability.
 * Identical inputs always yield identical point estimates.
 */
function fnv1aHash(str) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/**
 * Tokenize text into lowercase alphanumeric terms for TF-IDF surrogate scoring.
 */
function tokenize(text) {
  if (!text || typeof text !== 'string') return [];
  return text
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length >= 2);
}

/**
 * Ensure a valid ISO-8601 UTC timestamp string.
 */
export function normalizeUtcIso(input) {
  if (!input) return new Date().toISOString();
  const parsed = Date.parse(input);
  if (Number.isNaN(parsed)) {
    return new Date().toISOString();
  }
  return new Date(parsed).toISOString();
}

/**
 * Exact UTC elapsed days arithmetic: (resolved - started) / 86400000.
 */
export function computeElapsedUtcDays(startedAtUtc, resolvedAtUtc) {
  const startMs = Date.parse(startedAtUtc);
  const endMs = Date.parse(resolvedAtUtc);
  if (Number.isNaN(startMs) || Number.isNaN(endMs)) {
    return 0;
  }
  const diffDays = (endMs - startMs) / MS_PER_DAY;
  return Math.max(0, Number(diffDays.toFixed(2)));
}

/**
 * Exact UTC timestamp addition by fractional calendar days.
 */
export function addUtcDays(startedAtUtc, days) {
  const startMs = Date.parse(normalizeUtcIso(startedAtUtc));
  const targetMs = startMs + days * MS_PER_DAY;
  return new Date(targetMs).toISOString();
}

/**
 * Format an ISO timestamp strictly in UTC: "YYYY-MM-DD HH:mm UTC".
 */
export function formatUtcTimestamp(isoString, includeUtcSuffix = true) {
  const date = new Date(normalizeUtcIso(isoString));
  const yyyy = date.getUTCFullYear();
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(date.getUTCDate()).padStart(2, '0');
  const hh = String(date.getUTCHours()).padStart(2, '0');
  const min = String(date.getUTCMinutes()).padStart(2, '0');
  return includeUtcSuffix
    ? `${yyyy}-${mm}-${dd} ${hh}:${min} UTC`
    : `${yyyy}-${mm}-${dd} ${hh}:${min}`;
}

/**
 * Format an ISO timestamp in 12-hour AM/PM format: "YYYY-MM-DD h:mm AM/PM".
 */
export function formatUtcTimestampAmPm(isoString) {
  const date = new Date(normalizeUtcIso(isoString));
  const yyyy = date.getUTCFullYear();
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(date.getUTCDate()).padStart(2, '0');
  const hour24 = date.getUTCHours();
  const period = hour24 < 12 ? 'AM' : 'PM';
  const hour12 = hour24 % 12 === 0 ? 12 : hour24 % 12;
  const min = String(date.getUTCMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd} ${hour12}:${min} ${period}`;
}

/**
 * Format a compact UTC date for table cells: "YYYY-MM-DD".
 */
export function formatUtcDateShort(isoString) {
  const date = new Date(normalizeUtcIso(isoString));
  const yyyy = date.getUTCFullYear();
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(date.getUTCDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

/**
 * Split a calendar-day duration into human-friendly value + unit.
 * Durations under 1 day (< 23.95 hours) automatically convert to hours.
 */
export function formatDurationParts(days, options = {}) {
  const { short = false, decimalsForDays = 2 } = options;
  const absDays = Math.abs(Number(days) || 0);
  const hours = absDays * 24;

  if (hours < 23.95) {
    const roundedHours = Number(hours.toFixed(1));
    const value = roundedHours.toFixed(1);
    const unit = short ? 'hrs' : roundedHours === 1 ? 'hour' : 'hours';
    return {
      value,
      unit,
      isHours: true,
      full: `${value} ${unit}`,
    };
  }

  const value = absDays.toFixed(decimalsForDays);
  const numericDays = Number(value);
  const unit = short ? 'd' : numericDays === 1 ? 'day' : 'days';
  return {
    value,
    unit,
    isHours: false,
    full: `${value} ${unit}`,
  };
}

/**
 * Format a duration string automatically in hours (< 1 day) or days (>= 1 day).
 */
export function formatDuration(days, options = {}) {
  return formatDurationParts(days, options).full;
}

/**
 * Format a lower-to-upper duration range cleanly across hours and days.
 */
export function formatDurationRange(lowerDays, upperDays) {
  const low = formatDurationParts(lowerDays);
  const high = formatDurationParts(upperDays);
  if (low.isHours && high.isHours) {
    return `${low.value} – ${high.value} hours`;
  }
  if (!low.isHours && !high.isHours) {
    return `${low.value} – ${high.value} days`;
  }
  return `${low.value} hrs – ${high.value} ${high.unit}`;
}

/**
 * Convert an ISO string to "YYYY-MM-DDTHH:mm" in UTC for <input type="datetime-local">.
 */
export function toUtcDatetimeLocalValue(isoString) {
  const date = new Date(normalizeUtcIso(isoString));
  const yyyy = date.getUTCFullYear();
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(date.getUTCDate()).padStart(2, '0');
  const hh = String(date.getUTCHours()).padStart(2, '0');
  const min = String(date.getUTCMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}T${hh}:${min}`;
}

/**
 * Parse a "YYYY-MM-DDTHH:mm" input value strictly as UTC ISO-8601.
 */
export function fromUtcDatetimeLocalValue(value) {
  if (!value || typeof value !== 'string') {
    return new Date().toISOString();
  }
  const trimmed = value.trim();
  const hasSeconds = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/.test(trimmed);
  const candidate = trimmed.endsWith('Z')
    ? trimmed
    : hasSeconds
      ? `${trimmed}Z`
      : `${trimmed}:00Z`;
  return normalizeUtcIso(candidate);
}

/**
 * Generate a deterministic-looking Jira issue key if left blank.
 */
export function generateIssueKey(project, title, workStartUtc) {
  const prefix = PROJECT_KEY_PREFIX[project] || 'TASK';
  const seed = `${project}|${title}|${workStartUtc}`;
  const num = 1000 + (fnv1aHash(seed) % 8900);
  return prefix === 'gitlab#' ? `gitlab#${num}` : `${prefix}-${num}`;
}

/**
 * Core deterministic estimator reflecting the A3 TF-IDF Ridge work-start contract.
 * Blank descriptions are preserved strictly as verified empty states.
 */
export function estimateWorkStartDuration(input) {
  const title = (input.title || '').trim();
  // Preserve empty description explicitly without imputing synthetic text
  const rawDescription = typeof input.description === 'string' ? input.description : '';
  const descriptionTrimmed = rawDescription.trim();
  const isTitleOnly = descriptionTrimmed.length === 0;

  const taskType = normalizeTaskType(input.taskType);
  const priority = normalizePriority(input.priority);
  const priorityValue = PRIORITY_VALUES[priority] ?? 3;
  const project = PROJECTS.includes(input.project)
    ? input.project
    : deriveProjectFromIssueKey(input.issueKey, 'Oak');
  const predictionAtUtc = normalizeUtcIso(input.workStartUtc);
  const assignee = (input.assignee || '').trim();
  const issueKey =
    (input.issueKey || '').trim() ||
    generateIssueKey(project, title, predictionAtUtc);

  // 1. Structural categorical weights
  const typeWeight = TASK_TYPE_LOG_WEIGHTS[taskType] ?? 0;
  const priorityWeight = PRIORITY_LOG_WEIGHTS[priority] ?? 0;
  const projectWeight = PROJECT_LOG_WEIGHTS[project] ?? 0;

  // 2. Deterministic TF-IDF lexical scoring (Title weighted higher than optional Description)
  const titleTokens = tokenize(title);
  const descTokens = isTitleOnly ? [] : tokenize(descriptionTrimmed);

  const uniqueTitleTokens = [...new Set(titleTokens)];
  const uniqueDescTokens = [...new Set(descTokens)];

  let rawLexicalScore = 0;
  let longTailTokenHits = 0;
  const matchedSignals = [];

  for (const token of uniqueTitleTokens) {
    if (SHORT_HORIZON_TOKENS[token] !== undefined) {
      rawLexicalScore += SHORT_HORIZON_TOKENS[token];
      matchedSignals.push({ token, weight: SHORT_HORIZON_TOKENS[token] });
    } else if (COMPLEXITY_TOKENS[token] !== undefined) {
      rawLexicalScore += COMPLEXITY_TOKENS[token];
      matchedSignals.push({ token, weight: COMPLEXITY_TOKENS[token] });
    } else if (LONG_TAIL_TOKENS[token] !== undefined) {
      rawLexicalScore += LONG_TAIL_TOKENS[token];
      longTailTokenHits += 1;
      matchedSignals.push({ token, weight: LONG_TAIL_TOKENS[token] });
    }
  }

  // Secondary description terms (attenuated by 0.4x so title-only remains first-class)
  if (!isTitleOnly) {
    let descDelta = 0;
    for (const token of uniqueDescTokens) {
      if (uniqueTitleTokens.includes(token)) continue;
      if (SHORT_HORIZON_TOKENS[token] !== undefined) {
        descDelta += SHORT_HORIZON_TOKENS[token] * 0.4;
      } else if (COMPLEXITY_TOKENS[token] !== undefined) {
        descDelta += COMPLEXITY_TOKENS[token] * 0.4;
      } else if (LONG_TAIL_TOKENS[token] !== undefined) {
        descDelta += LONG_TAIL_TOKENS[token] * 0.4;
        longTailTokenHits += 0.5;
      }
    }
    rawLexicalScore += Math.max(-0.25, Math.min(0.45, descDelta));
  }

  // Smooth L2-like saturation mimicking Ridge shrinkage over correlated TF-IDF n-grams
  const lexicalLogDelta = Math.tanh(rawLexicalScore / 1.55) * 0.94;

  // Mild structural length signal (longer, multi-clause specifications correlate with longer tails)
  const titleLengthTerm = Math.min(0.18, Math.max(-0.05, (titleTokens.length - 6) * 0.02));
  const descriptionStateWeight = isTitleOnly
    ? -0.02
    : Math.min(0.16, Math.log1p(descTokens.length / 25) * 0.11);

  // 3. UTC Calendar feature (Friday afternoon / weekend starts cross non-working calendar hours)
  const startDate = new Date(predictionAtUtc);
  const utcDay = startDate.getUTCDay(); // 0 = Sun, 5 = Fri, 6 = Sat
  const utcHour = startDate.getUTCHours();

  let calendarLogWeight = 0;
  if (utcDay === 5 && utcHour >= 14) {
    calendarLogWeight = 0.22;
  } else if (utcDay === 6 || utcDay === 0) {
    calendarLogWeight = 0.16;
  } else if (utcDay === 1 && utcHour <= 12) {
    calendarLogWeight = -0.04;
  }

  // 4. Interaction term for architectural features with high priority
  let interactionWeight = 0;
  if (
    (taskType === 'Feature Development' || taskType === 'Epic') &&
    (priority === 'High' || priority === 'Highest')
  ) {
    interactionWeight += 0.18;
  }
  if (longTailTokenHits >= 3) {
    interactionWeight += 0.14;
  }

  // 5. Assignee historical speed signal
  const hasAssigneeAvg =
    typeof input.assigneeAverageDays === 'number' && !Number.isNaN(input.assigneeAverageDays);
  const assigneeAverageDays = hasAssigneeAvg ? Math.max(0, input.assigneeAverageDays) : 10.0;
  const averageSource = input.averageSource || (hasAssigneeAvg && assignee ? 'assignee' : 'dataset');
  const priorCompletedTasksUsed =
    typeof input.priorCompletedTasksUsed === 'number' ? input.priorCompletedTasksUsed : 0;
  const assigneeWeight = hasAssigneeAvg
    ? Number(((Math.log1p(assigneeAverageDays) - Math.log1p(10.0)) * 0.25).toFixed(2))
    : assignee.length > 0
      ? -0.02
      : 0.04;

  // 6. Small deterministic hash residual (±0.03 in log space) for natural precision
  const hashVal = fnv1aHash(`${project}|${taskType}|${priority}|${title.toLowerCase()}|${isTitleOnly}`);
  const deterministicJitter = ((hashVal % 1000) / 1000 - 0.5) * 0.06;

  // Combine in log1p(days) space and clamp to realistic range [0.28d, 68.0d]
  const rawLogScore =
    BASE_LOG_INTERCEPT +
    typeWeight +
    priorityWeight +
    projectWeight +
    lexicalLogDelta +
    titleLengthTerm +
    descriptionStateWeight +
    calendarLogWeight +
    interactionWeight +
    assigneeWeight +
    deterministicJitter;

  const clampedLogScore = Math.max(Math.log1p(0.28), Math.min(Math.log1p(68), rawLogScore));
  const estimatedDays = Number(Math.expm1(clampedLogScore).toFixed(2));
  const targetCompletionUtc = addUtcDays(predictionAtUtc, estimatedDays);

  // Right-skewed 80% prediction interval (P10 to P90) reflecting canonical Jira skew (P95 = 49.30d)
  const uncertaintySpread = 0.88 + (isTitleOnly ? 0.1 : 0) + (estimatedDays > 10 ? 0.14 : 0);
  const lowerLog = Math.max(Math.log1p(0.12), clampedLogScore - uncertaintySpread * 0.62);
  const upperLog = Math.min(Math.log1p(95), clampedLogScore + uncertaintySpread * 1.15);

  const lowerDays = Number(Math.min(estimatedDays * 0.72, Math.expm1(lowerLog)).toFixed(2));
  const upperDays = Number(Math.max(estimatedDays * 1.85, Math.expm1(upperLog)).toFixed(2));

  const baselineMedianDays = RESEARCH_BENCHMARKS.canonicalMedianDays;
  const deltaVsMedianDays = Number((estimatedDays - baselineMedianDays).toFixed(2));
  const ratioVsMedian = Number((estimatedDays / baselineMedianDays).toFixed(2));

  // Delay risk classification (>20 days high risk, >7 days possible delay risk)
  const isOver20Days = estimatedDays > 20;
  const isOver7Days = estimatedDays > 7;

  let tailRisk;
  if (isOver20Days) {
    tailRisk = {
      level: 'high',
      isOver7Days: true,
      isOver20Days: true,
      label: 'High Delay Risk (Over 20 days)',
      shortLabel: 'High Risk >20d',
      note: 'Tasks this large are hard to predict accurately and often stretch much longer than planned. Consider breaking this into smaller milestones.',
    };
  } else if (isOver7Days || upperDays >= 28) {
    tailRisk = {
      level: 'elevated',
      isOver7Days: true,
      isOver20Days: false,
      label: 'Possible Delay Risk (Over 7 days)',
      shortLabel: 'Watch >7d',
      note: 'Tasks taking over a week can easily grow if blocked by reviews, testing, or dependencies.',
    };
  } else {
    tailRisk = {
      level: 'nominal',
      isOver7Days: false,
      isOver20Days: false,
      label: 'Normal Timeline (Up to 7 days)',
      shortLabel: 'Normal',
      note: 'This estimate fits a normal short-to-medium turnaround. Keep in mind that 1 in 20 past tasks still take over 49 days.',
    };
  }

  const activeFeatures = isTitleOnly
    ? 'Title, Type, Priority, Project & Start Time (Title only)'
    : 'Title, Description, Type, Priority, Project & Start Time';

  const typePriorityDelta = Number((typeWeight + priorityWeight + interactionWeight).toFixed(2));
  const keywordDelta = Number((lexicalLogDelta + titleLengthTerm).toFixed(2));
  const projectDelta = Number(projectWeight.toFixed(2));
  const descriptionDelta = Number(descriptionStateWeight.toFixed(2));
  const timingDelta = Number(calendarLogWeight.toFixed(2));

  const featureContributions = [
    {
      label: 'Assignee History',
      detail: hasAssigneeAvg
        ? `${assignee || 'Fallback'} · ${formatDuration(assigneeAverageDays, { short: true })} avg (${priorCompletedTasksUsed} prior tasks, ${averageSource === 'assignee' ? 'assignee history' : 'project fallback'})`
        : assignee
          ? `${assignee} · dataset baseline`
          : 'No assignee · dataset baseline',
      logDelta: assigneeWeight,
    },
    {
      label: 'Task Type & Priority',
      detail: `${taskType} · ${priority} (level ${priorityValue}/5)`,
      logDelta: typePriorityDelta,
    },
    {
      label: 'Keywords in Title',
      detail:
        matchedSignals.length > 0
          ? matchedSignals
              .slice(0, 4)
              .map((s) => s.token)
              .join(', ')
          : `${titleTokens.length} words in title`,
      logDelta: keywordDelta,
    },
    {
      label: 'Project Track Record',
      detail: project,
      logDelta: projectDelta,
    },
    {
      label: 'Description Detail',
      detail: isTitleOnly
        ? 'No description added (title only)'
        : `${descTokens.length} words in description`,
      logDelta: descriptionDelta,
    },
    {
      label: 'Start Day & Time',
      detail:
        calendarLogWeight > 0.19
          ? 'Late Friday start (includes weekend)'
          : calendarLogWeight > 0.1
            ? 'Weekend start (non-working hours)'
            : calendarLogWeight < 0
              ? 'Early Monday start (full week ahead)'
              : 'Regular weekday start',
      logDelta: timingDelta,
    },
  ];

  return {
    issueKey,
    title,
    description: rawDescription,
    isTitleOnly,
    taskType,
    priority,
    priorityValue,
    project,
    assignee,
    assigneeHistory: {
      assigneeId: assignee,
      assigneeAverageDays: Number(assigneeAverageDays.toFixed(2)),
      averageSource,
      priorCompletedTasksUsed,
    },
    predictionAtUtc,
    estimatedDays,
    targetCompletionUtc,
    baselineMedianDays,
    deltaVsMedianDays,
    ratioVsMedian,
    interval80: {
      lowerDays,
      upperDays,
    },
    tailRisk,
    activeFeatures,
    featureContributions,
    modelMetadata: {
      mode: 'demo-surrogate',
      reference: RESEARCH_BENCHMARKS.referenceName,
      challenger: RESEARCH_BENCHMARKS.challengerName,
      version: RESEARCH_BENCHMARKS.modelVersion,
    },
  };
}

/**
 * Reconcile a logged task when marked resolved at a given UTC timestamp.
 * Computes exact elapsed calendar days and signed error (actual - predicted).
 */
export function reconcileTaskOutcome(task, resolvedAtUtc) {
  const normalizedResolvedUtc = normalizeUtcIso(resolvedAtUtc);
  const actualDays = computeElapsedUtcDays(task.workStartUtc, normalizedResolvedUtc);
  const signedErrorDays = Number((actualDays - task.forecast.estimatedDays).toFixed(2));
  const absErrorDays = Number(Math.abs(signedErrorDays).toFixed(2));

  return {
    ...task,
    status: 'completed',
    resolvedAtUtc: normalizedResolvedUtc,
    actualDays,
    signedErrorDays,
    absErrorDays,
  };
}

/**
 * Build 5 realistic research-grounded sample Jira tasks across Oak, Sling, and Struts:
 * 1. Title-only Bug in Oak (In Progress)
 * 2. Completed Improvement in Sling (with actual vs. predicted reconciliation)
 * 3. Long-tail >20-day New Feature in Struts (In Progress, High Tail Risk)
 * 4. Completed Task in Sling (short horizon with actual vs. predicted reconciliation)
 * 5. Blocker Sub-task in Oak (In Progress)
 */
export function createSeedTasks(referenceNowMs = Date.now()) {
  const offsetIso = (daysAgo, hourUtc = 9, minuteUtc = 15) => {
    const d = new Date(referenceNowMs - daysAgo * MS_PER_DAY);
    d.setUTCHours(hourUtc, minuteUtc, 0, 0);
    return d.toISOString();
  };

  // Task 1: Title-only Task (Oak)
  const t1Start = '2024-01-05T09:42:12.290Z';
  const t1Input = {
    issueKey: 'OAK-10593',
    title: 'Upgrade jackson-databind dependency to 2.16.1',
    description: '',
    taskType: 'Task',
    priority: 'Normal',
    project: 'Oak',
    workStartUtc: t1Start,
    assignee: 'A0044',
    assigneeAverageDays: 5.13,
    averageSource: 'assignee',
    priorCompletedTasksUsed: 157,
  };
  const t1Forecast = estimateWorkStartDuration(t1Input);
  const t1Reconciled = reconcileTaskOutcome(
    {
      id: 'OAK-10593',
      ...t1Input,
      priorityValue: PRIORITY_VALUES[t1Input.priority],
      forecast: t1Forecast,
      status: 'in_progress',
      createdAtUtc: t1Start,
    },
    '2024-01-05T13:30:26.790Z'
  );

  // Task 2: Completed Improvement (Struts)
  const t2Start = '2024-01-24T08:10:51.312Z';
  const t2Input = {
    issueKey: 'WW-5388',
    title: 'Upgrade Commons Fileupload to FileUpload Jakarta Servlet 6',
    description:
      'There is a new version of JakartaEE FileUpload commons-fileupload2-jakarta-servlet6 2.0.0-M2.',
    taskType: 'Improvement',
    priority: 'Normal',
    project: 'Struts',
    workStartUtc: t2Start,
    assignee: 'A0033',
    assigneeAverageDays: 2.72,
    averageSource: 'assignee',
    priorCompletedTasksUsed: 4,
  };
  const t2Forecast = estimateWorkStartDuration(t2Input);
  const t2Reconciled = reconcileTaskOutcome(
    {
      id: 'WW-5388',
      ...t2Input,
      priorityValue: PRIORITY_VALUES[t2Input.priority],
      forecast: t2Forecast,
      status: 'in_progress',
      createdAtUtc: t2Start,
    },
    '2024-02-01T08:23:40.867Z'
  );

  // Task 3: GitLab Bug Fix (Highest priority)
  const t3Start = '2024-02-07T04:01:12.156Z';
  const t3Input = {
    issueKey: 'gitlab#440704',
    title: 'Migrate half-migrated internal events on Frontend',
    description:
      'Some events have not been fully migrated to InternalEvents across frontend tracking.',
    taskType: 'Bug Fix',
    priority: 'Highest',
    project: 'GitLab',
    workStartUtc: t3Start,
    assignee: 'G0001',
    assigneeAverageDays: 3.81,
    averageSource: 'project',
    priorCompletedTasksUsed: 2,
  };
  const t3Forecast = estimateWorkStartDuration(t3Input);
  const t3Reconciled = reconcileTaskOutcome(
    {
      id: 'gitlab#440704',
      ...t3Input,
      priorityValue: PRIORITY_VALUES[t3Input.priority],
      forecast: t3Forecast,
      status: 'in_progress',
      createdAtUtc: t3Start,
    },
    '2024-02-09T09:54:41.506Z'
  );

  return [t1Reconciled, t2Reconciled, t3Reconciled];
}

/**
 * -----------------------------------------------------------------------------
 * FUTURE PYTHON INFERENCE API ADAPTER STUBS
 * -----------------------------------------------------------------------------
 * Wire payloads formatted to match the versioned Python inference contract:
 *   - POST /v1/predict_work_start
 *   - POST /v1/predict_verified
 */
export function buildRemoteInferencePayload(input) {
  return {
    contract: 'predict_work_start',
    issue_key: (input.issueKey || '').trim() || null,
    title: (input.title || '').trim(),
    description: typeof input.description === 'string' ? input.description : '',
    task_type: input.taskType,
    priority: input.priority,
    project: input.project,
    prediction_at_utc: normalizeUtcIso(input.workStartUtc),
    assignee: (input.assignee || '').trim() || null,
  };
}

export async function predictWorkStartRemote(input, endpointUrl = '/api/predict') {
  const response = await fetch(endpointUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(input),
  });
  if (!response.ok) {
    throw new Error(`Inference API error: ${response.status}`);
  }
  return response.json();
}

export async function predictVerifiedRemote(task, resolvedAtUtc, endpointUrl = '/api/v1/predict_verified') {
  // Future integration point for verified post-resolution evaluation / batch audit.
  void endpointUrl;
  return reconcileTaskOutcome(task, resolvedAtUtc);
}
