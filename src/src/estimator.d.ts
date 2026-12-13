export type TaskType =
  | 'Task'
  | 'Bug'
  | 'Improvement'
  | 'New Feature'
  | 'Sub-task'
  | 'Maintenance';

export type TaskPriority = 'Normal' | 'Major' | 'Minor' | 'Critical' | 'Blocker';

export type ProjectName = 'Oak' | 'Sling' | 'Struts' | 'OFBiz' | 'MyFaces' | 'Tapestry';

export interface WorkStartInput {
  issueKey?: string;
  title: string;
  description: string;
  taskType: TaskType;
  priority: TaskPriority;
  project: ProjectName;
  workStartUtc: string;
  assignee?: string;
}

export interface FeatureContribution {
  label: string;
  detail: string;
  logDelta: number;
}

export interface TailRiskAssessment {
  level: 'nominal' | 'elevated' | 'high';
  isOver7Days: boolean;
  isOver20Days: boolean;
  label: string;
  shortLabel: string;
  note: string;
}

export interface DurationForecast {
  issueKey: string;
  title: string;
  description: string;
  isTitleOnly: boolean;
  taskType: TaskType;
  priority: TaskPriority;
  project: ProjectName;
  assignee: string;
  predictionAtUtc: string;
  estimatedDays: number;
  targetCompletionUtc: string;
  baselineMedianDays: number;
  deltaVsMedianDays: number;
  ratioVsMedian: number;
  interval80: {
    lowerDays: number;
    upperDays: number;
  };
  tailRisk: TailRiskAssessment;
  activeFeatures: string;
  featureContributions: FeatureContribution[];
  modelMetadata: {
    mode: string;
    reference: string;
    challenger: string;
    version: string;
  };
}

export interface TrackedTask {
  id: string;
  issueKey: string;
  title: string;
  description: string;
  taskType: TaskType;
  priority: TaskPriority;
  project: ProjectName;
  workStartUtc: string;
  assignee: string;
  forecast: DurationForecast;
  status: 'in_progress' | 'completed';
  createdAtUtc: string;
  resolvedAtUtc?: string;
  actualDays?: number;
  signedErrorDays?: number;
  absErrorDays?: number;
}

export const MS_PER_DAY: number;

export const RESEARCH_BENCHMARKS: Readonly<{
  canonicalMedianDays: number;
  canonicalP95Days: number;
  challengerName: string;
  referenceName: string;
  challengerValMaeDays: number;
  challengerSubsetGainPct: number;
  canonicalCohortCount: number;
  verifiedJiraCohortCount: number;
  modelVersion: string;
}>;

export const TASK_TYPES: TaskType[];
export const PRIORITIES: TaskPriority[];
export const PROJECTS: ProjectName[];
export const PROJECT_KEY_PREFIX: Readonly<Record<ProjectName, string>>;

export function normalizeUtcIso(input?: string): string;
export function computeElapsedUtcDays(startedAtUtc: string, resolvedAtUtc: string): number;
export function addUtcDays(startedAtUtc: string, days: number): string;
export interface DurationFormatOptions {
  short?: boolean;
  decimalsForDays?: number;
}

export interface FormattedDurationParts {
  value: string;
  unit: string;
  isHours: boolean;
  full: string;
}

export function formatUtcTimestamp(isoString: string, includeUtcSuffix?: boolean): string;
export function formatUtcTimestampAmPm(isoString: string): string;
export function formatUtcDateShort(isoString: string): string;
export function formatDurationParts(
  days: number,
  options?: DurationFormatOptions
): FormattedDurationParts;
export function formatDuration(days: number, options?: DurationFormatOptions): string;
export function formatDurationRange(lowerDays: number, upperDays: number): string;
export function toUtcDatetimeLocalValue(isoString: string): string;
export function fromUtcDatetimeLocalValue(value: string): string;
export function generateIssueKey(project: ProjectName, title: string, workStartUtc: string): string;
export function estimateWorkStartDuration(input: WorkStartInput): DurationForecast;
export function reconcileTaskOutcome(task: TrackedTask, resolvedAtUtc: string): TrackedTask;
export function createSeedTasks(referenceNowMs?: number): TrackedTask[];
export function buildRemoteInferencePayload(input: WorkStartInput): Record<string, unknown>;
export function predictWorkStartRemote(
  input: WorkStartInput,
  endpointUrl?: string
): Promise<DurationForecast>;
export function predictVerifiedRemote(
  task: TrackedTask,
  resolvedAtUtc: string,
  endpointUrl?: string
): Promise<TrackedTask>;
