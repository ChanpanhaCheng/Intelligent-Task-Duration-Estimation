import type {
  AssigneeSummary,
  DurationForecast,
  ProjectName,
  TaskPriority,
  TaskType,
  TrackedTask,
  WorkStartInput,
} from './estimator.js';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '');

export interface HealthResponse {
  status: string;
  csvRows: number;
  modelLoaded: boolean;
}

export interface SummaryResponse {
  totalTasks: number;
  inProgressCount: number;
  completedCount: number;
  canonicalMedianDays: number;
  canonicalP95Days: number;
  meanAbsErrorDays: number;
  medianAbsErrorDays: number;
  withinIntervalPct: number;
  taskTypes: TaskType[];
  priorities: TaskPriority[];
  projects: ProjectName[];
}

export interface TasksQueryParams {
  page?: number;
  pageSize?: number;
  status?: 'all' | 'in_progress' | 'completed' | 'tail_risk';
  search?: string;
  assignee?: string;
  taskType?: string;
  priority?: string;
}

export interface PaginatedTasksResponse {
  items: TrackedTask[];
  total: number;
  page: number;
  pageSize: number;
  counts?: {
    all: number;
    in_progress: number;
    completed: number;
    tail_risk: number;
  };
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail;
      }
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail);
  }

  return response.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health');
}

export function fetchSummary(): Promise<SummaryResponse> {
  return requestJson<SummaryResponse>('/summary');
}

export function fetchAssignees(): Promise<AssigneeSummary[]> {
  return requestJson<AssigneeSummary[]>('/assignees');
}

export function fetchAssigneeById(
  assigneeId: string,
  project?: ProjectName
): Promise<AssigneeSummary> {
  const params = new URLSearchParams();
  if (project) params.set('project', project);
  const qs = params.toString();
  return requestJson<AssigneeSummary>(
    `/assignees/${encodeURIComponent(assigneeId)}${qs ? `?${qs}` : ''}`
  );
}

export function predictTask(input: WorkStartInput): Promise<DurationForecast> {
  return requestJson<DurationForecast>('/predict', {
    method: 'POST',
    body: JSON.stringify({
      issueKey: input.issueKey || undefined,
      title: input.title,
      description: input.description,
      taskType: input.taskType,
      priority: input.priority,
      project: input.project,
      workStartUtc: input.workStartUtc,
      assignee: input.assignee || '',
      assigneeAverageDays: input.assigneeAverageDays,
      averageSource: input.averageSource,
      priorCompletedTasksUsed: input.priorCompletedTasksUsed,
    }),
  });
}

export function fetchTasks(params: TasksQueryParams = {}): Promise<PaginatedTasksResponse> {
  const qs = new URLSearchParams();
  if (params.page) qs.set('page', String(params.page));
  if (params.pageSize) qs.set('pageSize', String(params.pageSize));
  if (params.status) qs.set('status', params.status);
  if (params.search) qs.set('search', params.search);
  if (params.assignee) qs.set('assignee', params.assignee);
  if (params.taskType) qs.set('taskType', params.taskType);
  if (params.priority) qs.set('priority', params.priority);
  const query = qs.toString();
  return requestJson<PaginatedTasksResponse>(`/tasks${query ? `?${query}` : ''}`);
}

export function createTask(input: WorkStartInput): Promise<TrackedTask> {
  return requestJson<TrackedTask>('/tasks', {
    method: 'POST',
    body: JSON.stringify({
      issueKey: input.issueKey || undefined,
      title: input.title,
      description: input.description,
      taskType: input.taskType,
      priority: input.priority,
      project: input.project,
      workStartUtc: input.workStartUtc,
      assignee: input.assignee || '',
      assigneeAverageDays: input.assigneeAverageDays,
      averageSource: input.averageSource,
      priorCompletedTasksUsed: input.priorCompletedTasksUsed,
    }),
  });
}

export function completeTask(taskId: string, resolvedAtUtc?: string): Promise<TrackedTask> {
  return requestJson<TrackedTask>(`/tasks/${encodeURIComponent(taskId)}/complete`, {
    method: 'PATCH',
    body: JSON.stringify({ resolvedAtUtc: resolvedAtUtc ?? new Date().toISOString() }),
  });
}

export function reopenTask(taskId: string): Promise<TrackedTask> {
  return requestJson<TrackedTask>(`/tasks/${encodeURIComponent(taskId)}/reopen`, {
    method: 'PATCH',
  });
}

export function deleteTask(taskId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(`/tasks/${encodeURIComponent(taskId)}`, {
    method: 'DELETE',
  });
}
