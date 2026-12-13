import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  formatDuration,
  formatDurationRange,
  type AssigneeSummary,
  type DurationForecast,
  type TrackedTask,
  type WorkStartInput,
} from './estimator.js';
import {
  completeTask,
  createTask,
  deleteTask,
  fetchAssignees,
  fetchSummary,
  fetchTasks,
  predictTask,
  reopenTask,
  type SummaryResponse,
} from './api';
import { TopNav } from './components/TopNav';
import { KpiStrip } from './components/KpiStrip';
import { EstimatorForm } from './components/EstimatorForm';
import { ForecastCard } from './components/ForecastCard';
import {
  TaskHistoryTable,
  type TaskCounts,
  type TaskFilter,
} from './components/TaskHistoryTable';

const PAGE_SIZE = 25;

function createInitialFormValues(): WorkStartInput {
  return {
    issueKey: '',
    title: '',
    description: '',
    taskType: 'Bug Fix',
    priority: 'Normal',
    project: 'Oak',
    workStartUtc: new Date().toISOString(),
    assignee: '',
  };
}

export default function App() {
  const [summary, setSummary] = useState<SummaryResponse | null>(null);
  const [assignees, setAssignees] = useState<AssigneeSummary[]>([]);
  const [tasks, setTasks] = useState<TrackedTask[]>([]);
  const [totalTasks, setTotalTasks] = useState<number>(0);
  const [taskCounts, setTaskCounts] = useState<TaskCounts>({
    all: 0,
    in_progress: 0,
    completed: 0,
    tail_risk: 0,
  });

  const [page, setPage] = useState<number>(1);
  const [activeFilter, setActiveFilter] = useState<TaskFilter>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [debouncedSearch, setDebouncedSearch] = useState<string>('');

  const [loadingInitial, setLoadingInitial] = useState<boolean>(true);
  const [loadingTasks, setLoadingTasks] = useState<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);

  const [formValues, setFormValues] = useState<WorkStartInput>(() => createInitialFormValues());
  const [validationError, setValidationError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [draftForecast, setDraftForecast] = useState<DurationForecast | null>(null);

  // Debounce search input to avoid flooding /api/tasks while typing
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedSearch(searchQuery);
      setPage(1);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [searchQuery]);

  const loadSummaryAndAssignees = useCallback(async () => {
    try {
      const [summaryData, assigneesData] = await Promise.all([
        fetchSummary(),
        fetchAssignees(),
      ]);
      setSummary(summaryData);
      setAssignees(assigneesData);
      setApiError(null);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Unable to reach the backend API on port 8000.';
      setApiError(message);
    } finally {
      setLoadingInitial(false);
    }
  }, []);

  const loadTasksPage = useCallback(
    async (targetPage: number, filter: TaskFilter, search: string) => {
      setLoadingTasks(true);
      try {
        const res = await fetchTasks({
          page: targetPage,
          pageSize: PAGE_SIZE,
          status: filter,
          search,
        });
        setTasks(res.items);
        setTotalTasks(res.total);
        if (res.counts) {
          setTaskCounts(res.counts);
        }
        setApiError(null);
        setSelectedTaskId((prev) => {
          if (prev && res.items.some((t) => t.id === prev)) return prev;
          return res.items[0]?.id ?? null;
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : 'Unable to load tasks from the backend API.';
        setApiError(message);
      } finally {
        setLoadingTasks(false);
      }
    },
    []
  );

  useEffect(() => {
    void loadSummaryAndAssignees();
  }, [loadSummaryAndAssignees]);

  useEffect(() => {
    void loadTasksPage(page, activeFilter, debouncedSearch);
  }, [page, activeFilter, debouncedSearch, loadTasksPage]);

  const selectedTask = useMemo(
    () => (selectedTaskId ? tasks.find((t) => t.id === selectedTaskId) ?? null : null),
    [tasks, selectedTaskId]
  );

  const activeForecast: DurationForecast | null = draftForecast ?? selectedTask?.forecast ?? null;
  const isUnsavedDraft = draftForecast !== null;

  const refreshAll = useCallback(async () => {
    await Promise.all([
      loadSummaryAndAssignees(),
      loadTasksPage(page, activeFilter, debouncedSearch),
    ]);
  }, [loadSummaryAndAssignees, loadTasksPage, page, activeFilter, debouncedSearch]);

  const handleFormChange = (next: WorkStartInput) => {
    setFormValues(next);
    if (validationError && next.title.trim().length > 0) {
      setValidationError(null);
    }
    if (statusMessage) {
      setStatusMessage(null);
    }
  };

  const handleEstimate = async () => {
    if (formValues.title.trim().length === 0) {
      setValidationError('Please enter a task title to calculate an estimate.');
      return;
    }
    setValidationError(null);
    setIsSubmitting(true);
    try {
      const evaluated = await predictTask(formValues);
      setDraftForecast(evaluated);
      setSelectedTaskId(null);
      setApiError(null);
      setStatusMessage(
        `Estimated ${evaluated.issueKey}: ${formatDuration(evaluated.estimatedDays)} (likely range: ${formatDurationRange(evaluated.interval80.lowerDays, evaluated.interval80.upperDays)}).`
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Prediction request failed.';
      setApiError(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleLogTaskFromForm = async () => {
    if (formValues.title.trim().length === 0) {
      setValidationError('Please enter a task title before saving.');
      return;
    }
    setValidationError(null);
    setIsSubmitting(true);
    try {
      const saved = await createTask(formValues);
      setDraftForecast(null);
      setSelectedTaskId(saved.id);
      setFormValues(createInitialFormValues());
      setPage(1);
      setActiveFilter('all');
      setStatusMessage(
        `Saved ${saved.issueKey} (${formatDuration(saved.forecast.estimatedDays)}) to tracked tasks.`
      );
      await Promise.all([
        loadSummaryAndAssignees(),
        loadTasksPage(1, 'all', debouncedSearch),
      ]);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to save task.';
      setApiError(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleLogCurrentDraft = async () => {
    if (!draftForecast) return;
    setIsSubmitting(true);
    try {
      const saved = await createTask({
        issueKey: draftForecast.issueKey,
        title: draftForecast.title,
        description: draftForecast.description,
        taskType: draftForecast.taskType,
        priority: draftForecast.priority,
        project: draftForecast.project,
        workStartUtc: draftForecast.predictionAtUtc,
        assignee: draftForecast.assignee,
      });
      setDraftForecast(null);
      setSelectedTaskId(saved.id);
      setFormValues(createInitialFormValues());
      setPage(1);
      setActiveFilter('all');
      setStatusMessage(
        `Saved ${saved.issueKey} (${formatDuration(saved.forecast.estimatedDays)}) to tracked tasks.`
      );
      await Promise.all([
        loadSummaryAndAssignees(),
        loadTasksPage(1, 'all', debouncedSearch),
      ]);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to save draft task.';
      setApiError(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleClearForm = () => {
    setFormValues(createInitialFormValues());
    setValidationError(null);
    setStatusMessage(null);
  };

  const handleSelectTask = (task: TrackedTask) => {
    setDraftForecast(null);
    setSelectedTaskId(task.id);
  };

  const handleMarkResolved = async (taskId: string, resolvedAtUtc: string) => {
    try {
      const updated = await completeTask(taskId, resolvedAtUtc);
      setTasks((prev) => prev.map((t) => (t.id === taskId ? updated : t)));
      await loadSummaryAndAssignees();
      await loadTasksPage(page, activeFilter, debouncedSearch);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to mark task as done.';
      setApiError(message);
    }
  };

  const handleReopenTask = async (taskId: string) => {
    try {
      const updated = await reopenTask(taskId);
      setTasks((prev) => prev.map((t) => (t.id === taskId ? updated : t)));
      await loadSummaryAndAssignees();
      await loadTasksPage(page, activeFilter, debouncedSearch);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to reopen task.';
      setApiError(message);
    }
  };

  const handleDeleteTask = async (taskId: string) => {
    try {
      await deleteTask(taskId);
      await refreshAll();
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to delete task.';
      setApiError(message);
    }
  };

  const handleFilterChange = (nextFilter: TaskFilter) => {
    setActiveFilter(nextFilter);
    setPage(1);
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col">
      <TopNav />

      <main className="flex-1 w-full max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col gap-6">
        {apiError && (
          <div
            role="alert"
            className="px-4 py-3 rounded-lg bg-amber-50 border border-amber-200 text-xs text-amber-900 flex items-center justify-between gap-4"
          >
            <span>
              <strong>Backend API notice:</strong> {apiError}. Make sure FastAPI is running (
              <code className="font-mono">uvicorn api.main:app --reload --port 8000</code>).
            </span>
            <button
              type="button"
              onClick={() => void refreshAll()}
              className="px-3 py-1 rounded-md bg-amber-100 hover:bg-amber-200 text-amber-950 font-medium whitespace-nowrap"
            >
              Retry
            </button>
          </div>
        )}

        {/* Top Overview KPI Strip */}
        <KpiStrip tasks={tasks} summary={summary} loading={loadingInitial} />

        {/* Responsive 2-Column Workspace */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <div className="lg:col-span-5 flex flex-col">
            <EstimatorForm
              formValues={formValues}
              assignees={assignees}
              taskTypeOptions={summary?.taskTypes}
              priorityOptions={summary?.priorities}
              isSubmitting={isSubmitting}
              onChange={handleFormChange}
              onEstimate={() => void handleEstimate()}
              onLogTask={() => void handleLogTaskFromForm()}
              onClearForm={handleClearForm}
              validationError={validationError}
              statusMessage={statusMessage}
            />
          </div>

          <div className="lg:col-span-7 flex flex-col">
            <ForecastCard
              forecast={activeForecast}
              selectedTask={selectedTask}
              storageAvailable={!apiError}
              isUnsavedDraft={isUnsavedDraft}
              onLogCurrentForecast={() => void handleLogCurrentDraft()}
            />
          </div>
        </div>

        {/* Bottom Paginated & Filterable Task History Table */}
        <TaskHistoryTable
          tasks={tasks}
          total={totalTasks}
          page={page}
          pageSize={PAGE_SIZE}
          counts={taskCounts}
          activeFilter={activeFilter}
          searchQuery={searchQuery}
          loading={loadingTasks}
          selectedTaskId={selectedTaskId}
          onFilterChange={handleFilterChange}
          onSearchChange={setSearchQuery}
          onPageChange={setPage}
          onSelectTask={handleSelectTask}
          onMarkResolved={(id, resolvedIso) => void handleMarkResolved(id, resolvedIso)}
          onReopenTask={(id) => void handleReopenTask(id)}
          onDeleteTask={(id) => void handleDeleteTask(id)}
          onRefresh={() => void refreshAll()}
        />
      </main>
    </div>
  );
}
