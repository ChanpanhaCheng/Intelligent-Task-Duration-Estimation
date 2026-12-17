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
import { TopNav, type AppPage } from './components/TopNav';
import { KpiStrip } from './components/KpiStrip';
import { EstimatorForm } from './components/EstimatorForm';
import { ForecastCard } from './components/ForecastCard';
import {
  TaskHistoryTable,
  type TaskCounts,
  type TaskFilter,
} from './components/TaskHistoryTable';

const PAGE_SIZE = 25;

function pageFromHash(): AppPage {
  const page = window.location.hash.replace('#/', '') as AppPage;
  return ['overview', 'estimate', 'history', 'method'].includes(page) ? page : 'overview';
}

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
  const [activePage, setActivePage] = useState<AppPage>(() => pageFromHash());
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

  const navigate = (page: AppPage) => {
    setActivePage(page);
    window.history.pushState({}, '', `#/${page}`);
    window.scrollTo({ top: 0, behavior: 'instant' });
  };

  useEffect(() => {
    const onPopState = () => setActivePage(pageFromHash());
    window.addEventListener('popstate', onPopState);
    window.addEventListener('hashchange', onPopState);
    return () => {
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('hashchange', onPopState);
    };
  }, []);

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

  const openEstimate = () => navigate('estimate');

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
      <TopNav activePage={activePage} onNavigate={navigate} />

      <main key={activePage} className="page-enter flex-1 w-full max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col gap-6">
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

        {activePage === 'overview' && (
          <>
            <section className="rounded-2xl bg-slate-900 px-6 py-7 sm:px-8 sm:py-9 text-white flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
              <div className="max-w-2xl">
                <p className="text-xs font-semibold uppercase tracking-[0.18em] text-teal-300">Planning workspace</p>
                <h2 className="mt-2 text-2xl sm:text-3xl font-bold tracking-tight">Make the next task easier to schedule.</h2>
                <p className="mt-3 text-sm leading-6 text-slate-300">Use historical task data to create a duration estimate, understand the likely range, and track the outcome over time.</p>
              </div>
              <button type="button" onClick={openEstimate} className="shrink-0 rounded-lg bg-teal-400 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-teal-300">Create an estimate →</button>
            </section>
            <KpiStrip tasks={tasks} summary={summary} loading={loadingInitial} />
            <section className="space-y-3">
              <div className="flex items-end justify-between gap-4">
                <div><p className="text-xs font-semibold uppercase tracking-[0.16em] text-teal-700">Recent activity</p><h2 className="mt-1 text-xl font-bold text-slate-900">Tracked tasks</h2></div>
                <button type="button" onClick={() => navigate('history')} className="text-sm font-medium text-teal-700 hover:text-teal-900">View all history →</button>
              </div>
              <TaskHistoryTable tasks={tasks} total={totalTasks} page={page} pageSize={PAGE_SIZE} counts={taskCounts} activeFilter={activeFilter} searchQuery={searchQuery} loading={loadingTasks} selectedTaskId={selectedTaskId} onFilterChange={handleFilterChange} onSearchChange={setSearchQuery} onPageChange={setPage} onSelectTask={handleSelectTask} onMarkResolved={(id, resolvedIso) => void handleMarkResolved(id, resolvedIso)} onReopenTask={(id) => void handleReopenTask(id)} onDeleteTask={(id) => void handleDeleteTask(id)} onRefresh={() => void refreshAll()} />
            </section>
          </>
        )}

        {activePage === 'estimate' && (
          <>
            <PageIntro eyebrow="New estimate" title="Estimate a task before work begins" description="Describe the task using the information available at the start of work. The forecast combines historical patterns with your task details." />
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
              <div className="lg:col-span-5 flex flex-col"><EstimatorForm formValues={formValues} assignees={assignees} taskTypeOptions={summary?.taskTypes} priorityOptions={summary?.priorities} isSubmitting={isSubmitting} onChange={handleFormChange} onEstimate={() => void handleEstimate()} onLogTask={() => void handleLogTaskFromForm()} onClearForm={handleClearForm} validationError={validationError} statusMessage={statusMessage} /></div>
              <div className="lg:col-span-7 flex flex-col">
                <ForecastCard
                  showDetails={false}    // Here to Hide and Unhide Details:
                  forecast={activeForecast}
                  selectedTask={selectedTask}
                  storageAvailable={!apiError}
                  isUnsavedDraft={isUnsavedDraft}
                  onLogCurrentForecast={() => void handleLogCurrentDraft()}
                />
              </div>
            </div>
          </>
        )}

        {activePage === 'history' && (
          <>
            <PageIntro eyebrow="Task history" title="See estimates alongside outcomes" description="Search, filter, and update tracked tasks. Select a row to inspect its forecast and reconcile the actual completion time." />
            <TaskHistoryTable tasks={tasks} total={totalTasks} page={page} pageSize={PAGE_SIZE} counts={taskCounts} activeFilter={activeFilter} searchQuery={searchQuery} loading={loadingTasks} selectedTaskId={selectedTaskId} onFilterChange={handleFilterChange} onSearchChange={setSearchQuery} onPageChange={setPage} onSelectTask={handleSelectTask} onMarkResolved={(id, resolvedIso) => void handleMarkResolved(id, resolvedIso)} onReopenTask={(id) => void handleReopenTask(id)} onDeleteTask={(id) => void handleDeleteTask(id)} onRefresh={() => void refreshAll()} />
            {selectedTask && <ForecastCard forecast={selectedTask.forecast} selectedTask={selectedTask} storageAvailable={!apiError} isUnsavedDraft={false} onLogCurrentForecast={() => void handleLogCurrentDraft()} />}
          </>
        )}

        {activePage === 'method' && <MethodPage summary={summary} onNavigate={navigate} />}
      </main>
    </div>
  );
}

function PageIntro({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return <section className="max-w-3xl"><p className="text-xs font-semibold uppercase tracking-[0.16em] text-teal-700">{eyebrow}</p><h2 className="mt-1 text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">{title}</h2><p className="mt-2 text-sm leading-6 text-slate-600">{description}</p></section>;
}

function MethodPage({ summary, onNavigate }: { summary: SummaryResponse | null; onNavigate: (page: AppPage) => void }) {
  const cards = [
    ['1', 'Describe the work', 'Add the title, task type, priority, project, and any useful description available at the work-start moment.'],
    ['2', 'Review the forecast', 'The model returns an expected duration, an 80% likely range, and the factors that influenced the result.'],
    ['3', 'Track the outcome', 'Save the estimate, then mark the task done later so the forecast can be compared with the actual elapsed time.'],
  ];
  return <>
    <PageIntro eyebrow="How it works" title="A planning aid grounded in historical work" description="This demo estimates elapsed calendar days from recorded work start to resolution. It is designed to support team conversations, not replace judgment." />
    <div className="stagger-cards grid gap-4 md:grid-cols-3">{cards.map(([number, title, text]) => <article key={number} className="rounded-xl border border-slate-200 bg-white p-5"><span className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-teal-50 text-sm font-bold text-teal-700">{number}</span><h3 className="mt-4 font-semibold text-slate-900">{title}</h3><p className="mt-2 text-sm leading-6 text-slate-600">{text}</p></article>)}</div>
    <div className="grid gap-6 lg:grid-cols-2"><section className="rounded-xl border border-slate-200 bg-white p-6"><h3 className="font-semibold text-slate-900">What powers the estimate?</h3><dl className="mt-4 divide-y divide-slate-100 text-sm"><div className="flex justify-between gap-4 py-3"><dt className="text-slate-500">Historical records</dt><dd className="font-medium text-slate-900">{summary?.totalTasks?.toLocaleString() ?? '—'} tracked tasks</dd></div><div className="flex justify-between gap-4 py-3"><dt className="text-slate-500">Prediction target</dt><dd className="font-medium text-slate-900">Elapsed calendar days</dd></div><div className="flex justify-between gap-4 py-3"><dt className="text-slate-500">Uncertainty</dt><dd className="font-medium text-slate-900">80% likely range</dd></div></dl></section><section className="rounded-xl border border-teal-100 bg-teal-50/60 p-6"><h3 className="font-semibold text-teal-950">Good to know</h3><p className="mt-3 text-sm leading-6 text-teal-900/80">New or unusual tasks can be harder to estimate. Use the range for planning buffers, and use completed tasks to improve the team’s intuition over time.</p><button type="button" onClick={() => onNavigate('estimate')} className="mt-5 rounded-lg bg-teal-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-teal-800">Try an estimate →</button></section></div>
  </>;
}
