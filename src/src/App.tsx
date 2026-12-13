import { useMemo, useState } from 'react';
import {
  estimateWorkStartDuration,
  formatDuration,
  formatDurationRange,
  reconcileTaskOutcome,
  type DurationForecast,
  type TrackedTask,
  type WorkStartInput,
} from './estimator.js';
import { loadTrackedTasks, resetDemoTasks, saveTrackedTasks } from './storage';
import { TopNav } from './components/TopNav';
import { KpiStrip } from './components/KpiStrip';
import { EstimatorForm } from './components/EstimatorForm';
import { ForecastCard } from './components/ForecastCard';
import { TaskHistoryTable } from './components/TaskHistoryTable';

function createInitialFormValues(): WorkStartInput {
  return {
    issueKey: '',
    title: '',
    description: '',
    taskType: 'Bug',
    priority: 'Normal',
    project: 'Oak',
    workStartUtc: new Date().toISOString(),
    assignee: '',
  };
}

export default function App() {
  const initialStorage = useMemo(() => loadTrackedTasks(), []);

  const [tasks, setTasks] = useState<TrackedTask[]>(initialStorage.tasks);
  const [storageAvailable, setStorageAvailable] = useState<boolean>(initialStorage.available);

  const [formValues, setFormValues] = useState<WorkStartInput>(() => createInitialFormValues());
  const [validationError, setValidationError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Active forecast view can either point to a logged task (selectedTaskId) or a fresh draft forecast
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(
    initialStorage.tasks[0]?.id ?? null
  );
  const [draftForecast, setDraftForecast] = useState<DurationForecast | null>(null);

  const selectedTask = useMemo(
    () => (selectedTaskId ? tasks.find((t) => t.id === selectedTaskId) ?? null : null),
    [tasks, selectedTaskId]
  );

  const activeForecast: DurationForecast | null = draftForecast ?? selectedTask?.forecast ?? null;
  const isUnsavedDraft = draftForecast !== null;

  const persistTasks = (nextTasks: TrackedTask[]) => {
    setTasks(nextTasks);
    const status = saveTrackedTasks(nextTasks);
    setStorageAvailable(status.available);
  };

  const handleFormChange = (next: WorkStartInput) => {
    setFormValues(next);
    if (validationError && next.title.trim().length > 0) {
      setValidationError(null);
    }
    if (statusMessage) {
      setStatusMessage(null);
    }
  };

  const handleEstimate = () => {
    if (formValues.title.trim().length === 0) {
      setValidationError('Please enter a task title to calculate an estimate.');
      return;
    }
    setValidationError(null);
    const evaluated = estimateWorkStartDuration(formValues);
    setDraftForecast(evaluated);
    setSelectedTaskId(null);
    setStatusMessage(
      `Estimated ${evaluated.issueKey}: ${formatDuration(evaluated.estimatedDays)} (likely range: ${formatDurationRange(evaluated.interval80.lowerDays, evaluated.interval80.upperDays)}).`
    );
  };

  const commitForecastToLog = (evaluated: DurationForecast) => {
    const newTask: TrackedTask = {
      id: `task-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      issueKey: evaluated.issueKey,
      title: evaluated.title,
      description: evaluated.description,
      taskType: evaluated.taskType,
      priority: evaluated.priority,
      project: evaluated.project,
      workStartUtc: evaluated.predictionAtUtc,
      assignee: evaluated.assignee,
      forecast: evaluated,
      status: 'in_progress',
      createdAtUtc: new Date().toISOString(),
    };

    const nextTasks = [newTask, ...tasks];
    persistTasks(nextTasks);
    setDraftForecast(null);
    setSelectedTaskId(newTask.id);
    setStatusMessage(
      `Saved ${newTask.issueKey} (${formatDuration(evaluated.estimatedDays)}) to your tracked tasks.`
    );
  };

  const handleLogTaskFromForm = () => {
    if (formValues.title.trim().length === 0) {
      setValidationError('Please enter a task title before saving.');
      return;
    }
    setValidationError(null);
    const evaluated = estimateWorkStartDuration(formValues);
    commitForecastToLog(evaluated);
    setFormValues(createInitialFormValues());
  };

  const handleLogCurrentDraft = () => {
    if (!draftForecast) return;
    commitForecastToLog(draftForecast);
    setFormValues(createInitialFormValues());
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

  const handleMarkResolved = (taskId: string, resolvedAtUtc: string) => {
    const nextTasks = tasks.map((task) =>
      task.id === taskId ? reconcileTaskOutcome(task, resolvedAtUtc) : task
    );
    persistTasks(nextTasks);
  };

  const handleReopenTask = (taskId: string) => {
    const nextTasks = tasks.map((task): TrackedTask => {
      if (task.id !== taskId) return task;
      return {
        id: task.id,
        issueKey: task.issueKey,
        title: task.title,
        description: task.description,
        taskType: task.taskType,
        priority: task.priority,
        project: task.project,
        workStartUtc: task.workStartUtc,
        assignee: task.assignee,
        forecast: task.forecast,
        status: 'in_progress',
        createdAtUtc: task.createdAtUtc,
      };
    });
    persistTasks(nextTasks);
  };

  const handleDeleteTask = (taskId: string) => {
    const nextTasks = tasks.filter((t) => t.id !== taskId);
    persistTasks(nextTasks);
    if (selectedTaskId === taskId) {
      setSelectedTaskId(nextTasks[0]?.id ?? null);
    }
  };

  const handleResetDemoData = () => {
    const { tasks: seeded, status } = resetDemoTasks();
    setTasks(seeded);
    setStorageAvailable(status.available);
    setDraftForecast(null);
    setSelectedTaskId(seeded[0]?.id ?? null);
    setStatusMessage('Restored 5 sample tasks.');
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col">
      <TopNav />

      <main className="flex-1 w-full max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col gap-6">
        {/* Top Overview KPI Strip */}
        <KpiStrip tasks={tasks} />

        {/* Responsive 2-Column Workspace */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <div className="lg:col-span-5 flex flex-col">
            <EstimatorForm
              formValues={formValues}
              onChange={handleFormChange}
              onEstimate={handleEstimate}
              onLogTask={handleLogTaskFromForm}
              onClearForm={handleClearForm}
              validationError={validationError}
              statusMessage={statusMessage}
            />
          </div>

          <div className="lg:col-span-7 flex flex-col">
            <ForecastCard
              forecast={activeForecast}
              selectedTask={selectedTask}
              storageAvailable={storageAvailable}
              isUnsavedDraft={isUnsavedDraft}
              onLogCurrentForecast={handleLogCurrentDraft}
            />
          </div>
        </div>

        {/* Bottom Filterable Task History & Outcome Reconciliation Table */}
        <TaskHistoryTable
          tasks={tasks}
          selectedTaskId={selectedTaskId}
          onSelectTask={handleSelectTask}
          onMarkResolved={handleMarkResolved}
          onReopenTask={handleReopenTask}
          onDeleteTask={handleDeleteTask}
          onResetDemoData={handleResetDemoData}
        />
      </main>
    </div>
  );
}
