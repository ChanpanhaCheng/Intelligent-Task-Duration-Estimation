import React, { useMemo } from 'react';
import { PlusCircle, RotateCcw, Calculator } from 'lucide-react';
import {
  PRIORITIES,
  PROJECTS,
  TASK_TYPES,
  formatDuration,
  formatUtcDateShort,
  formatUtcTimestampAmPm,
  fromUtcDatetimeLocalValue,
  type AssigneeSummary,
  type ProjectName,
  type TaskPriority,
  type TaskType,
  type WorkStartInput,
} from '../estimator.js';

const HALF_HOUR_OPTIONS: { value: string; label: string }[] = Array.from(
  { length: 48 },
  (_, index) => {
    const hour24 = Math.floor(index / 2);
    const minutes = index % 2 === 0 ? '00' : '30';
    const value = `${String(hour24).padStart(2, '0')}:${minutes}`;
    const period = hour24 < 12 ? 'AM' : 'PM';
    const hour12 = hour24 % 12 === 0 ? 12 : hour24 % 12;
    return { value, label: `${hour12}:${minutes} ${period}` };
  }
);

function getNearestHalfHourUtc(isoString: string): string {
  const d = new Date(isoString);
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const mm = d.getUTCMinutes() < 30 ? '00' : '30';
  return `${hh}:${mm}`;
}

interface EstimatorFormProps {
  formValues: WorkStartInput;
  assignees: AssigneeSummary[];
  taskTypeOptions?: TaskType[];
  priorityOptions?: TaskPriority[];
  projectOptions?: ProjectName[];
  isSaving: boolean;
  isSubmitting?: boolean;
  onChange: (next: WorkStartInput) => void;
  onEstimate: () => void;
  onLogTask: () => void;
  onClearForm: () => void;
  validationError: string | null;
  statusMessage: string | null;
}

export function EstimatorForm({
  formValues,
  assignees,
  taskTypeOptions,
  priorityOptions,
  projectOptions,
  isSaving,
  isSubmitting = false,
  onChange,
  onEstimate,
  onLogTask,
  onClearForm,
  validationError,
  statusMessage,
}: EstimatorFormProps) {
  const updateField = <K extends keyof WorkStartInput>(key: K, value: WorkStartInput[K]) => {
    onChange({ ...formValues, [key]: value });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onEstimate();
  };

  const customDateValue = formatUtcDateShort(formValues.workStartUtc);
  const customTimeValue = getNearestHalfHourUtc(formValues.workStartUtc);

  const availableTaskTypes =
    taskTypeOptions && taskTypeOptions.length > 0 ? taskTypeOptions : TASK_TYPES;
  const availablePriorities =
    priorityOptions && priorityOptions.length > 0 ? priorityOptions : PRIORITIES;
  const projects = projectOptions?.length ? projectOptions : PROJECTS;

  const matchedAssignee = useMemo(() => {
    const raw = (formValues.assignee || '').trim().toUpperCase();
    if (!raw) return null;
    return assignees.find((a) => a.assigneeId.toUpperCase() === raw) ?? null;
  }, [assignees, formValues.assignee]);

  return (
    <section
      aria-labelledby="estimator-form-heading"
      className="bg-white border border-slate-200 rounded-xl flex flex-col h-full"
    >
      {/* Card Header */}
      <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
        <div>
          <h2 id="estimator-form-heading" className="text-base font-semibold text-slate-900">
            Estimate a New Task
          </h2>
        </div>
        <button
          type="button"
          onClick={onClearForm}
          disabled={isSaving}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-teal-800 px-2.5 py-1.5 rounded-md hover:bg-teal-50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 whitespace-nowrap shrink-0"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
          Clear
        </button>
      </div>

      {/* Form Body */}
      <form onSubmit={handleSubmit} className="p-6 flex-1 flex flex-col gap-4" noValidate inert={isSaving}>
        {/* Task Title (Required) */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label htmlFor="task-title" className="block text-xs font-medium text-slate-700">
              Task Title <span className="text-teal-700">*</span>
            </label>
          </div>
          <input
            id="task-title"
            type="text"
            required
            value={formValues.title}
            onChange={(e) => updateField('title', e.target.value)}
            placeholder="e.g., Fix checkout timeout when multiple users submit at once"
            aria-invalid={validationError ? 'true' : 'false'}
            aria-describedby={validationError ? 'title-error' : undefined}
            className={`w-full h-10 px-3 rounded-lg border bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 transition-colors ${
              validationError
                ? 'border-amber-500 focus:border-amber-600 focus:ring-amber-500/20'
                : 'border-slate-200 focus:border-teal-600 focus:ring-teal-600/20'
            }`}
          />
          {validationError && (
            <p id="title-error" role="alert" className="mt-1.5 text-xs text-amber-800 font-medium">
              {validationError}
            </p>
          )}
        </div>

        {/* Description (Optional) */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label htmlFor="task-description" className="block text-xs font-medium text-slate-700">
              Description <span className="text-slate-400 font-normal">(Optional)</span>
            </label>
          </div>
          <textarea
            id="task-description"
            rows={3}
            value={formValues.description}
            onChange={(e) => updateField('description', e.target.value)}
            placeholder="Leave blank if you only have a title, or add helpful details about the scope..."
            className="w-full px-3 py-2.5 rounded-lg border border-slate-200 bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors resize-y"
          />
          <p className="mt-1.5 text-xs text-slate-500">
            Optional — a title alone is enough to get an estimate.
          </p>
        </div>

        {/* Task Type & Priority */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="task-type" className="block text-xs font-medium text-slate-700 mb-1.5">
              Task Type
            </label>
            <select
              id="task-type"
              value={formValues.taskType}
              onChange={(e) => updateField('taskType', e.target.value as TaskType)}
              className="w-full h-10 px-3 rounded-lg border border-slate-200 bg-white text-sm text-slate-900 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors"
            >
              {availableTaskTypes.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="task-priority" className="block text-xs font-medium text-slate-700 mb-1.5">
              Priority
            </label>
            <select
              id="task-priority"
              value={formValues.priority}
              onChange={(e) => updateField('priority', e.target.value as TaskPriority)}
              className="w-full h-10 px-3 rounded-lg border border-slate-200 bg-white text-sm text-slate-900 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors"
            >
              {availablePriorities.map((priority) => (
                <option key={priority} value={priority}>
                  {priority}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Start Date & Time Dropdown (AM / PM) */}
        <div>
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="block text-xs font-medium text-slate-700">
              Start Date &amp; Time <span className="text-slate-400 font-normal">(AM / PM)</span>
            </span>
            <span className="text-[11px] font-mono tabular-nums text-teal-800">
              {formatUtcTimestampAmPm(formValues.workStartUtc)}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="work-start-date" className="sr-only">
                Start Date
              </label>
              <input
                id="work-start-date"
                type="date"
                value={customDateValue}
                onChange={(e) => {
                  if (e.target.value) {
                    updateField(
                      'workStartUtc',
                      fromUtcDatetimeLocalValue(`${e.target.value}T${customTimeValue}`)
                    );
                  }
                }}
                className="w-full h-10 px-3 rounded-lg border border-slate-200 bg-white text-sm font-mono tabular-nums text-slate-900 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors"
              />
            </div>

            <div>
              <label htmlFor="work-start-time" className="sr-only">
                Start Time (AM / PM)
              </label>
              <select
                id="work-start-time"
                value={customTimeValue}
                onChange={(e) => {
                  updateField(
                    'workStartUtc',
                    fromUtcDatetimeLocalValue(`${customDateValue}T${e.target.value}`)
                  );
                }}
                className="w-full h-10 px-3 rounded-lg border border-slate-200 bg-white text-sm font-mono tabular-nums text-slate-900 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors"
              >
                {HALF_HOUR_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="task-project" className="block text-xs font-medium text-slate-700 mb-1.5">
              Project
            </label>
            <select
              id="task-project"
              value={formValues.project}
              onChange={(e) => updateField('project', e.target.value as ProjectName)}
              className="w-full h-10 px-3 rounded-lg border border-slate-200 bg-white text-sm text-slate-900 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors"
            >
              {projects.map(project => <option key={project} value={project}>{project}</option>)}
            </select>
          </div>
          {/* Assignee (with autocomplete from dataset CSV) */}
          <div>
            <label htmlFor="assignee" className="block text-xs font-medium text-slate-700 mb-1.5">
              Assignee
            </label>
            <input
              id="assignee"
              type="text"
              list="assignee-options"
              value={formValues.assignee ?? ''}
              onChange={(e) => updateField('assignee', e.target.value)}
              placeholder="e.g., A0044 or G0001"
              className="w-full h-10 px-3 rounded-lg border border-slate-200 bg-white text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20 transition-colors"
            />
            <datalist id="assignee-options">
              {assignees.map((item) => (
                <option key={item.assigneeId} value={item.assigneeId}>
                  {item.assigneeId} — {formatDuration(item.assigneeAverageDays, { short: true })} avg (
                  {item.priorCompletedTasksUsed} prior tasks)
                </option>
              ))}
            </datalist>
            {matchedAssignee && (
              <p className="mt-1.5 text-xs text-teal-800 tabular-nums">
                History: {formatDuration(matchedAssignee.assigneeAverageDays, { short: true })} avg ·{' '}
                {matchedAssignee.priorCompletedTasksUsed} prior tasks (
                {matchedAssignee.averageSource === 'assignee' ? 'assignee history' : 'project fallback'})
              </p>
            )}
          </div>
        </div>

        {/* Inline confirmation notice */}
        {statusMessage && (
          <div
            role="status"
            aria-live="polite"
            className="px-3.5 py-2 rounded-lg bg-teal-50 border border-teal-200/80 text-xs font-medium text-teal-900"
          >
            {statusMessage}
          </div>
        )}

        {/* Action Buttons */}
        <div className="mt-auto pt-2 flex flex-col gap-2.5">
          <button
            type="submit"
            disabled={isSubmitting}
            className="w-full h-11 px-4 rounded-lg bg-teal-600 hover:bg-teal-800 active:bg-teal-900 disabled:opacity-60 text-white text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 focus-visible:ring-offset-2 whitespace-nowrap"
          >
            <Calculator className="w-4 h-4" aria-hidden="true" />
            {isSubmitting && !isSaving ? 'Calculating...' : 'Estimate Time Needed'}
          </button>

          <button
            type="button"
            disabled={isSubmitting}
            onClick={onLogTask}
            className="w-full h-10 px-4 rounded-lg bg-white hover:bg-teal-50 disabled:opacity-60 text-teal-800 border border-teal-600/40 hover:border-teal-600 text-sm font-medium inline-flex items-center justify-center gap-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 focus-visible:ring-offset-2 whitespace-nowrap"
          >
            <PlusCircle className="w-4 h-4" aria-hidden="true" />
            {isSaving ? 'Saving...' : 'Save & Track Task'}
          </button>
        </div>
      </form>
    </section>
  );
}
