import { useRef, useState } from 'react';
import { createTask, predictTask } from '../api';
import {
  formatDuration,
  formatDurationRange,
  type DurationForecast,
  type TrackedTask,
  type WorkStartInput,
} from '../estimator.js';

function initialValues(): WorkStartInput {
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

export function useForecast(onSaved: (task: TrackedTask) => void) {
  const [formValues, setFormValues] = useState(initialValues);
  const [forecast, setForecast] = useState<DurationForecast | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<'estimate' | 'save' | null>(null);
  // An edit or Clear invalidates even a prediction that hasn't returned yet.
  const revision = useRef(0);

  function change(next: WorkStartInput) {
    revision.current++;
    setFormValues(next);
    setForecast(null);
    setStatusMessage(null);
    setValidationError(null);
    setError(null);
    if (pending === 'estimate') setPending(null);
  }

  async function submit(action: 'estimate' | 'save') {
    if (pending) return;
    if (!formValues.title.trim()) {
      setValidationError(action === 'estimate'
        ? 'Please enter a task title to calculate an estimate.'
        : 'Please enter a task title before saving.');
      return;
    }

    const request = ++revision.current;
    setPending(action);
    setError(null);
    setStatusMessage(null);
    try {
      if (action === 'estimate') {
        const result = await predictTask(formValues);
        if (request !== revision.current) return;
        setForecast(result);
        const range = formatDurationRange(result.interval80.lowerDays, result.interval80.upperDays);
        setStatusMessage(`Estimated ${result.issueKey}: ${formatDuration(result.estimatedDays)} (likely range: ${range}).`);
      } else {
        const saved = await createTask({ ...formValues, issueKey: forecast?.issueKey ?? formValues.issueKey });
        onSaved(saved);
        if (request !== revision.current) return;
        setForecast(null);
        setFormValues(initialValues());
        setStatusMessage(`Saved ${saved.issueKey} (${formatDuration(saved.forecast.estimatedDays)}) to tracked tasks.`);
      }
    } catch (err) {
      if (request !== revision.current) return;
      const message = action === 'estimate' ? 'Could not estimate task' : 'Could not save task';
      setError(err instanceof Error ? `${message}: ${err.message}` : message);
    } finally {
      if (request === revision.current || action === 'save') setPending(null);
    }
  }

  return {
    forecast,
    error,
    formProps: {
      formValues,
      validationError,
      statusMessage,
      isSubmitting: pending !== null,
      isSaving: pending === 'save',
      onChange: change,
      onClearForm: () => change(initialValues()),
      onEstimate: () => void submit('estimate'),
      onLogTask: () => void submit('save'),
    },
  };
}
