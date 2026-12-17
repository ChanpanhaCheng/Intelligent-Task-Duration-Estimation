import { RESEARCH_BENCHMARKS, formatDuration, type TrackedTask } from '../estimator.js';
import type { SummaryResponse } from '../api';
import { InfoTooltip } from './InfoTooltip';

interface KpiStripProps {
  tasks: TrackedTask[];
  summary: SummaryResponse | null;
  loading?: boolean;
}

export function KpiStrip({ tasks, summary, loading = false }: KpiStripProps) {
  const fallbackCompleted = tasks.filter((t) => t.status === 'completed').length;
  const totalTasks = summary ? summary.totalTasks : tasks.length;
  const completedCount = summary ? summary.completedCount : fallbackCompleted;
  const inProgressCount = summary ? summary.inProgressCount : tasks.length - fallbackCompleted;

  const medianDays = summary ? summary.canonicalMedianDays : RESEARCH_BENCHMARKS.canonicalMedianDays;
  const p95Days = summary ? summary.canonicalP95Days : RESEARCH_BENCHMARKS.canonicalP95Days;
  const maeDays = summary ? summary.meanAbsErrorDays : RESEARCH_BENCHMARKS.challengerValMaeDays;
  const mdaeDays = summary ? summary.medianAbsErrorDays : null;
  const withinPct = summary ? summary.withinIntervalPct : null;

  return (
    <section
      aria-label="Task summary and estimator accuracy"
      className="stagger-cards grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"
    >
      {/* KPI 1: Tracked & Historical Tasks */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Tracked Tasks</p>
          <InfoTooltip
            label="About Tracked Tasks"
            content="Total historical tasks loaded from your dataset CSV plus any newly tracked tasks saved through the API."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {loading && !summary ? '…' : totalTasks.toLocaleString()}
          </span>
          <span className="text-xs text-slate-500 tabular-nums">
            {inProgressCount} open · {completedCount.toLocaleString()} done
          </span>
        </div>
        <p className="mt-2 text-xs text-slate-500 tabular-nums">
          Across {summary ? summary.projects.length : 7} projects in your dataset
        </p>
      </div>

      {/* KPI 2: Dataset Median Duration */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Usual Finish Time</p>
          <InfoTooltip
            label="About Usual Finish Time"
            content={`Half of completed tasks finish in under ${formatDuration(medianDays)}, while the slowest 5% stretch past ${p95Days.toFixed(0)} days.`}
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {formatDuration(medianDays)}
          </span>
        </div>
        <p className="mt-2 text-xs text-slate-500 tabular-nums">
          Half finish within a day · P95 is {p95Days.toFixed(1)} days
        </p>
      </div>

      {/* KPI 3: Model Accuracy (MAE & MdAE) */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Model Error (MAE)</p>
          <InfoTooltip
            label="About Model Error"
            content="Mean absolute error (MAE) compares predicted vs. actual duration across all completed tasks. Median error (MdAE) shows typical error without multi-month outliers."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-teal-800 tabular-nums">
            {formatDuration(maeDays, { decimalsForDays: 1 })} off
          </span>
          <span className="text-xs font-medium text-slate-500">avg</span>
        </div>
        <p className="mt-2 text-xs text-teal-700 font-medium tabular-nums">
          {mdaeDays !== null
            ? `Median error: ${formatDuration(mdaeDays, { short: true })}`
            : 'Live dataset evaluation'}
        </p>
      </div>

      {/* KPI 4: Interval Coverage */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Within Likely Range</p>
          <InfoTooltip
            label="About Within Likely Range"
            content="Percentage of completed tasks whose actual finish duration fell inside the model's 80% likely range."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {withinPct !== null ? `${withinPct.toFixed(1)}%` : '—'}
          </span>
          {withinPct !== null && (
            <span className="text-xs text-slate-500 tabular-nums">
              of {completedCount.toLocaleString()} done
            </span>
          )}
        </div>
        <p className="mt-2 text-xs text-slate-500 tabular-nums">
          Target coverage: ~80% of tasks
        </p>
      </div>
    </section>
  );
}
