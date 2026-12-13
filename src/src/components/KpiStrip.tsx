import { RESEARCH_BENCHMARKS, formatDuration, type TrackedTask } from '../estimator.js';
import { InfoTooltip } from './InfoTooltip';

interface KpiStripProps {
  tasks: TrackedTask[];
}

export function KpiStrip({ tasks }: KpiStripProps) {
  const completedTasks = tasks.filter(
    (t) => t.status === 'completed' && typeof t.absErrorDays === 'number'
  );
  const inProgressCount = tasks.length - completedTasks.length;

  const avgDifference =
    completedTasks.length > 0
      ? completedTasks.reduce((sum, t) => sum + (t.absErrorDays ?? 0), 0) /
        completedTasks.length
      : null;

  const avgDirection =
    completedTasks.length > 0
      ? completedTasks.reduce((sum, t) => sum + (t.signedErrorDays ?? 0), 0) /
        completedTasks.length
      : null;

  const directionSummary =
    avgDirection === null
      ? 'Mark a task done to track'
      : Math.abs(avgDirection) < 0.02
        ? 'Right on pace'
        : avgDirection > 0
          ? `~${formatDuration(avgDirection, { short: true })} slower than estimated`
          : `~${formatDuration(Math.abs(avgDirection), { short: true })} faster than estimated`;

  return (
    <section
      aria-label="Task summary and estimator accuracy"
      className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"
    >
      {/* KPI 1: Tracked Tasks */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Tracked Tasks</p>
          <InfoTooltip
            label="About Tracked Tasks"
            content="Tasks saved in your browser right now. The estimator itself was calibrated using 1,473 completed software project tasks."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {tasks.length}
          </span>
          <span className="text-xs text-slate-500 tabular-nums">
            {inProgressCount} open · {completedTasks.length} done
          </span>
        </div>
        <p className="mt-2 text-xs text-slate-500 tabular-nums">
          Built from {RESEARCH_BENCHMARKS.canonicalCohortCount.toLocaleString()} past project tasks
        </p>
      </div>

      {/* KPI 2: Usual Finish Time */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Usual Finish Time</p>
          <InfoTooltip
            label="About Usual Finish Time"
            content="Half of past tasks finish in under 22.3 hours (under a day), while the slowest 5% stretch past 49 days."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {formatDuration(RESEARCH_BENCHMARKS.canonicalMedianDays)}
          </span>
        </div>
        <p className="mt-2 text-xs text-slate-500 tabular-nums">
          Half finish within a day · Rare tasks take {RESEARCH_BENCHMARKS.canonicalP95Days.toFixed(0)}+ days
        </p>
      </div>

      {/* KPI 3: Past Accuracy */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Past Accuracy</p>
          <InfoTooltip
            label="About Past Accuracy"
            content="Tested on past tasks, estimates were off by 4.6 days on average (pulled up by rare multi-month tasks)—3.8% better than guessing 1 day for every task."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-teal-800 tabular-nums">
            {formatDuration(RESEARCH_BENCHMARKS.challengerValMaeDays, { decimalsForDays: 1 })} off
          </span>
          <span className="text-xs font-medium text-slate-500">avg</span>
        </div>
        <p className="mt-2 text-xs text-teal-700 font-medium tabular-nums">
          {RESEARCH_BENCHMARKS.challengerSubsetGainPct.toFixed(1)}% better than a 1-day guess
        </p>
      </div>

      {/* KPI 4: Your Accuracy */}
      <div className="bg-white border border-slate-200 border-l-[3px] border-l-teal-600 rounded-lg px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-medium text-slate-600">Your Accuracy</p>
          <InfoTooltip
            label="About Your Accuracy"
            content="Live average difference between estimated and actual finish times for tasks you marked done."
            align="right"
          />
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {avgDifference !== null ? `${formatDuration(avgDifference)} off` : '—'}
          </span>
          {avgDifference !== null && (
            <span className="text-xs text-slate-500 tabular-nums">
              {completedTasks.length} done
            </span>
          )}
        </div>
        <p className="mt-2 text-xs text-slate-500 tabular-nums">{directionSummary}</p>
      </div>
    </section>
  );
}
