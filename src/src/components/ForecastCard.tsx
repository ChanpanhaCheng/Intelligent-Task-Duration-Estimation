import { AlertTriangle, CheckCircle2, Info, CalendarClock } from 'lucide-react';
import {
  formatDuration,
  formatDurationParts,
  formatDurationRange,
  formatUtcTimestampAmPm,
  type DurationForecast,
  type TrackedTask,
} from '../estimator.js';
import { InfoTooltip } from './InfoTooltip';

interface ForecastCardProps {
  forecast: DurationForecast | null;
  selectedTask: TrackedTask | null;
  storageAvailable: boolean;
  isUnsavedDraft: boolean;
  onLogCurrentForecast: () => void;
}

/**
 * Compute log1p-scaled percentage [0..100] for right-skewed duration bars
 * so both short (~1 day) and multi-week bounds stay visually legible.
 */
function toLogPercent(days: number, maxAxisDays: number): number {
  const clamped = Math.max(0, Math.min(days, maxAxisDays));
  const num = Math.log1p(clamped);
  const den = Math.log1p(maxAxisDays);
  if (den <= 0) return 0;
  return Number(((num / den) * 100).toFixed(2));
}

function normalizeFactorLabel(label: string): string {
  switch (label) {
    case 'Title Lexical TF-IDF':
      return 'Keywords in Title';
    case 'Project Prior':
      return 'Project Track Record';
    case 'Description State':
      return 'Description Detail';
    case 'UTC Calendar Timing':
      return 'Start Day & Time';
    default:
      return label;
  }
}

function normalizeFactorDetail(detail: string): string {
  return detail
    .replace('Verified empty state (title-only)', 'No description added (title only)')
    .replace('title tokens (baseline lexical weight)', 'words in title')
    .replace('description tokens', 'words in description')
    .replace('Mid-week UTC start', 'Regular weekday start')
    .replace('Late-Friday UTC start (weekend overhang)', 'Late Friday start (includes weekend)')
    .replace('Weekend UTC start (calendar lag)', 'Weekend start (non-working hours)')
    .replace('Early-Monday UTC start', 'Early Monday start (full week ahead)');
}

function describeImpact(logDelta: number): { label: string; toneClass: string } {
  if (logDelta >= 0.35) {
    return { label: 'Adds major time', toneClass: 'text-amber-800 bg-[#FEF3C7]/80' };
  }
  if (logDelta >= 0.08) {
    return { label: 'Adds some time', toneClass: 'text-amber-800/90 bg-amber-50' };
  }
  if (logDelta <= -0.06) {
    return { label: 'Keeps it shorter', toneClass: 'text-teal-800 bg-teal-50' };
  }
  return { label: 'Normal impact', toneClass: 'text-slate-600 bg-slate-100/80' };
}

function getPlainRiskCopy(level: 'nominal' | 'elevated' | 'high') {
  if (level === 'high') {
    return {
      title: 'High Delay Risk',
      windowLabel: 'Over 20 days',
      note: 'Tasks this large are hard to predict accurately and often stretch much longer than planned. Consider breaking this into smaller milestones.',
    };
  }
  if (level === 'elevated') {
    return {
      title: 'Possible Delay Risk',
      windowLabel: 'Over 7 days',
      note: 'Tasks taking over a week can easily grow if blocked by reviews, testing, or dependencies.',
    };
  }
  return {
    title: 'Normal Timeline',
    windowLabel: 'Up to 7 days',
    note: 'This estimate fits a normal short-to-medium turnaround. Keep in mind that 1 in 20 past tasks still take over 48 days.',
  };
}

export function ForecastCard({
  forecast,
  selectedTask,
  storageAvailable,
  isUnsavedDraft,
  onLogCurrentForecast,
}: ForecastCardProps) {
  if (!forecast) {
    return (
      <section
        aria-labelledby="forecast-card-heading"
        className="bg-white border border-slate-200 rounded-xl flex flex-col justify-between h-full"
      >
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 id="forecast-card-heading" className="text-base font-semibold text-slate-900">
            Time Estimate &amp; Risk Outlook
          </h2>
          <p className="text-xs text-slate-600 mt-0.5">
            Estimate a task on the left or click any tracked row below to view its timeline.
          </p>
        </div>

        <div className="p-8 flex-1 flex flex-col items-center justify-center text-center">
          <div className="w-11 h-11 rounded-lg bg-teal-50 border border-teal-200/70 flex items-center justify-center text-teal-700 mb-3">
            <CalendarClock className="w-5 h-5" aria-hidden="true" />
          </div>
          <p className="text-sm font-semibold text-slate-900">No task selected yet</p>
          <p className="text-xs text-slate-600 mt-1 max-w-sm">
            Enter a task title on the left and click &ldquo;Estimate Time Needed&rdquo; to see how
            long it may take and what could slow it down.
          </p>
        </div>

        <div className="px-6 py-3 bg-slate-50 border-t border-slate-200 rounded-b-xl text-xs text-slate-500">
          <span>Waiting for a task estimate</span>
        </div>
      </section>
    );
  }

  const maxAxisDays = Math.max(50, Math.ceil(forecast.interval80.upperDays / 10) * 10 + 10);
  const lowerPct = toLogPercent(forecast.interval80.lowerDays, maxAxisDays);
  const upperPct = toLogPercent(forecast.interval80.upperDays, maxAxisDays);
  const pointPct = toLogPercent(forecast.estimatedDays, maxAxisDays);
  const typicalPct = toLogPercent(forecast.baselineMedianDays, maxAxisDays);
  const sevenDayPct = toLogPercent(7, maxAxisDays);
  const twentyDayPct = toLogPercent(20, maxAxisDays);

  const estimatedParts = formatDurationParts(forecast.estimatedDays);
  const deltaFormatted = formatDuration(Math.abs(forecast.deltaVsMedianDays), { short: true });
  const deltaPlainText =
    Math.abs(forecast.deltaVsMedianDays) < 0.02
      ? 'About the same as usual'
      : forecast.deltaVsMedianDays > 0
        ? `+${deltaFormatted} longer than usual`
        : `${deltaFormatted} faster than usual`;

  const isCompletedSelected =
    selectedTask &&
    selectedTask.status === 'completed' &&
    typeof selectedTask.actualDays === 'number';

  const riskCopy = getPlainRiskCopy(forecast.tailRisk.level);

  return (
    <section
      aria-labelledby="forecast-card-heading"
      className="bg-white border border-slate-200 rounded-xl flex flex-col h-full"
    >
      {/* Header */}
      <div className="px-6 py-4 border-b border-slate-200 flex items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-medium text-slate-600">
            <span>{forecast.taskType}</span>
            <span aria-hidden="true">·</span>
            <span>{forecast.priority}</span>
            {forecast.isTitleOnly && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-teal-700 font-medium">Title only</span>
              </>
            )}
          </div>
          <h2
            id="forecast-card-heading"
            className="text-base font-semibold text-slate-900 mt-1 line-clamp-2"
          >
            {forecast.title}
          </h2>
        </div>

        <div className="shrink-0">
          {isUnsavedDraft ? (
            <button
              type="button"
              onClick={onLogCurrentForecast}
              className="text-xs font-medium text-teal-800 bg-teal-50 hover:bg-teal-100 border border-teal-200 px-3 py-1.5 rounded-md transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600"
            >
              Save to List
            </button>
          ) : (
            <span className="text-xs font-medium text-slate-600 whitespace-nowrap">
              {isCompletedSelected ? 'Completed' : 'Tracked'}
            </span>
          )}
        </div>
      </div>

      {/* Main Forecast Body */}
      <div className="p-6 flex-1 flex flex-col gap-5">
        {/* Primary Point Estimate + Expected Finish Date */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <p className="text-xs font-medium text-slate-600">Estimated Time to Finish</p>
            <div className="mt-1 flex items-baseline gap-2.5">
              <span className="text-4xl font-bold tracking-tight text-slate-900 tabular-nums">
                {estimatedParts.value}
              </span>
              <span className="text-base font-medium text-slate-600">{estimatedParts.unit}</span>
            </div>
          </div>

          <div className="sm:text-right">
            <p className="text-xs font-medium text-slate-600">Expected Finish Date</p>
            <p className="mt-1 text-sm font-mono font-semibold text-teal-800 tabular-nums">
              {formatUtcTimestampAmPm(forecast.targetCompletionUtc)}
            </p>
            {isCompletedSelected && selectedTask && typeof selectedTask.signedErrorDays === 'number' && (
              <p className="mt-1 text-xs font-mono tabular-nums text-emerald-800">
                Actual: {formatDuration(selectedTask.actualDays ?? 0, { short: true })} (
                {Math.abs(selectedTask.signedErrorDays) < 0.02
                  ? 'right on estimate'
                  : selectedTask.signedErrorDays > 0
                    ? `${formatDuration(selectedTask.signedErrorDays, { short: true })} slower`
                    : `${formatDuration(Math.abs(selectedTask.signedErrorDays), { short: true })} faster`}
                )
              </p>
            )}
          </div>
        </div>

        {/* Comparison vs Normal Task */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <div className="inline-flex items-center gap-1.5">
              <h3 className="text-xs font-semibold text-slate-700">Compared to a Normal Task</h3>
              <InfoTooltip
                label="About the normal task comparison"
                content="Half of past software tasks finish in under 22.6 hours. This comparison shows how your task's estimate stacks up against that usual pace."
                align="left"
              />
            </div>
            <span className="text-xs font-medium tabular-nums text-slate-500 whitespace-nowrap">
              {forecast.ratioVsMedian >= 1.15
                ? `${forecast.ratioVsMedian.toFixed(1)} times longer than usual`
                : forecast.ratioVsMedian <= 0.85
                  ? 'Faster than usual'
                  : 'About the usual pace'}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 divide-y sm:divide-y-0 sm:divide-x divide-slate-200 border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 bg-white">
              <p className="text-xs text-slate-600">Usual Task Time</p>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="text-lg font-bold text-slate-900 tabular-nums">
                  {formatDuration(forecast.baselineMedianDays)}
                </span>
                <span className="text-[11px] text-slate-500">Normal pace</span>
              </div>
            </div>

            <div className="px-4 py-3 bg-teal-50/70">
              <p className="text-xs text-teal-900 font-medium">Your Task Estimate</p>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="text-lg font-bold text-teal-900 tabular-nums">
                  {estimatedParts.full}
                </span>
                <span className="text-xs font-medium text-teal-800 tabular-nums">
                  {deltaPlainText}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Likely Time Range Bar (with exact aligned scale ticks) */}
        <div>
          <div className="flex items-baseline justify-between gap-2 mb-2">
            <div className="inline-flex items-center gap-1.5">
              <h3 className="text-xs font-semibold text-slate-700">
                Likely Time Range (8 out of 10 tasks)
              </h3>
              <InfoTooltip
                label="About the likely time range"
                content="Because real tasks vary, 8 out of 10 similar tasks finish somewhere inside this shaded range. The solid dot is the best single estimate, and the dark tick marks the usual 22.6-hour pace."
                align="left"
              />
            </div>
            <span className="text-xs font-mono font-semibold text-slate-900 tabular-nums whitespace-nowrap">
              {formatDurationRange(forecast.interval80.lowerDays, forecast.interval80.upperDays)}
            </span>
          </div>

          <div
            className="pt-2 pb-1"
            role="img"
            aria-label={`Likely time range from ${formatDuration(forecast.interval80.lowerDays)} to ${formatDuration(forecast.interval80.upperDays)}, with best estimate ${estimatedParts.full} and usual task time ${formatDuration(forecast.baselineMedianDays)}`}
          >
            {/* Track */}
            <div className="relative h-3.5 rounded-full bg-slate-100 border border-slate-200/80 overflow-visible">
              {/* Shaded Likely Band */}
              <div
                className={`absolute top-0 bottom-0 rounded-full transition-all duration-200 ${
                  forecast.tailRisk.isOver20Days
                    ? 'bg-amber-200/90 border border-amber-400/80'
                    : 'bg-teal-100 border border-teal-400/70'
                }`}
                style={{
                  left: `${lowerPct}%`,
                  width: `${Math.max(4, upperPct - lowerPct)}%`,
                }}
              />

              {/* Usual Task Benchmark Tick */}
              <div
                title={`Usual Task Time: ${formatDuration(forecast.baselineMedianDays)}`}
                className="absolute -top-1 -bottom-1 w-0.5 bg-slate-500"
                style={{ left: `${typicalPct}%` }}
              />

              {/* Estimate Marker */}
              <div
                title={`Estimated Time: ${estimatedParts.full}`}
                className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full border-2 border-white shadow-xs transition-all duration-200 ${
                  forecast.tailRisk.isOver20Days ? 'bg-amber-700' : 'bg-teal-600'
                }`}
                style={{ left: `${pointPct}%` }}
              />
            </div>

            {/* Scale labels aligned directly to log-scale coordinates */}
            <div className="relative h-5 mt-2 text-[11px] font-mono text-slate-500 tabular-nums select-none">
              <span className="absolute left-0">0 d</span>
              <span
                className="absolute -translate-x-1/2 whitespace-nowrap text-slate-600"
                style={{ left: `${typicalPct}%` }}
              >
                Usual
              </span>
              <span
                className="absolute -translate-x-1/2 whitespace-nowrap"
                style={{ left: `${sevenDayPct}%` }}
              >
                7 d
              </span>
              <span
                className="absolute -translate-x-1/2 whitespace-nowrap"
                style={{ left: `${twentyDayPct}%` }}
              >
                20 d
              </span>
              <span className="absolute right-0 whitespace-nowrap">{maxAxisDays} d</span>
            </div>
          </div>
        </div>

        {/* Delay Risk Outlook */}
        <div role="status" className="pt-4 border-t border-slate-200">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {forecast.tailRisk.level === 'high' ? (
                <AlertTriangle className="w-4 h-4 text-[#B45309] shrink-0" aria-hidden="true" />
              ) : forecast.tailRisk.level === 'elevated' ? (
                <Info className="w-4 h-4 text-[#B45309] shrink-0" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="w-4 h-4 text-teal-600 shrink-0" aria-hidden="true" />
              )}
              <span
                className={`text-xs font-semibold ${
                  forecast.tailRisk.level === 'nominal' ? 'text-slate-900' : 'text-[#B45309]'
                }`}
              >
                {riskCopy.title}
              </span>
            </div>
            <span
              className={`text-xs font-mono font-medium tabular-nums whitespace-nowrap ${
                forecast.tailRisk.level === 'nominal' ? 'text-teal-700' : 'text-[#B45309]'
              }`}
            >
              {riskCopy.windowLabel}
            </span>
          </div>
          <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">{riskCopy.note}</p>
        </div>

        {/* Plain Reasons Why Estimate Is Longer or Shorter */}
        <div className="pt-1">
          <div className="inline-flex items-center gap-1.5 mb-2">
            <h3 className="text-xs font-semibold text-slate-700">
              Why This Estimate Is Longer or Shorter
            </h3>
            <InfoTooltip
              label="How each factor affects the estimate"
              content="Each row shows one detail from your task and whether it pushed the estimated turnaround up, kept it shorter, or matched a normal task."
              align="left"
            />
          </div>
          <dl className="divide-y divide-slate-100 border-t border-b border-slate-200 text-xs">
            {forecast.featureContributions.map((item) => {
              const impact = describeImpact(item.logDelta);
              return (
                <div
                  key={item.label}
                  className="py-2 flex items-center justify-between gap-4"
                >
                  <dt className="text-slate-700 font-medium shrink-0">
                    {normalizeFactorLabel(item.label)}
                  </dt>
                  <dd className="flex items-center gap-3 min-w-0">
                    <span className="text-slate-500 truncate max-w-[160px] sm:max-w-[210px]">
                      {normalizeFactorDetail(item.detail)}
                    </span>
                    <span
                      className={`text-[11px] font-medium px-2 py-0.5 rounded whitespace-nowrap shrink-0 ${impact.toneClass}`}
                    >
                      {impact.label}
                    </span>
                  </dd>
                </div>
              );
            })}
          </dl>
        </div>
      </div>

      {/* Plain-Language Footer */}
      <footer className="px-6 py-3 bg-slate-50 border-t border-slate-200 rounded-b-xl text-xs text-slate-600">
        <span className="tabular-nums">
          Started:{' '}
          <strong className="font-medium font-mono text-slate-800">
            {formatUtcTimestampAmPm(forecast.predictionAtUtc)}
          </strong>
        </span>
      </footer>
    </section>
  );
}
