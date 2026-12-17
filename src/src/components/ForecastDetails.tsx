import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { formatUtcTimestampAmPm, type DurationForecast } from '../estimator.js';
import { InfoTooltip } from './InfoTooltip';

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

export function ForecastDetails({ forecast }: { forecast: DurationForecast }) {
  const riskCopy = getPlainRiskCopy(forecast.tailRisk.level);

  return (
    <div>
      <div className="px-6 pb-6 flex flex-col gap-5">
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
      <footer className="px-6 py-3 bg-slate-50 border-t border-slate-200 rounded-b-xl text-xs text-slate-600">
        <span className="tabular-nums">
          Started:{' '}
          <strong className="font-medium font-mono text-slate-800">
            {formatUtcTimestampAmPm(forecast.predictionAtUtc)}
          </strong>
        </span>
      </footer>
    </div>
  );
}
