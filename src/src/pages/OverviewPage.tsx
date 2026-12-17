import type { SummaryResponse } from '../api';
import { KpiStrip } from '../components/KpiStrip';
import { TaskHistoryTable, type TaskHistoryTableProps } from '../components/TaskHistoryTable';
import type { AppPage } from '../components/TopNav';

interface OverviewPageProps {
  summary: SummaryResponse | null;
  loadingSummary: boolean;
  tableProps: TaskHistoryTableProps;
  navigate: (page: AppPage) => void;
}

export function OverviewPage({ summary, loadingSummary, tableProps, navigate }: OverviewPageProps) {
  return (
    <>
      <section className="rounded-2xl bg-slate-900 px-6 py-7 sm:px-8 sm:py-9 text-white flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
        <div className="max-w-2xl">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-teal-300">Planning workspace</p>
          <h2 className="mt-2 text-2xl sm:text-3xl font-bold tracking-tight">Make the next task easier to schedule.</h2>
          <p className="mt-3 text-sm leading-6 text-slate-300">Use historical task data to create a duration estimate, understand the likely range, and track the outcome over time.</p>
        </div>
        <button type="button" onClick={() => navigate('estimate')} className="shrink-0 rounded-lg bg-teal-400 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-teal-300">Create an estimate →</button>
      </section>
      <KpiStrip tasks={tableProps.tasks} summary={summary} loading={loadingSummary} />
      <section className="space-y-3">
        <div className="flex items-end justify-between gap-4">
          <div><p className="text-xs font-semibold uppercase tracking-[0.16em] text-teal-700">Recent activity</p><h2 className="mt-1 text-xl font-bold text-slate-900">Tracked tasks</h2></div>
          <button type="button" onClick={() => navigate('history')} className="text-sm font-medium text-teal-700 hover:text-teal-900">View all history →</button>
        </div>
        <TaskHistoryTable {...tableProps} />
      </section>
    </>
  );
}
