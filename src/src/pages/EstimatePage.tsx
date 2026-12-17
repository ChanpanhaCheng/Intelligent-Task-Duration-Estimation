import type { SummaryResponse } from '../api';
import { EstimatorForm } from '../components/EstimatorForm';
import { ForecastCard } from '../components/ForecastCard';
import { PageIntro } from '../components/PageIntro';
import type { AssigneeSummary } from '../estimator.js';
import type { useForecast } from '../hooks/useForecast';

interface EstimatePageProps {
  summary: SummaryResponse | null;
  assignees: AssigneeSummary[];
  estimate: ReturnType<typeof useForecast>;
}

export function EstimatePage({ summary, assignees, estimate }: EstimatePageProps) {
  const { forecast, formProps, error } = estimate;
  return (
    <>
      <PageIntro eyebrow="New estimate"
        title="Estimate a task before work begins"
        description="Describe the task using the information available at the start of work. The forecast combines historical patterns with your task details."
      />
      {error && <p role="alert" className="text-sm text-amber-900">{error}</p>}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 flex flex-col">
          <EstimatorForm
            {...formProps}
            assignees={assignees}
            taskTypeOptions={summary?.taskTypes}
            priorityOptions={summary?.priorities}
            projectOptions={summary?.projects}
          />
        </div>
        <div className="lg:col-span-7 flex flex-col">
          <ForecastCard
            showDetails={false}    // Here to Hide and Unhide Details:
            forecast={forecast}
            isSubmitting={formProps.isSubmitting}
            onLogCurrentForecast={formProps.onLogTask}
          />
        </div>
      </div>
    </>
  );
}
