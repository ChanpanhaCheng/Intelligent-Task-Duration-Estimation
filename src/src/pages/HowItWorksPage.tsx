import type { SummaryResponse } from '../api';
import { PageIntro } from '../components/PageIntro';
import type { AppPage } from '../components/TopNav';

interface HowItWorksPageProps {
  summary: SummaryResponse | null;
  onNavigate: (page: AppPage) => void;
}

export function HowItWorksPage({ summary, onNavigate }: HowItWorksPageProps) {
  const cards = [
    ['1', 'Describe the work', 'Add the title, task type, priority, project, and any useful description available at the work-start moment.'],
    ['2', 'Review the forecast', 'The model returns an expected duration, an 80% likely range, and the factors that influenced the result.'],
    ['3', 'Track the outcome', 'Save the estimate, then mark the task done later so the forecast can be compared with the actual elapsed time.'],
  ];
  const facts = [
    ['Historical records', `${summary?.totalTasks.toLocaleString() ?? '—'} tracked tasks`],
    ['Prediction target', 'Elapsed calendar days'],
    ['Uncertainty', '80% likely range'],
  ];

  return (
    <>
      <PageIntro eyebrow="How it works"
        title="A planning aid grounded in historical work"
        description="This demo estimates elapsed calendar days from recorded work start to resolution. It is designed to support team conversations, not replace judgment."
      />
      <div className="stagger-cards grid gap-4 md:grid-cols-3">
        {cards.map(([number, title, text]) => (
          <article key={number} className="rounded-xl border border-slate-200 bg-white p-5">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-teal-50 text-sm font-bold text-teal-700">
              {number}
            </span>
            <h3 className="mt-4 font-semibold text-slate-900">{title}</h3>
            <p className="mt-2 text-sm leading-6 text-slate-600">{text}</p>
          </article>
        ))}
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-6">
          <h3 className="font-semibold text-slate-900">What powers the estimate?</h3>
          <dl className="mt-4 divide-y divide-slate-100 text-sm">
            {facts.map(([label, value]) => (
              <div key={label} className="flex justify-between gap-4 py-3">
                <dt className="text-slate-500">{label}</dt>
                <dd className="font-medium text-slate-900">{value}</dd>
              </div>
            ))}
          </dl>
        </section>
        <section className="rounded-xl border border-teal-100 bg-teal-50/60 p-6">
          <h3 className="font-semibold text-teal-950">Good to know</h3>
          <p className="mt-3 text-sm leading-6 text-teal-900/80">
            New or unusual tasks can be harder to estimate. Use the range for planning buffers, and use completed tasks to improve the team’s intuition over time.
          </p>
          <button type="button" onClick={() => onNavigate('estimate')}
            className="mt-5 rounded-lg bg-teal-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-teal-800">
            Try an estimate →
          </button>
        </section>
      </div>
    </>
  );
}
