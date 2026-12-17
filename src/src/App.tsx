import { useEffect, useState } from 'react';
import { TopNav, type AppPage } from './components/TopNav';
import { useTasks } from './hooks/useTasks';
import { useForecast } from './hooks/useForecast';
import { OverviewPage } from './pages/OverviewPage';
import { EstimatePage } from './pages/EstimatePage';
import { TaskHistoryPage } from './pages/TaskHistoryPage';
import { HowItWorksPage } from './pages/HowItWorksPage';

function pageFromHash(): AppPage {
  const page = window.location.hash.replace('#/', '') as AppPage;
  return ['overview', 'estimate', 'history', 'method'].includes(page) ? page : 'overview';
}

export default function App() {
  const [activePage, setActivePage] = useState<AppPage>(() => pageFromHash());
  const tasks = useTasks();
  const estimate = useForecast(tasks.onSaved);

  const navigate = (page: AppPage) => {
    setActivePage(page);
    window.history.pushState({}, '', `#/${page}`);
    window.scrollTo({ top: 0, behavior: 'instant' });
  };

  useEffect(() => {
    const onPopState = () => setActivePage(pageFromHash());
    window.addEventListener('popstate', onPopState);
    window.addEventListener('hashchange', onPopState);
    return () => {
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('hashchange', onPopState);
    };
  }, []);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col">
      <TopNav activePage={activePage} onNavigate={navigate} />
      <main key={activePage} className="page-enter flex-1 w-full max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col gap-6">
        {tasks.loadErrors.length > 0 && (
          <Notice message={tasks.loadErrors.join(' · ')} action="Retry" onClick={tasks.refresh} />
        )}
        {tasks.actionError && (
          <Notice message={tasks.actionError} action="Dismiss" onClick={tasks.dismissActionError} />
        )}
        {activePage === 'overview' && (
          <OverviewPage
            summary={tasks.summary}
            loadingSummary={tasks.loadingSummary}
            tableProps={tasks.tableProps}
            navigate={navigate}
          />
        )}
        {activePage === 'estimate' && (
          <EstimatePage estimate={estimate} summary={tasks.summary} assignees={tasks.assignees} />
        )}
        {activePage === 'history' && (
          <TaskHistoryPage tableProps={tasks.tableProps} selectedTask={tasks.selectedTask} />
        )}
        {activePage === 'method' && <HowItWorksPage summary={tasks.summary} onNavigate={navigate} />}
      </main>
    </div>
  );
}

function Notice({ message, action, onClick }: { message: string; action: string; onClick: () => void }) {
  return (
    <div role="alert" className="px-4 py-3 rounded-lg bg-amber-50 border border-amber-200 text-xs text-amber-900 flex items-center justify-between gap-4">
      <span>{message}</span>
      <button type="button" onClick={onClick}
        className="px-3 py-1 rounded-md bg-amber-100 hover:bg-amber-200 text-amber-950 font-medium whitespace-nowrap">
        {action}
      </button>
    </div>
  );
}
