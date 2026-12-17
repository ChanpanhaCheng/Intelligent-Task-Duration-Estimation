export type AppPage = 'overview' | 'estimate' | 'history' | 'method';

interface TopNavProps {
  activePage: AppPage;
  onNavigate: (page: AppPage) => void;
}

const navigation: Array<{ id: AppPage; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'estimate', label: 'New estimate' },
  { id: 'history', label: 'Task history' },
  { id: 'method', label: 'How it works' },
];

export function TopNav({ activePage, onNavigate }: TopNavProps) {
  return (
    <header className="bg-white border-b border-slate-200 md:sticky md:top-0 z-20">
      <div className="max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center gap-4 lg:gap-8">
        {/* Zone 1: Brand Title */}
        <div className="flex items-center gap-2.5 shrink-0">
          <span
            aria-hidden="true"
            className="w-2.5 h-6 rounded-sm bg-teal-600 shrink-0"
          />
          <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap">
            Task Duration Estimator
          </h1>
        </div>

        <nav className="order-3 w-full lg:order-2 lg:w-auto flex items-center gap-1 overflow-x-auto" aria-label="Main navigation">
          {navigation.map((item) => {
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`whitespace-nowrap rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-teal-50 text-teal-800'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                }`}
                aria-current={isActive ? 'page' : undefined}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Mode Indicator */}
        <div className="order-2 lg:order-3 ml-auto flex items-center shrink-0">
          <span className="text-xs font-medium text-slate-600 bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5 whitespace-nowrap">
            Demo Mode
          </span>
        </div>
      </div>
    </header>
  );
}
