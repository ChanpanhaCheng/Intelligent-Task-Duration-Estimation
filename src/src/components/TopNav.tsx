export function TopNav() {
  return (
    <header className="bg-white border-b border-slate-200 md:sticky md:top-0 z-20">
      <div className="max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-4 lg:gap-8">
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

        {/* Mode Indicator */}
        <div className="flex items-center shrink-0">
          <span className="text-xs font-medium text-slate-600 bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5 whitespace-nowrap">
            Demo Mode
          </span>
        </div>
      </div>
    </header>
  );
}
