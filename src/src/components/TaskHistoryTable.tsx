import React from 'react';
import { ChevronLeft, ChevronRight, RefreshCw, Search, Trash2 } from 'lucide-react';
import {
  formatDuration,
  formatUtcTimestampAmPm,
  type TrackedTask,
} from '../estimator.js';

export type TaskFilter = 'all' | 'in_progress' | 'completed' | 'tail_risk';

export interface TaskCounts {
  all: number;
  in_progress: number;
  completed: number;
  tail_risk: number;
}

export interface TaskHistoryTableProps {
  tasks: TrackedTask[];
  total: number;
  page: number;
  pageSize: number;
  counts: TaskCounts;
  activeFilter: TaskFilter;
  searchQuery: string;
  loading?: boolean;
  selectedTaskId: string | null;
  onFilterChange: (filter: TaskFilter) => void;
  onSearchChange: (query: string) => void;
  onPageChange: (nextPage: number) => void;
  onSelectTask: (task: TrackedTask) => void;
  onMarkResolved: (taskId: string, resolvedAtUtc: string) => void;
  onReopenTask: (taskId: string) => void;
  onDeleteTask: (taskId: string) => void;
  onRefresh: () => void;
}

export function TaskHistoryTable({
  tasks,
  total,
  page,
  pageSize,
  counts,
  activeFilter,
  searchQuery,
  loading = false,
  selectedTaskId,
  onFilterChange,
  onSearchChange,
  onPageChange,
  onSelectTask,
  onMarkResolved,
  onReopenTask,
  onDeleteTask,
  onRefresh,
}: TaskHistoryTableProps) {
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const startRow = total === 0 ? 0 : (page - 1) * pageSize + 1;
  const endRow = Math.min(total, page * pageSize);

  const handleMarkDoneNow = (e: React.MouseEvent, task: TrackedTask) => {
    e.stopPropagation();
    const nowIso = new Date().toISOString();
    const startMs = Date.parse(task.workStartUtc);
    const resolvedIso = Date.parse(nowIso) >= startMs ? nowIso : task.workStartUtc;
    onMarkResolved(task.id, resolvedIso);
  };

  const filterOptions: { id: TaskFilter; label: string; count: number }[] = [
    { id: 'all', label: 'All', count: counts.all },
    { id: 'in_progress', label: 'In Progress', count: counts.in_progress },
    { id: 'completed', label: 'Done', count: counts.completed },
    { id: 'tail_risk', label: 'High Risk', count: counts.tail_risk },
  ];

  return (
    <section
      aria-labelledby="task-history-heading"
      className="bg-white border border-slate-200 rounded-xl overflow-hidden"
    >
      {/* Toolbar Header */}
      <div className="px-6 py-4 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h2 id="task-history-heading" className="text-base font-semibold text-slate-900">
            Tracked Tasks &amp; Actual Results
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Search Input */}
          <div className="relative">
            <Search
              className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Search task ID, title, assignee..."
              aria-label="Filter tracked tasks"
              className="h-9 w-56 sm:w-64 pl-8 pr-3 rounded-lg border border-slate-200 bg-white text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20"
            />
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="h-9 px-3 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-60 text-xs font-medium text-slate-700 inline-flex items-center gap-1.5 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 whitespace-nowrap shrink-0"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 text-slate-500 ${loading ? 'animate-spin' : ''}`}
              aria-hidden="true"
            />
            Refresh
          </button>
        </div>
      </div>

      {/* Filter Segmented Bar */}
      <div className="px-6 py-2.5 bg-slate-50/70 border-b border-slate-200 flex items-center justify-between gap-4 overflow-x-auto">
        <div
          role="tablist"
          aria-label="Filter tasks by status"
          className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg border border-slate-200/70"
        >
          {filterOptions.map((tab) => {
            const isActive = activeFilter === tab.id;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={isActive}
                onClick={() => onFilterChange(tab.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 inline-flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 ${
                  isActive
                    ? 'bg-teal-600 text-white'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-white/70'
                }`}
              >
                <span>{tab.label}</span>
                <span
                  className={`font-mono text-[11px] tabular-nums ${
                    isActive ? 'text-teal-100' : 'text-slate-400'
                  }`}
                >
                  {tab.count.toLocaleString()}
                </span>
              </button>
            );
          })}
        </div>

        <span className="text-xs text-slate-500 tabular-nums whitespace-nowrap hidden sm:inline">
          {total === 0
            ? 'Showing 0 tasks'
            : `Showing ${startRow.toLocaleString()}–${endRow.toLocaleString()} of ${total.toLocaleString()} tasks`}
        </span>
      </div>

      {/* Table */}
      {loading && tasks.length === 0 ? (
        <div className="px-6 py-12 text-center text-xs text-slate-500">
          Loading tasks from dataset...
        </div>
      ) : tasks.length === 0 ? (
        <div className="px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-900">No tasks match the current filter</p>
          <p className="text-xs text-slate-500 mt-1">
            Switch filter tabs, clear search, or save a new task estimate above.
          </p>
          {(activeFilter !== 'all' || searchQuery.trim().length > 0) && (
            <button
              type="button"
              onClick={() => {
                onFilterChange('all');
                onSearchChange('');
              }}
              className="mt-3 px-3.5 py-1.5 rounded-md bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 text-xs font-medium transition-colors"
            >
              Clear Filters
            </button>
          )}
        </div>
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse min-w-[960px]">
              <thead>
                <tr className="border-b border-slate-200 bg-white text-[11px] font-semibold text-slate-500">
                  <th scope="col" className="py-3 pl-6 pr-4 w-[32%]">
                    Task ID &amp; Title
                  </th>
                  <th scope="col" className="py-3 px-3 w-[12%]">
                    Type &amp; Priority
                  </th>
                  <th scope="col" className="py-3 px-3 w-[10%]">
                    Project
                  </th>
                  <th scope="col" className="py-3 px-3 w-[13%]">
                    Started
                  </th>
                  <th scope="col" className="py-3 px-3 w-[13%] text-right">
                    Estimate &amp; Target
                  </th>
                  <th scope="col" className="py-3 px-3 w-[12%] text-right">
                    Actual Time
                  </th>
                  <th scope="col" className="py-3 pl-3 pr-6 w-[8%] text-right">
                    Status
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 text-xs">
                {tasks.map((task) => {
                  const isSelected = task.id === selectedTaskId;
                  const isCompleted = task.status === 'completed';
                  const isHighTail = task.forecast.tailRisk.isOver20Days;
                  const isHistorical = Boolean(task.isHistorical);

                  const signedDiff = task.signedErrorDays ?? 0;
                  const outcomeNote =
                    Math.abs(signedDiff) < 0.02
                      ? 'On estimate'
                      : signedDiff > 0
                        ? `+${formatDuration(signedDiff, { short: true })} slower`
                        : `${formatDuration(Math.abs(signedDiff), { short: true })} faster`;

                  return (
                    <tr
                      key={task.id}
                      tabIndex={0}
                      onClick={() => onSelectTask(task)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          if (e.target === e.currentTarget) {
                            e.preventDefault();
                            onSelectTask(task);
                          }
                        }
                      }}
                      className={`transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-teal-600 ${
                        isSelected ? 'bg-teal-50/75' : 'hover:bg-slate-50/90'
                      }`}
                    >
                      {/* Task ID & Title */}
                      <td className="py-3.5 pl-6 pr-4 align-top">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-teal-800 whitespace-nowrap">
                            {task.issueKey}
                          </span>
                          {task.forecast.isTitleOnly && (
                            <span className="text-[11px] font-medium text-teal-700 bg-teal-50 border border-teal-200/70 px-1.5 py-0.5 rounded whitespace-nowrap">
                              Title only
                            </span>
                          )}
                        </div>
                        <p className="text-slate-900 font-medium mt-1 leading-snug line-clamp-2">
                          {task.title}
                        </p>
                      </td>

                      {/* Type & Priority */}
                      <td className="py-3.5 px-3 align-top">
                        <div className="text-slate-800 font-medium whitespace-nowrap">
                          {task.taskType}
                        </div>
                        <div className="text-slate-500 mt-0.5 whitespace-nowrap">
                          {task.priority}
                        </div>
                      </td>

                      {/* Project & Assignee */}
                      <td className="py-3.5 px-3 align-top">
                        <div className="text-slate-900 font-medium whitespace-nowrap">
                          {task.project}
                        </div>
                        <div className="text-slate-500 mt-0.5 truncate max-w-[110px]">
                          {task.assignee || 'Unassigned'}
                        </div>
                      </td>

                      {/* Started (AM / PM) */}
                      <td className="py-3.5 px-3 align-top font-mono text-[11px] text-slate-700 tabular-nums whitespace-nowrap">
                        {formatUtcTimestampAmPm(task.workStartUtc)}
                      </td>

                      {/* Estimate & Target Date */}
                      <td className="py-3.5 px-3 align-top text-right tabular-nums">
                        <div
                          className={`font-mono font-semibold whitespace-nowrap ${
                            isHighTail ? 'text-amber-800' : 'text-slate-900'
                          }`}
                        >
                          {formatDuration(task.forecast.estimatedDays, { short: true })}
                        </div>
                        <div className="font-mono text-[11px] text-slate-500 mt-0.5 whitespace-nowrap">
                          {formatUtcTimestampAmPm(task.forecast.targetCompletionUtc)}
                        </div>
                      </td>

                      {/* Actual Time */}
                      <td className="py-3.5 px-3 align-top text-right">
                        {isCompleted && typeof task.actualDays === 'number' ? (
                          <div className="tabular-nums">
                            <div className="font-mono font-semibold text-slate-900 whitespace-nowrap">
                              {formatDuration(task.actualDays, { short: true })}
                            </div>
                            <div
                              className={`text-[11px] mt-0.5 whitespace-nowrap ${
                                Math.abs(signedDiff) <= 1.0
                                  ? 'text-emerald-800 font-medium'
                                  : 'text-slate-600'
                              }`}
                            >
                              {outcomeNote}
                            </div>
                            {!isHistorical && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onReopenTask(task.id);
                                }}
                                className="mt-1 text-[11px] text-slate-500 hover:text-teal-700 underline underline-offset-2 transition-colors"
                              >
                                Reopen
                              </button>
                            )}
                          </div>
                        ) : (
                          <button
                            type="button"
                            onClick={(e) => handleMarkDoneNow(e, task)}
                            className="px-2.5 py-1.5 rounded-md bg-white hover:bg-teal-50 text-teal-800 border border-teal-600/40 hover:border-teal-600 text-xs font-medium transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600"
                          >
                            Mark Done
                          </button>
                        )}
                      </td>

                      {/* Status Badge & Optional Row Remove */}
                      <td className="py-3.5 pl-3 pr-6 align-top text-right">
                        <div className="flex flex-col items-end gap-1.5">
                          {isCompleted ? (
                            <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#D1FAE5] text-[#065F46] whitespace-nowrap">
                              Done
                            </span>
                          ) : isHighTail ? (
                            <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#FEF3C7] text-[#B45309] whitespace-nowrap">
                              High Risk &gt;20d
                            </span>
                          ) : (
                            <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium bg-[#F0FDFA] text-[#115E59] border border-teal-200/70 whitespace-nowrap">
                              In Progress
                            </span>
                          )}

                          {!isHistorical && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onDeleteTask(task.id);
                              }}
                              aria-label={`Remove ${task.issueKey} from list`}
                              title={`Remove ${task.issueKey}`}
                              className="p-1 rounded text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600"
                            >
                              <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Pagination Bar */}
          {totalPages > 1 && (
            <div className="px-6 py-3 bg-slate-50 border-t border-slate-200 flex items-center justify-between gap-4 text-xs text-slate-600">
              <span className="tabular-nums">
                Page <strong className="text-slate-900">{page}</strong> of{' '}
                <strong className="text-slate-900">{totalPages.toLocaleString()}</strong>
              </span>
              <div className="inline-flex items-center gap-2">
                <button
                  type="button"
                  disabled={page <= 1 || loading}
                  onClick={() => onPageChange(page - 1)}
                  className="h-8 px-2.5 rounded-md border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-45 text-slate-700 font-medium inline-flex items-center gap-1 transition-colors"
                >
                  <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
                  Previous
                </button>
                <button
                  type="button"
                  disabled={page >= totalPages || loading}
                  onClick={() => onPageChange(page + 1)}
                  className="h-8 px-2.5 rounded-md border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-45 text-slate-700 font-medium inline-flex items-center gap-1 transition-colors"
                >
                  Next
                  <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
