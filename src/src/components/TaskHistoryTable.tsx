import React, { useMemo, useState } from 'react';
import { RotateCcw, Search, Trash2 } from 'lucide-react';
import {
  formatDuration,
  formatUtcTimestampAmPm,
  type TrackedTask,
} from '../estimator.js';

export type TaskFilter = 'all' | 'in_progress' | 'completed' | 'tail_risk';

interface TaskHistoryTableProps {
  tasks: TrackedTask[];
  selectedTaskId: string | null;
  onSelectTask: (task: TrackedTask) => void;
  onMarkResolved: (taskId: string, resolvedAtUtc: string) => void;
  onReopenTask: (taskId: string) => void;
  onDeleteTask: (taskId: string) => void;
  onResetDemoData: () => void;
}

export function TaskHistoryTable({
  tasks,
  selectedTaskId,
  onSelectTask,
  onMarkResolved,
  onReopenTask,
  onDeleteTask,
  onResetDemoData,
}: TaskHistoryTableProps) {
  const [activeFilter, setActiveFilter] = useState<TaskFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [confirmingReset, setConfirmingReset] = useState(false);

  const counts = useMemo(() => {
    const inProgress = tasks.filter((t) => t.status === 'in_progress').length;
    const completed = tasks.filter((t) => t.status === 'completed').length;
    const tailRisk = tasks.filter((t) => t.forecast.tailRisk.isOver20Days).length;
    return {
      all: tasks.length,
      in_progress: inProgress,
      completed,
      tail_risk: tailRisk,
    };
  }, [tasks]);

  const filteredTasks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return tasks.filter((task) => {
      if (activeFilter === 'in_progress' && task.status !== 'in_progress') return false;
      if (activeFilter === 'completed' && task.status !== 'completed') return false;
      if (activeFilter === 'tail_risk' && !task.forecast.tailRisk.isOver20Days) return false;

      if (q.length > 0) {
        const haystack = [
          task.issueKey,
          task.title,
          task.project,
          task.taskType,
          task.priority,
          task.assignee,
        ]
          .join(' ')
          .toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [tasks, activeFilter, searchQuery]);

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
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search task ID, title, project..."
              aria-label="Filter tracked tasks"
              className="h-9 w-52 sm:w-60 pl-8 pr-3 rounded-lg border border-slate-200 bg-white text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-600/20"
            />
          </div>

          {/* Reset Demo Data Control (inline confirm, no window.confirm) */}
          {confirmingReset ? (
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-teal-50 border border-teal-200 text-xs">
              <span className="text-teal-900 font-medium whitespace-nowrap">Reset 5 samples?</span>
              <button
                type="button"
                onClick={() => {
                  onResetDemoData();
                  setConfirmingReset(false);
                  setActiveFilter('all');
                  setSearchQuery('');
                }}
                className="px-2 py-0.5 rounded bg-teal-600 hover:bg-teal-800 text-white font-medium transition-colors whitespace-nowrap"
              >
                Confirm
              </button>
              <button
                type="button"
                onClick={() => setConfirmingReset(false)}
                className="px-1.5 py-0.5 rounded text-slate-600 hover:text-slate-900 transition-colors whitespace-nowrap"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setConfirmingReset(true)}
              className="h-9 px-3 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 inline-flex items-center gap-1.5 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5 text-slate-500" aria-hidden="true" />
              Reset Sample Tasks
            </button>
          )}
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
                onClick={() => setActiveFilter(tab.id)}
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
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>

        <span className="text-xs text-slate-500 tabular-nums whitespace-nowrap hidden sm:inline">
          Showing {filteredTasks.length} of {tasks.length} tracked tasks
        </span>
      </div>

      {/* Table */}
      {filteredTasks.length === 0 ? (
        <div className="px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-900">No tasks match the current filter</p>
          <p className="text-xs text-slate-500 mt-1">
            Switch filter tabs or save a new task estimate above.
          </p>
          {(activeFilter !== 'all' || searchQuery.trim().length > 0) && (
            <button
              type="button"
              onClick={() => {
                setActiveFilter('all');
                setSearchQuery('');
              }}
              className="mt-3 px-3.5 py-1.5 rounded-md bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 text-xs font-medium transition-colors"
            >
              Clear Filters
            </button>
          )}
        </div>
      ) : (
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
              {filteredTasks.map((task) => {
                const isSelected = task.id === selectedTaskId;
                const isCompleted = task.status === 'completed';
                const isHighTail = task.forecast.tailRisk.isOver20Days;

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
                      <div className="text-slate-500 mt-0.5 whitespace-nowrap">{task.priority}</div>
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

                    {/* Status Badge & Row Remove */}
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
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
