import { useCallback, useEffect, useState } from 'react';
import {
  completeTask, deleteTask, fetchAssignees, fetchSummary, fetchTasks, reopenTask,
} from '../api';
import type { TrackedTask } from '../estimator.js';
import type { TaskFilter, TaskHistoryTableProps } from '../components/TaskHistoryTable';

const PAGE_SIZE = 25;

// Each request owns its error. Ignore old responses after a query change or refresh.
function useResource<T>(load: () => Promise<T>, refreshKey: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let current = true;
    setLoading(true);
    load().then(result => {
      if (!current) return;
      setData(result);
      setError(null);
    }).catch(err => {
      if (current) setError(err instanceof Error ? err.message : 'Request failed');
    }).finally(() => {
      if (current) setLoading(false);
    });
    return () => { current = false; };
  }, [load, refreshKey]);

  return { data, error, loading };
}

export function useTasks() {
  const [refreshKey, setRefreshKey] = useState(0);
  const [page, setPage] = useState(1);
  const [activeFilter, setFilter] = useState<TaskFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [search, setSearch] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    if (searchQuery === search) return;
    const timer = window.setTimeout(() => {
      setSearch(searchQuery);
      setPage(1);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [searchQuery, search]);

  const loadPage = useCallback(() => fetchTasks({
    page, pageSize: PAGE_SIZE, status: activeFilter, search,
  }), [page, activeFilter, search]);
  const summary = useResource(fetchSummary, refreshKey);
  const assignees = useResource(fetchAssignees, refreshKey);
  const history = useResource(loadPage, refreshKey);
  const tasks = history.data?.items ?? [];
  const selectedTask = tasks.find(task => task.id === selectedId) ?? tasks[0] ?? null;

  function refresh() {
    setRefreshKey(key => key + 1);
  }

  function onSaved(task: TrackedTask) {
    setSelectedId(task.id);
    setPage(1);
    setFilter('all');
    setSearchQuery('');
    setSearch('');
    refresh();
  }

  async function updateTask(action: () => Promise<unknown>, message: string) {
    try {
      await action();
      refresh();
    } catch (err) {
      setActionError(err instanceof Error ? `${message}: ${err.message}` : message);
    }
  }

  const tableProps: TaskHistoryTableProps = {
    tasks,
    total: history.data?.total ?? 0,
    page,
    pageSize: PAGE_SIZE,
    counts: history.data?.counts ?? { all: 0, in_progress: 0, completed: 0, tail_risk: 0 },
    activeFilter,
    searchQuery,
    loading: history.loading,
    selectedTaskId: selectedTask?.id ?? null,
    onFilterChange: filter => {
      setFilter(filter);
      setPage(1);
    },
    onSearchChange: setSearchQuery,
    onPageChange: setPage,
    onSelectTask: task => setSelectedId(task.id),
    onMarkResolved: (id, time) => void updateTask(() => completeTask(id, time), 'Could not complete task'),
    onReopenTask: id => void updateTask(() => reopenTask(id), 'Could not reopen task'),
    onDeleteTask: id => void updateTask(() => deleteTask(id), 'Could not delete task'),
    onRefresh: refresh,
  };

  return {
    summary: summary.data,
    loadingSummary: summary.loading,
    assignees: assignees.data ?? [],
    tableProps,
    selectedTask,
    onSaved,
    refresh,
    loadErrors: [
      summary.error && `Summary: ${summary.error}`,
      assignees.error && `Assignees: ${assignees.error}`,
      history.error && `Task history: ${history.error}`,
    ].filter(Boolean),
    actionError,
    dismissActionError: () => setActionError(null),
  };
}
