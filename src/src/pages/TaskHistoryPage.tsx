import { ForecastCard } from '../components/ForecastCard';
import { PageIntro } from '../components/PageIntro';
import { TaskHistoryTable, type TaskHistoryTableProps } from '../components/TaskHistoryTable';
import type { TrackedTask } from '../estimator.js';

interface TaskHistoryPageProps {
  tableProps: TaskHistoryTableProps;
  selectedTask: TrackedTask | null;
}

export function TaskHistoryPage({ tableProps, selectedTask }: TaskHistoryPageProps) {
  return (
    <>
      <PageIntro eyebrow="Task history"
        title="See estimates alongside outcomes"
        description="Search, filter, and update tracked tasks. Select a row to inspect its forecast and reconcile the actual completion time."
      />
      <TaskHistoryTable {...tableProps} />
      {selectedTask && (
        <ForecastCard forecast={selectedTask.forecast} selectedTask={selectedTask} />
      )}
    </>
  );
}
