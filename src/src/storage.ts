import { createSeedTasks, type TrackedTask } from './estimator.js';

export const STORAGE_KEY = 'itde_tracked_tasks_v1';

export interface StorageStatus {
  available: boolean;
  lastSavedUtc: string | null;
}

export function loadTrackedTasks(): { tasks: TrackedTask[]; available: boolean } {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      const seeded = createSeedTasks();
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(seeded));
      return { tasks: seeded, available: true };
    }
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return { tasks: parsed as TrackedTask[], available: true };
    }
    const seeded = createSeedTasks();
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(seeded));
    return { tasks: seeded, available: true };
  } catch {
    return { tasks: createSeedTasks(), available: false };
  }
}

export function saveTrackedTasks(tasks: TrackedTask[]): StorageStatus {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(tasks));
    return { available: true, lastSavedUtc: new Date().toISOString() };
  } catch {
    return { available: false, lastSavedUtc: null };
  }
}

export function resetDemoTasks(): { tasks: TrackedTask[]; status: StorageStatus } {
  const seeded = createSeedTasks();
  const status = saveTrackedTasks(seeded);
  return { tasks: seeded, status };
}
