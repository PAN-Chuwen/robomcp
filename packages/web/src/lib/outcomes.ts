// The outcome grid of an experiment: one row per task, one column per (seed, repeat), one cell per episode.
// Repeats of a seed sit next to each other, so a seed that always fails reads as a solid block.

export interface EpisodeLike {
  id: string;
  task_key: string;
  seed: number;
  repeat_index: number;
  status: string;
  success: boolean | null;
}

export interface OutcomeColumn {
  seed: number;
  repeat: number;
  firstOfSeed: boolean; // draw a gap before it
}

export interface OutcomeRow<E extends EpisodeLike = EpisodeLike> {
  task: string;
  cells: (E | null)[]; // null: no episode for this (task, seed, repeat) — never expanded, or not listed
  successes: number;
  scored: number;
}

export interface OutcomeGrid<E extends EpisodeLike = EpisodeLike> {
  columns: OutcomeColumn[];
  rows: OutcomeRow<E>[];
}

/**
 * @param seeds     the experiment's seeds, in their order
 * @param repeats   repeats per (task, seed)
 * @param taskOrder task keys in display order (e.g. the API's per-task order); tasks only seen in episodes follow
 */
export function outcomeGrid<E extends EpisodeLike>(
  episodes: E[],
  seeds: number[],
  repeats: number,
  taskOrder: string[] = [],
): OutcomeGrid<E> {
  const columns: OutcomeColumn[] = [];
  const colOf = new Map<string, number>();
  for (const seed of seeds) {
    for (let repeat = 0; repeat < repeats; repeat++) {
      colOf.set(`${seed}:${repeat}`, columns.length);
      columns.push({ seed, repeat, firstOfSeed: repeat === 0 && columns.length > 0 });
    }
  }

  const tasks = [...taskOrder];
  for (const e of episodes) if (!tasks.includes(e.task_key)) tasks.push(e.task_key);
  const rows = new Map<string, OutcomeRow<E>>(
    tasks.map((task) => [task, { task, cells: columns.map(() => null), successes: 0, scored: 0 }]),
  );
  for (const e of episodes) {
    const col = colOf.get(`${e.seed}:${e.repeat_index}`);
    const row = rows.get(e.task_key)!;
    if (col === undefined) continue; // a seed / repeat outside the experiment's spec
    row.cells[col] = e;
    if (e.status === "succeeded" || e.status === "failed") {
      row.scored += 1;
      if (e.status === "succeeded") row.successes += 1;
    }
  }
  return { columns, rows: [...rows.values()] };
}

/** Per seed across tasks: how many scored episodes failed. Shows whether failures follow the seed (the scene). */
export function failuresBySeed(grid: OutcomeGrid): { seed: number; failed: number; scored: number }[] {
  const out = new Map<number, { seed: number; failed: number; scored: number }>();
  grid.columns.forEach((c) => out.set(c.seed, out.get(c.seed) ?? { seed: c.seed, failed: 0, scored: 0 }));
  for (const row of grid.rows) {
    row.cells.forEach((cell, i) => {
      if (!cell || (cell.status !== "succeeded" && cell.status !== "failed")) return;
      const s = out.get(grid.columns[i].seed)!;
      s.scored += 1;
      if (cell.status === "failed") s.failed += 1;
    });
  }
  return [...out.values()];
}
