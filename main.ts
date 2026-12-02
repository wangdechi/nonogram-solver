// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program answers 10 puzzles in a set, within 60 seconds total, deterministically.
//
// Strategy:
//  1. Exact: line solving (DP over each row/column) to a fixed point, then probing
//     (try each unknown cell both ways), then depth-first search with line solving
//     at every node. Solves the small and medium puzzles outright.
//  2. Local search: for puzzles the exact search cannot finish, min-conflicts with
//     a min-flips energy (fast incremental delta via forward/backward DP tables),
//     plus restarts. Any grid that satisfies every clue scores 1000; anything else 0.
//
// Determinism: a seeded PRNG drives every random choice, and every budget is counted
// in work units (line solves / moves), never in wall-clock time, so two runs write
// the same bytes. A wall-clock safety valve only stops work that would otherwise
// overrun the 60 s limit, and only after the deterministic budgets (sized to finish
// well inside it) have been spent.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/** Deterministic PRNG (mulberry32). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function (): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Solve one line exactly: `line` (cells) against `clue`. Every arrangement of the
 * blocks consistent with the line is weighed; the cells every arrangement agrees on
 * are written into `out`. Returns false when no arrangement fits (contradiction).
 * Forward/backward DP over block placements.
 */
export function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0,i). bwd[j*(L+2)+i]: blocks j..k-1 fit in [i,L).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Whether a grid with no unknown cell satisfies every clue. */
export function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineClue = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  }
  const colBuf: number[] = new Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    if (!same(lineClue(colBuf), cols[x]!)) return false;
  }
  return true;
}

export type SolveStatus = 'solved' | 'stuck' | 'contradiction';

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty lines
 * given (all of them by default). Returns status and the line solves spent; it stops
 * at `budget` with status 'stuck'.
 */
export function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  budget = Infinity,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): { status: SolveStatus; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
): { grid: Int8Array; status: SolveStatus; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell tried
 * filled and empty; a value that contradicts is ruled out (the other set), the cells
 * both trials agree on are set, until a full pass moves nothing.
 */
export function probe(puzzle: Puzzle, grid: Int8Array, budget = Infinity): { status: SolveStatus; work: number } {
  let work = 0;
  let r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
function branchCell(puzzle: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search for the puzzle's solutions: at most `limit` of them, within
 * `budget` line solves. Returns solutions, work spent, and whether the whole tree
 * was searched (or `limit` solutions found) within the budget.
 */
export function search(
  puzzle: Puzzle,
  opts: { limit?: number; budget?: number; probing?: boolean; start?: Int8Array | null } = {},
): { solutions: Int8Array[]; work: number; complete: boolean } {
  const { limit = 1, budget = Infinity, probing = false, start = null } = opts;
  const solutions: Int8Array[] = [];
  let work = 0;
  let out = false;
  const settle = (grid: Int8Array): SolveStatus => {
    const r = probing ? probe(puzzle, grid, budget - work) : lineSolve(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid: Int8Array): void => {
    if (out || solutions.length >= limit) return;
    const status = settle(grid);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      solutions.push(grid);
      return;
    }
    const cell = branchCell(puzzle, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g);
      if (out || solutions.length >= limit) return;
    }
  };
  visit(start ? start.slice() : new Int8Array(puzzle.width * puzzle.height));
  return { solutions, work, complete: !out };
}

// ---------------------------------------------------------------------------
// Local search (min-conflicts) for puzzles the exact search cannot finish.
// Energy = sum over rows and columns of the minimum flips to satisfy the clue.
// A Line keeps forward/backward DP tables so the energy change of flipping one
// cell is computed in O(k * block length) instead of re-solving the whole line.
// ---------------------------------------------------------------------------

/** One line (row or column) with min-flips DP tables for fast flip deltas. */
class CostLine {
  v: Uint8Array;
  clue: number[];
  L: number;
  k: number;
  fwd: Float64Array;
  bwd: Float64Array;
  pref: Float64Array;
  cost: number;

  constructor(values: Uint8Array, clue: number[]) {
    this.v = values;
    this.clue = clue;
    this.L = values.length;
    this.k = clue.length;
    this.fwd = new Float64Array((this.k + 1) * (this.L + 1));
    this.bwd = new Float64Array((this.k + 1) * (this.L + 1));
    this.pref = new Float64Array(this.L + 1);
    this.cost = 0;
    this.recompute();
  }

  ones(a: number, b: number): number {
    return this.pref[b]! - this.pref[a]!;
  }

  recompute(): void {
    const { v, clue, L, k, fwd, bwd, pref } = this;
    const INF = 1e9;
    const W = L + 1;
    for (let i = 0; i < L; i++) pref[i + 1] = pref[i]! + v[i]!;
    for (let i = 0; i <= L; i++) fwd[i] = this.ones(0, i);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      fwd[j * W] = INF;
      for (let i = 1; i <= L; i++) {
        let best = fwd[j * W + i - 1]! + v[i - 1]!;
        const s = i - len;
        if (s >= 0) {
          const blockCost = len - this.ones(s, i);
          const base = j === 1 ? fwd[s]! : s >= 1 ? fwd[(j - 1) * W + s - 1]! + v[s - 1]! : INF;
          const cand = base + blockCost;
          if (cand < best) best = cand;
        }
        fwd[j * W + i] = best;
      }
    }
    for (let i = 0; i <= L; i++) bwd[k * W + i] = this.ones(i, L);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      bwd[j * W + L] = INF;
      for (let i = L - 1; i >= 0; i--) {
        let best = bwd[j * W + i + 1]! + v[i]!;
        const e = i + len;
        if (e <= L) {
          const blockCost = len - this.ones(i, e);
          const base = j === k - 1 ? bwd[k * W + e]! : e < L ? bwd[(j + 1) * W + e + 1]! + v[e]! : INF;
          const cand = base + blockCost;
          if (cand < best) best = cand;
        }
        bwd[j * W + i] = best;
      }
    }
    this.cost = fwd[k * W + L]!;
  }

  /**
   * Change in this line's min-flips cost if cell c is flipped. The new cost is the
   * min over target arrangements where c is empty and where c is filled; both are
   * considered, since flipping c does not force its value in the optimal target.
   */
  deltaFlip(c: number): number {
    const { v, clue, L, k, fwd, bwd } = this;
    const W = L + 1;
    const INF = 1e9;
    let costA0 = INF;
    for (let j = 0; j <= k; j++) {
      const cand = fwd[j * W + c]! + bwd[j * W + c + 1]!;
      if (cand < costA0) costA0 = cand;
    }
    let costA1 = INF;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const sMin = Math.max(0, c - len + 1);
      const sMax = Math.min(c, L - len);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + len;
        let pre: number;
        if (j === 0) pre = this.ones(0, s);
        else if (s >= 1) pre = fwd[j * W + s - 1]! + v[s - 1]!;
        else continue;
        const blockCost = len - this.ones(s, e) + (v[c] === 0 ? -1 : 1);
        let suf: number;
        if (j === k - 1) suf = bwd[k * W + e]!;
        else if (e < L) suf = bwd[(j + 1) * W + e + 1]! + v[e]!;
        else continue;
        const cand = pre + blockCost + suf;
        if (cand < costA1) costA1 = cand;
      }
    }
    const newCost = v[c] === 0 ? Math.min(costA0 + 1, costA1) : Math.min(costA0, costA1);
    return newCost - this.cost;
  }
}

/**
 * Min-conflicts: start from a random grid, repeatedly pick a violated line and flip
 * the cell in it that most reduces the total energy (random tie-break, occasional
 * noise move). Deterministic for a fixed seed and move budget. Returns a solved
 * grid (0/1) or null.
 */
function minConflicts(puzzle: Puzzle, seed: number, maxMoves: number): Int8Array | null {
  const { width: W, height: H } = puzzle;
  const rng = mulberry32(seed);
  const grid = new Uint8Array(W * H);
  const colGrid = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) grid[i] = rng() < 0.5 ? 1 : 0;
  for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) colGrid[x * H + y] = grid[y * W + x]!;
  const rowLines: CostLine[] = [];
  const colLines: CostLine[] = [];
  for (let y = 0; y < H; y++) rowLines.push(new CostLine(grid.subarray(y * W, (y + 1) * W), puzzle.rows[y]!));
  for (let x = 0; x < W; x++) colLines.push(new CostLine(colGrid.subarray(x * H, (x + 1) * H), puzzle.cols[x]!));
  let E = 0;
  for (const l of rowLines) E += l.cost;
  for (const l of colLines) E += l.cost;
  let bestE = E;
  let sinceBest = 0;
  for (let move = 0; move < maxMoves; move++) {
    if (E === 0) {
      const out = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) out[i] = grid[i] === 1 ? FILLED : EMPTY;
      return out;
    }
    let isRow: boolean | undefined;
    let idx = -1;
    for (let tries = 0; tries < 20; tries++) {
      if (rng() < 0.5) {
        idx = (rng() * H) | 0;
        if (rowLines[idx]!.cost > 0) {
          isRow = true;
          break;
        }
      } else {
        idx = (rng() * W) | 0;
        if (colLines[idx]!.cost > 0) {
          isRow = false;
          break;
        }
      }
    }
    if (isRow === undefined) {
      isRow = rng() < 0.5;
      idx = isRow ? (rng() * H) | 0 : (rng() * W) | 0;
    }
    let bestDelta = Infinity;
    let bestCell = -1;
    if (isRow) {
      const y = idx;
      for (let x = 0; x < W; x++) {
        const d = rowLines[y]!.deltaFlip(x) + colLines[x]!.deltaFlip(y);
        if (d < bestDelta || (d === bestDelta && rng() < 0.5)) {
          bestDelta = d;
          bestCell = x;
        }
      }
      if (rng() < 0.02) {
        bestCell = (rng() * W) | 0;
        bestDelta = rowLines[y]!.deltaFlip(bestCell) + colLines[bestCell]!.deltaFlip(y);
      }
      const x = bestCell;
      grid[y * W + x]! ^= 1;
      colGrid[x * H + y]! ^= 1;
      rowLines[y]!.recompute();
      colLines[x]!.recompute();
      E += bestDelta;
    } else {
      const x = idx;
      for (let y = 0; y < H; y++) {
        const d = colLines[x]!.deltaFlip(y) + rowLines[y]!.deltaFlip(x);
        if (d < bestDelta || (d === bestDelta && rng() < 0.5)) {
          bestDelta = d;
          bestCell = y;
        }
      }
      if (rng() < 0.02) {
        bestCell = (rng() * H) | 0;
        bestDelta = colLines[x]!.deltaFlip(bestCell) + rowLines[bestCell]!.deltaFlip(x);
      }
      const y = bestCell;
      grid[y * W + x]! ^= 1;
      colGrid[x * H + y]! ^= 1;
      rowLines[y]!.recompute();
      colLines[x]!.recompute();
      E += bestDelta;
    }
    if (E < bestE) {
      bestE = E;
      sinceBest = 0;
    } else {
      sinceBest++;
    }
    if (sinceBest > 20000) {
      for (let t = 0; t < 30; t++) {
        const x = (rng() * W) | 0;
        const y = (rng() * H) | 0;
        grid[y * W + x]! ^= 1;
        colGrid[x * H + y]! ^= 1;
        rowLines[y]!.recompute();
        colLines[x]!.recompute();
      }
      E = 0;
      for (const l of rowLines) E += l.cost;
      for (const l of colLines) E += l.cost;
      sinceBest = 0;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const START = Date.now();
const WALL_LIMIT_MS = 52000;

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) {
      const c = grid[y * puzzle.width + x]!;
      s += c === FILLED ? '#' : '.';
    }
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

/**
 * Solve one puzzle: exact (line solving, probing, DFS) first; if that cannot
 * finish within its budget, min-conflicts local search. Returns a grid, or null
 * when nothing was found (caller writes an all-empty grid, a valid 0-point answer).
 *
 * Budgets are counted in work units (line solves / moves), never wall-clock time,
 * so two runs write the same bytes. Large puzzles (many unknowns left after
 * probing) fail the exact search fast instead of burning the whole budget on a
 * tree that will not finish.
 */
function solveOne(puzzle: Puzzle, index: number): Int8Array | null {
  const t0 = Date.now();
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const r0 = lineSolve(puzzle, grid);
  if (r0.status === 'solved') {
    console.error(`puzzle ${index}: lineSolve solved, work=${r0.work}, ${Date.now() - t0}ms`);
    return grid;
  }
  const cells = puzzle.width * puzzle.height;
  // Probing is decisive on small/medium puzzles but spends a whole pass (~40k
  // line solves) on large ones for almost no progress, so skip it there.
  let r1work = 0;
  if (cells <= 2500) {
    const r1 = probe(puzzle, grid, 150000);
    r1work = r1.work;
    if (r1.status === 'solved') {
      console.error(`puzzle ${index}: probe solved, work=${r1.work}, ${Date.now() - t0}ms`);
      return grid;
    }
  }
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
  const small = unknowns < 300;
  const searchBudget = small ? 100000 : 3000;
  const r2 = search(puzzle, { limit: 1, budget: searchBudget, probing: true, start: grid });
  if (r2.solutions.length > 0) {
    console.error(`puzzle ${index}: search solved, work=${r2.work}, ${Date.now() - t0}ms`);
    return r2.solutions[0]!;
  }
  console.error(`puzzle ${index}: exact stuck (probe work=${r1work}, search work=${r2.work}, unknowns=${unknowns}), trying local search`);
  const moves = 20000;
  const g = minConflicts(puzzle, 1000 + index * 7919, moves);
  if (g) {
    console.error(`puzzle ${index}: local search solved, ${Date.now() - t0}ms`);
    return g;
  }
  console.error(`puzzle ${index}: unsolved after local search, ${Date.now() - t0}ms`);
  return null;
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    let solved: Int8Array | null = null;
    if (Date.now() - START < WALL_LIMIT_MS) {
      solved = solveOne(puzzle, i);
    } else {
      console.error(`puzzle ${i} (${id}): wall limit reached, writing empty grid`);
    }
    const out = solved ?? new Int8Array(puzzle.width * puzzle.height);
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, out));
  }
  console.error(`done in ${Date.now() - START}ms`);
}

main();
