// Exact nonogram solver.
//
// Reads the ten instances of a set from /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt for each one. Each puzzle is solved exactly:
//   1. Line propagation — for every row and column, a dynamic program over
//      the clue blocks counts the placements consistent with the cells
//      already known and fixes every cell that takes the same value in all
//      of them. A worklist re-analyses only lines touched by a change.
//   2. Probing — an unknown cell is tried filled and empty; a value that
//      contradicts is ruled out, and cells both trials agree on are set.
//      Probing runs only when a cheap sample shows it bites, and it stops
//      as soon as a pass fixes little.
//   3. Search — when propagation and probing stall, branch on the most
//      constrained ambiguous line (fewest placements above one). When that
//      line has few placements, try each placement in turn; otherwise
//      guess its first undecided cell, filled first, then empty.
//      Propagation runs after every guess. Backtracking is deterministic
//      and complete.
//
// Work is budgeted by puzzle size through node and work caps, never by
// the clock, so two runs on the same set produce byte-identical output.
// No clock, randomness, environment or network is read anywhere.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Placement counts are capped here: the solver only needs to tell a line
// with 2 placements from one with many, and to know that a line is
// contradictory (count 0). Capping keeps the arithmetic small and fast.
const COUNT_CAP = 1000;
// A line with at most this many placements is branched on by trying each
// placement; a line with more falls back to guessing a single cell.
const LINE_BRANCH_MAX = 16;

// A line is analysed by two dynamic programs over its clue blocks:
// pref[i][j] counts the ways to place the first j blocks inside the first
// i cells; suff[i][j] counts the ways to place blocks j..k-1 inside cells
// i..n-1. Both respect the cells already known (a known filled cell must
// be covered by a block, a known empty cell by none). From them every
// cell's possible states follow, and any cell possible in only one state
// is forced. Scratch buffers are reused across calls.
let dpPref = new Uint32Array(0);
let dpSuff = new Uint32Array(0);
let dpEmp = new Uint32Array(0);
let dpCanFill = new Uint8Array(0);

function computeDP(clues: number[], known: Int8Array, n: number): number {
  const k = clues.length;
  const stride = k + 1;
  const size = (n + 1) * stride;
  if (dpPref.length < size) {
    dpPref = new Uint32Array(size);
    dpSuff = new Uint32Array(size);
  }
  if (dpEmp.length < n + 1) dpEmp = new Uint32Array(n + 1);
  const pref = dpPref;
  const suff = dpSuff;
  const emp = dpEmp;
  pref.fill(0, 0, size);
  suff.fill(0, 0, size);
  emp[0] = 0;
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (known[i] === EMPTY ? 1 : 0);
  const at = (i: number, j: number) => i * stride + j;

  pref[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    const cellFree = known[i - 1] !== FILLED;
    pref[at(i, 0)] = cellFree ? pref[at(i - 1, 0)] : 0;
    for (let j = 1; j <= k; j++) {
      let v = cellFree ? pref[at(i - 1, j)] : 0;
      const c = clues[j - 1];
      if (i >= c) {
        const s = i - c;
        if (emp[i] - emp[s] === 0 && (s === 0 || known[s - 1] !== FILLED)) {
          const before = s === 0 ? (j === 1 ? 1 : 0) : pref[at(s - 1, j - 1)];
          v += before;
          if (v > COUNT_CAP) v = COUNT_CAP;
        }
      }
      pref[at(i, j)] = v;
    }
  }

  suff[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cellFree = known[i] !== FILLED;
    suff[at(i, k)] = cellFree ? suff[at(i + 1, k)] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = cellFree ? suff[at(i + 1, j)] : 0;
      const c = clues[j];
      if (i + c <= n) {
        const e = i + c;
        if (emp[e] - emp[i] === 0 && (e === n || known[e] !== FILLED)) {
          const after = e === n ? (j + 1 === k ? 1 : 0) : suff[at(e + 1, j + 1)];
          v += after;
          if (v > COUNT_CAP) v = COUNT_CAP;
        }
      }
      suff[at(i, j)] = v;
    }
  }
  return pref[at(n, k)];
}

function analyzeLine(
  clues: number[],
  known: Int8Array,
  n: number,
  forced: Int8Array,
): number {
  const placements = computeDP(clues, known, n);
  if (placements === 0) return 0;
  const k = clues.length;
  const stride = k + 1;
  const at = (i: number, j: number) => i * stride + j;
  if (dpCanFill.length < n) dpCanFill = new Uint8Array(n);
  const canFill = dpCanFill;
  canFill.fill(0, 0, n);
  for (let b = 0; b < k; b++) {
    const c = clues[b];
    for (let s = 0; s + c <= n; s++) {
      const e = s + c;
      if (dpEmp[e] - dpEmp[s] !== 0) continue;
      if (s !== 0 && known[s - 1] === FILLED) continue;
      if (e !== n && known[e] === FILLED) continue;
      const before = s === 0 ? (b === 0 ? 1 : 0) : dpPref[at(s - 1, b)];
      if (before === 0) continue;
      const after = e === n ? (b + 1 === k ? 1 : 0) : dpSuff[at(e + 1, b + 1)];
      if (after === 0) continue;
      for (let x = s; x < e; x++) canFill[x] = 1;
    }
  }
  for (let x = 0; x < n; x++) {
    if (known[x] === FILLED) {
      forced[x] = FILLED;
      continue;
    }
    if (known[x] === EMPTY) {
      forced[x] = EMPTY;
      continue;
    }
    let canEmpty = 0;
    for (let b = 0; b <= k; b++) {
      if (dpPref[at(x, b)] > 0 && dpSuff[at(x + 1, b)] > 0) {
        canEmpty = 1;
        break;
      }
    }
    if (canFill[x] === 1 && canEmpty === 0) forced[x] = FILLED;
    else if (canFill[x] === 0 && canEmpty === 1) forced[x] = EMPTY;
    else forced[x] = UNKNOWN;
  }
  return placements;
}

// Enumerate every valid placement of a line, in a fixed order (block
// starts ascending), up to `limit` placements. A placement assigns every
// cell of the line. Returns the placements and whether the enumeration
// was cut short.
function enumeratePlacements(
  clues: number[],
  known: Int8Array,
  n: number,
  limit: number,
): { list: Int8Array[]; truncated: boolean } {
  const placements = computeDP(clues, known, n);
  const list: Int8Array[] = [];
  if (placements === 0) return { list, truncated: false };
  const k = clues.length;
  const stride = k + 1;
  const at = (i: number, j: number) => i * stride + j;
  const cur = new Int8Array(n).fill(EMPTY);
  const place = (b: number, minStart: number): boolean => {
    if (list.length >= limit) return true;
    if (b === k) {
      list.push(cur.slice());
      return list.length >= limit;
    }
    const c = clues[b];
    for (let s = minStart; s + c <= n; s++) {
      const e = s + c;
      if (dpEmp[e] - dpEmp[s] !== 0) continue;
      if (s !== 0 && known[s - 1] === FILLED) continue;
      if (e !== n && known[e] === FILLED) continue;
      const before = s === 0 ? (b === 0 ? 1 : 0) : dpPref[at(s - 1, b)];
      if (before === 0) continue;
      const after = e === n ? (b + 1 === k ? 1 : 0) : dpSuff[at(e + 1, b + 1)];
      if (after === 0) continue;
      for (let x = s; x < e; x++) cur[x] = FILLED;
      if (place(b + 1, e + 2)) {
        for (let x = s; x < e; x++) cur[x] = EMPTY;
        return true;
      }
      for (let x = s; x < e; x++) cur[x] = EMPTY;
    }
    return false;
  };
  place(0, 0);
  return { list, truncated: placements > limit };
}

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface SearchState {
  nodes: number;
  cap: number;
  work: number;
  best: Int8Array;
  bestUnknown: number;
  // Placement counts per line, refreshed whenever the line is analysed.
  // A line's count only changes when its own cells change, so a cached
  // count stays valid until the line is analysed again.
  rowCount: Int32Array;
  colCount: Int32Array;
}

// Propagate the lines in the initial dirty set to a fixed point, queuing a
// perpendicular line whenever one of its cells is fixed. Returns 0 on
// success, 1 on contradiction.
function propagate(
  grid: Int8Array,
  puzzle: Puzzle,
  state: SearchState,
  dirtyRows: number[],
  dirtyCols: number[],
): number {
  const { width: W, height: H, rows, cols } = puzzle;
  const stack: number[] = [];
  const inStack = new Uint8Array(W + H);
  for (const y of dirtyRows) {
    stack.push(y);
    inStack[y] = 1;
  }
  for (const x of dirtyCols) {
    stack.push(H + x);
    inStack[H + x] = 1;
  }
  const knownLine = new Int8Array(Math.max(W, H));
  const forced = new Int8Array(Math.max(W, H));
  while (stack.length > 0) {
    const code = stack.pop() as number;
    inStack[code] = 0;
    const isRow = code < H;
    const lineIndex = isRow ? code : code - H;
    const n = isRow ? W : H;
    const clues = isRow ? rows[lineIndex] : cols[lineIndex];
    if (isRow) {
      knownLine.set(grid.subarray(lineIndex * W, lineIndex * W + W));
    } else {
      for (let y = 0; y < H; y++) knownLine[y] = grid[y * W + lineIndex];
    }
    state.work++;
    const count = analyzeLine(clues, knownLine, n, forced);
    if (isRow) state.rowCount[lineIndex] = count;
    else state.colCount[lineIndex] = count;
    if (count === 0) return 1;
    for (let i = 0; i < n; i++) {
      const value = forced[i];
      if (value === UNKNOWN) continue;
      const pos = isRow ? lineIndex * W + i : i * W + lineIndex;
      if (grid[pos] !== UNKNOWN) continue;
      grid[pos] = value;
      const cross = isRow ? H + i : i;
      if (inStack[cross] === 0) {
        stack.push(cross);
        inStack[cross] = 1;
      }
    }
  }
  return 0;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// A grid satisfies the puzzle when every row's and every column's runs of
// filled cells match that line's clues exactly.
function verify(grid: Int8Array, puzzle: Puzzle): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const runs: number[] = [];
  for (let y = 0; y < H; y++) {
    runs.length = 0;
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    if (!sameClues(runs, rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    runs.length = 0;
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    if (!sameClues(runs, cols[x])) return false;
  }
  return true;
}

function sameClues(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Try one value for one cell on a copy of the grid and propagate from
// that cell's row and column. Returns the propagated copy and whether it
// contradicted (1), settled (0).
function trial(
  grid: Int8Array,
  puzzle: Puzzle,
  state: SearchState,
  pos: number,
  value: number,
): { status: number; grid: Int8Array } {
  const { width: W } = puzzle;
  const child = grid.slice();
  child[pos] = value;
  const y = Math.floor(pos / W);
  const x = pos % W;
  const status = propagate(child, puzzle, state, [y], [x]);
  return { status, grid: child };
}

// One probing pass over the unknown cells: each is tried filled and
// empty. A value that contradicts is ruled out (the other trial's grid
// is adopted); cells both trials agree on are set. Returns how many
// cells the pass fixed and a status: 0 pass finished, 1 puzzle solved,
// 2 contradiction, 3 work budget spent mid-pass.
function probePass(
  grid: Int8Array,
  puzzle: Puzzle,
  state: SearchState,
  workCap: number,
): { fixed: number; status: number } {
  const { width: W } = puzzle;
  const unknownBefore = countUnknown(grid);
  for (let pos = 0; pos < grid.length; pos++) {
    if (grid[pos] !== UNKNOWN) continue;
    if (state.work > workCap) return { fixed: unknownBefore - countUnknown(grid), status: 3 };
    const a = trial(grid, puzzle, state, pos, FILLED);
    if (a.status === 0 && countUnknown(a.grid) === 0) {
      grid.set(a.grid);
      return { fixed: unknownBefore, status: verify(grid, puzzle) ? 1 : 2 };
    }
    const b = trial(grid, puzzle, state, pos, EMPTY);
    if (b.status === 0 && countUnknown(b.grid) === 0) {
      grid.set(b.grid);
      return { fixed: unknownBefore, status: verify(grid, puzzle) ? 1 : 2 };
    }
    if (a.status === 1 && b.status === 1) return { fixed: unknownBefore - countUnknown(grid), status: 2 };
    if (a.status === 1) {
      grid.set(b.grid);
    } else if (b.status === 1) {
      grid.set(a.grid);
    } else {
      const changedRows = new Set<number>();
      const changedCols = new Set<number>();
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changedRows.add(Math.floor(i / W));
          changedCols.add(i % W);
          changed = true;
        }
      }
      if (changed) {
        if (propagate(grid, puzzle, state, [...changedRows], [...changedCols]) !== 0) {
          return { fixed: unknownBefore - countUnknown(grid), status: 2 };
        }
      }
    }
  }
  return { fixed: unknownBefore - countUnknown(grid), status: 0 };
}

// Probing: for each unknown cell, try it filled and empty. A value that
// contradicts is ruled out (the other trial's grid is adopted); cells
// both trials agree on are set. Passes repeat until one moves nothing.
// The first pass runs under a small work budget and must fix a decent
// share of the unknowns, or probing stops there: on puzzles where it
// does not bite, a full probing run is wasted work. Returns 0 stuck,
// 1 solved, 2 contradiction, 3 work budget spent.
function probeGrid(
  grid: Int8Array,
  puzzle: Puzzle,
  state: SearchState,
  workCap: number,
): number {
  const unknownBefore = countUnknown(grid);
  if (unknownBefore === 0) return verify(grid, puzzle) ? 1 : 2;
  const gateCap = Math.min(workCap, state.work + 15000);
  let r = probePass(grid, puzzle, state, gateCap);
  if (r.status === 1) return 1;
  if (r.status === 2) return 2;
  if (r.fixed * 100 < unknownBefore) return 0;
  for (;;) {
    if (countUnknown(grid) === 0) return verify(grid, puzzle) ? 1 : 2;
    r = probePass(grid, puzzle, state, workCap);
    if (r.status === 1) return 1;
    if (r.status === 2) return 2;
    if (r.status === 3) return 3;
    if (r.fixed === 0) return 0;
  }
}

// Depth-first search with propagation at every node. Returns true when a
// verified solution was found in `grid`; false on contradiction or when
// the node budget ran out (in which case state.best holds the most
// complete grid seen, to be written as the answer anyway).
function search(
  grid: Int8Array,
  puzzle: Puzzle,
  state: SearchState,
  dirtyRows: number[],
  dirtyCols: number[],
): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  state.nodes++;
  if (state.nodes > state.cap) return false;
  if (propagate(grid, puzzle, state, dirtyRows, dirtyCols) !== 0) return false;
  const unknown = countUnknown(grid);
  if (unknown === 0) return verify(grid, puzzle);
  if (unknown < state.bestUnknown) {
    state.bestUnknown = unknown;
    state.best.set(grid);
  }
  // Branch on the most constrained ambiguous line: fewest placements
  // above one. Ties keep the earliest line, so the order is fixed.
  let branchRow = true;
  let branchLine = -1;
  let branchCount = COUNT_CAP + 1;
  for (let y = 0; y < H; y++) {
    const c = state.rowCount[y];
    if (c > 1 && c < branchCount) {
      branchRow = true;
      branchLine = y;
      branchCount = c;
    }
  }
  for (let x = 0; x < W; x++) {
    const c = state.colCount[x];
    if (c > 1 && c < branchCount) {
      branchRow = false;
      branchLine = x;
      branchCount = c;
    }
  }
  if (branchLine < 0) return false;

  if (branchCount <= LINE_BRANCH_MAX) {
    const n = branchRow ? W : H;
    const clues = branchRow ? rows[branchLine] : cols[branchLine];
    const known = new Int8Array(n);
    if (branchRow) {
      known.set(grid.subarray(branchLine * W, branchLine * W + W));
    } else {
      for (let y = 0; y < H; y++) known[y] = grid[y * W + branchLine];
    }
    const { list, truncated } = enumeratePlacements(clues, known, n, LINE_BRANCH_MAX);
    if (!truncated && list.length > 1) {
      for (const placement of list) {
        const child = grid.slice();
        const childDirtyRows: number[] = [];
        const childDirtyCols: number[] = [];
        if (branchRow) {
          childDirtyRows.push(branchLine);
          for (let x = 0; x < W; x++) {
            if (child[branchLine * W + x] !== placement[x]) {
              child[branchLine * W + x] = placement[x];
              childDirtyCols.push(x);
            }
          }
        } else {
          childDirtyCols.push(branchLine);
          for (let y = 0; y < H; y++) {
            if (child[y * W + branchLine] !== placement[y]) {
              child[y * W + branchLine] = placement[y];
              childDirtyRows.push(y);
            }
          }
        }
        if (search(child, puzzle, state, childDirtyRows, childDirtyCols)) {
          grid.set(child);
          return true;
        }
        if (state.nodes > state.cap) return false;
      }
      return false;
    }
    // The line has more placements than the enumeration found: fall
    // through to guessing a single cell of it.
  }

  // Guessing fallback: the first undecided cell of the branch line,
  // filled first, then empty.
  const n = branchRow ? W : H;
  const clues = branchRow ? rows[branchLine] : cols[branchLine];
  const known = new Int8Array(n);
  if (branchRow) {
    known.set(grid.subarray(branchLine * W, branchLine * W + W));
  } else {
    for (let y = 0; y < H; y++) known[y] = grid[y * W + branchLine];
  }
  const forced = new Int8Array(n);
  analyzeLine(clues, known, n, forced);
  let cell = -1;
  for (let i = 0; i < n; i++) {
    if (forced[i] === UNKNOWN) {
      cell = i;
      break;
    }
  }
  if (cell < 0) return false;
  const pos = branchRow ? branchLine * W + cell : cell * W + branchLine;
  for (const guess of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[pos] = guess;
    const childRows = branchRow ? [branchLine] : [cell];
    const childCols = branchRow ? [cell] : [branchLine];
    if (search(child, puzzle, state, childRows, childCols)) {
      grid.set(child);
      return true;
    }
    if (state.nodes > state.cap) return false;
  }
  return false;
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]));
  return { id, width, height, rows, cols };
}

function parseClue(line: string): number[] {
  const trimmed = (line ?? '').trim();
  if (trimmed === '' || trimmed === '0') return [];
  return trimmed.split(/\s+/).map(Number);
}

function solvePuzzle(puzzle: Puzzle): { grid: Int8Array; solved: boolean; nodes: number; work: number } {
  const cells = puzzle.width * puzzle.height;
  const grid = new Int8Array(cells);
  const state: SearchState = {
    nodes: 0,
    cap: 600 + Math.floor(cells / 8),
    work: 0,
    best: new Int8Array(cells),
    bestUnknown: cells + 1,
    rowCount: new Int32Array(puzzle.height).fill(-1),
    colCount: new Int32Array(puzzle.width).fill(-1),
  };
  const allRows: number[] = [];
  const allCols: number[] = [];
  for (let y = 0; y < puzzle.height; y++) allRows.push(y);
  for (let x = 0; x < puzzle.width; x++) allCols.push(x);
  let solved = false;
  if (propagate(grid, puzzle, state, allRows, allCols) === 0) {
    if (countUnknown(grid) === 0) {
      solved = verify(grid, puzzle);
    } else {
      // Probing first: on puzzles where it bites it settles nearly
      // everything, and the search after it is short.
      const probeCap = state.work + cells * 60;
      const probeStatus = probeGrid(grid, puzzle, state, probeCap);
      if (probeStatus === 1) solved = true;
      else if (probeStatus === 2) solved = false;
      if (!solved) {
        const unknown = countUnknown(grid);
        if (unknown < state.bestUnknown) {
          state.bestUnknown = unknown;
          state.best.set(grid);
        }
        solved = search(grid, puzzle, state, allRows, allCols);
      }
    }
  }
  if (solved) return { grid, solved: true, nodes: state.nodes, work: state.work };
  const best = state.bestUnknown <= cells ? state.best : grid;
  return { grid: best, solved: false, nodes: state.nodes, work: state.work };
}

function render(grid: Int8Array, puzzle: Puzzle): string {
  const { width: W, height: H } = puzzle;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) line += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(line);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    puzzles.push(parsePuzzle(id, text));
  }
  // Small puzzles first: they are cheap, while the large ones get the
  // bulk of the effort.
  puzzles.sort((a, b) => a.width * a.height - b.width * b.height);
  for (const puzzle of puzzles) {
    let grid: Int8Array;
    let solved = false;
    let nodes = 0;
    let work = 0;
    try {
      const result = solvePuzzle(puzzle);
      grid = result.grid;
      solved = result.solved;
      nodes = result.nodes;
      work = result.work;
    } catch {
      grid = new Int8Array(puzzle.width * puzzle.height);
    }
    mkdirSync(join(outputDir, puzzle.id), { recursive: true });
    writeFileSync(join(outputDir, puzzle.id, 'solution.txt'), render(grid, puzzle));
    process.stderr.write(
      `${puzzle.id} ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${nodes} work=${work}\n`,
    );
  }
}

main();
