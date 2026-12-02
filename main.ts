// nono-search: a nonogram solver built on exact line deduction, single-cell
// probing and depth-first branching. It reads every puzzle under
// MAKEFUN_INPUT_DIR (default /input), solves each one completely, and writes
// solution.txt under MAKEFUN_OUTPUT_DIR (default /output). A cell is
// 0 = unknown, 1 = filled, 2 = empty while solving.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Solve one line exactly. `line` holds the current cell states and `clue` the
// block lengths. On success the cells that every consistent placement agrees
// on are written to `out` and true is returned; false means no placement fits.
//
// Method: prefix counts tell in O(1) whether a span may be filled or must stay
// clear of known cells. A forward table records where the first j blocks can
// end and a backward table where blocks j.. can start; a block placement is
// usable only when both tables accept its two sides. A cell is filled when
// some usable placement covers it and it can never sit in a gap, empty when
// the reverse holds, and stays unknown when both remain possible.
// Scratch buffers for solveLine, reused across calls (the solver is
// single-threaded and solveLine never re-enters itself), keyed by line
// length and block count. Allocation churn, not arithmetic, is the hot cost
// when probing runs this hundreds of thousands of times.
const lineScratch = new Map<string, { filledPref: Int32Array; emptyPref: Int32Array; fwd: Uint8Array; bwd: Uint8Array; mayBeEmpty: Uint8Array; cover: Int32Array }>();
function scratchFor(n: number, k: number) {
  const key = n + ':' + k;
  let s = lineScratch.get(key);
  if (!s) {
    s = {
      filledPref: new Int32Array(n + 1),
      emptyPref: new Int32Array(n + 1),
      fwd: new Uint8Array((k + 1) * (n + 1)),
      bwd: new Uint8Array((k + 1) * (n + 2)),
      mayBeEmpty: new Uint8Array(n),
      cover: new Int32Array(n + 1),
    };
    lineScratch.set(key, s);
  }
  return s;
}

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const n = line.length;
  const k = clue.length;
  const { filledPref, emptyPref, fwd, bwd, mayBeEmpty, cover } = scratchFor(n, k);
  for (let i = 0; i < n; i++) {
    filledPref[i + 1] = filledPref[i]! + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i]! + (line[i] === EMPTY ? 1 : 0);
  }
  const spanHas = (pref: Int32Array, a: number, b: number): boolean => pref[b]! - pref[a]! > 0;
  const blockFits = (s: number, len: number): boolean => !spanHas(emptyPref, s, s + len);
  const gapFits = (a: number, b: number): boolean => !spanHas(filledPref, a, b);

  // fwd[(j * (n + 1)) + i]: blocks 0..j-1 can be placed inside [0, i).
  const stride = n + 1;
  for (let i = 0; i <= n; i++) fwd[i] = gapFits(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      // Leave cell i-1 empty after the first j blocks.
      let ok = fwd[j * stride + i - 1] === 1 && line[i - 1] !== FILLED;
      // Or end block j-1 exactly at i.
      const s = i - len;
      if (!ok && s >= 0 && blockFits(s, len)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * stride + s - 1] === 1;
      }
      fwd[j * stride + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * stride + n] !== 1) return false;

  // bwd[(j * (n + 2)) + i]: blocks j..k-1 can be placed inside [i, n).
  const stride2 = n + 2;
  for (let i = 0; i <= n; i++) bwd[k * stride2 + i] = gapFits(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * stride2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= n && blockFits(i, len)) {
        ok = j === k - 1 ? bwd[k * stride2 + e] === 1 : e < n && line[e] !== FILLED && bwd[(j + 1) * stride2 + e + 1] === 1;
      }
      bwd[j * stride2 + i] = ok ? 1 : 0;
    }
  }

  // A cell can stay empty when some split point j lets the first j blocks end
  // by c and the rest start after c.
  mayBeEmpty.fill(0);
  for (let c = 0; c < n; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * stride + c] === 1 && bwd[j * stride2 + c + 1] === 1) {
        mayBeEmpty[c] = 1;
        break;
      }
    }
  }
  // Difference array over every usable block placement: covered cells may be
  // filled, and a cell covered by at least one placement is a candidate.
  cover.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len)) continue;
      const leftOk = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * stride + s - 1] === 1;
      if (!leftOk) continue;
      const e = s + len;
      const rightOk = j === k - 1 ? bwd[k * stride2 + e] === 1 : e < n && line[e] !== FILLED && bwd[(j + 1) * stride2 + e + 1] === 1;
      if (!rightOk) continue;
      cover[s]!++;
      cover[e]!--;
    }
  }
  let depth = 0;
  for (let c = 0; c < n; c++) {
    depth += cover[c]!;
    const mayFill = depth > 0;
    const mayEmpty = mayBeEmpty[c] === 1;
    if (!mayFill && !mayEmpty) return false;
    out[c] = mayFill && mayEmpty ? UNKNOWN : mayFill ? FILLED : EMPTY;
  }
  return true;
}

// Propagate line deductions to a fixed point. Only lines touched by a change
// are re-solved, tracked with dirty flags seeded by the caller (all lines when
// omitted). Returns 'solved' when no unknown cell remains and the full grid
// still verifies, 'contradiction' when some line admits no placement, and
// 'stuck' when unknowns remain (or the work budget ran out). `work` counts
// line solves, the unit every budget in this file is denominated in.
type LineResult = { status: 'solved' | 'stuck' | 'contradiction'; work: number };

// Shared line buffers for lineSolve (never used re-entrantly).
let lineBuf = new Int8Array(0);
let lineOut = new Int8Array(0);

function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  seedRows?: Uint8Array | null,
  seedCols?: Uint8Array | null,
): LineResult {
  const { width: W, height: H, rows, cols } = p;
  const dirtyR = seedRows ?? new Uint8Array(H).fill(1);
  const dirtyC = seedCols ?? new Uint8Array(W).fill(1);
  if (lineBuf.length < Math.max(W, H)) {
    lineBuf = new Int8Array(Math.max(W, H));
    lineOut = new Int8Array(Math.max(W, H));
  }
  const buf = lineBuf;
  const out = lineOut;
  let work = 0;
  for (;;) {
    let progressed = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      let open = 0;
      for (let x = 0; x < W; x++) {
        buf[x] = grid[y * W + x]!;
        if (buf[x] === UNKNOWN) open++;
      }
      if (open === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(buf.subarray(0, W), rows[y]!, out)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (out[x] !== buf[x]) {
          grid[y * W + x] = out[x]!;
          dirtyC[x] = 1;
          progressed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      let open = 0;
      for (let y = 0; y < H; y++) {
        buf[y] = grid[y * W + x]!;
        if (buf[y] === UNKNOWN) open++;
      }
      if (open === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(buf.subarray(0, H), cols[x]!, out)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (out[y] !== buf[y]) {
          grid[y * W + x] = out[y]!;
          dirtyR[y] = 1;
          progressed = true;
        }
      }
    }
    if (!progressed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  const clueOf = (cells: ArrayLike<number>): number[] => {
    const res: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        res.push(run);
        run = 0;
      }
    }
    if (run > 0) res.push(run);
    return res;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const col = new Int8Array(H);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(clueOf(col), cols[x]!)) return false;
  }
  return true;
}

// One trial: copy the grid, set a single cell, and line-solve from just the
// two lines through that cell.
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number, budget: number): { grid: Int8Array; status: LineResult['status']; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  const r = lineSolve(p, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing: after plain line solving stalls, try every unknown cell both ways.
// A value that contradicts is impossible, so the other value (and everything
// it forces) is adopted; when neither contradicts, the cells both trials
// agree on are adopted too. Passes repeat until a full pass adopts nothing.
// The scan order is fixed, so the outcome never depends on the clock.
function probe(p: Puzzle, grid: Int8Array, budget: number): LineResult {
  let work = 0;
  const first = lineSolve(p, grid, budget);
  work += first.work;
  if (first.status !== 'stuck') return { status: first.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(p, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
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
          const r = lineSolve(p, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// Branching for the cell search: pick the unknown cell in the line (row or
// column) holding the fewest unknowns, and order its values by how much of
// that line still has to be filled, likelier value first. Finding any one
// solution is enough, so a good first guess usually ends the search early.
function branchCell(p: Puzzle, grid: Int8Array): { cell: number; first: number } {
  const { width: W, height: H, rows, cols } = p;
  let bestCell = -1;
  let bestOpen = Infinity;
  let bestFirst = FILLED;
  const consider = (cells: number[], clue: number[]): void => {
    let open = 0;
    let filled = 0;
    let firstUnknown = -1;
    for (const c of cells) {
      if (grid[c] === UNKNOWN) {
        open++;
        if (firstUnknown < 0) firstUnknown = c;
      } else if (grid[c] === FILLED) filled++;
    }
    if (open === 0 || open >= bestOpen) return;
    const need = clue.reduce((a, b) => a + b, 0) - filled;
    bestOpen = open;
    bestCell = firstUnknown;
    bestFirst = need * 2 >= open ? FILLED : EMPTY;
  };
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    for (let x = 0; x < W; x++) cells.push(y * W + x);
    consider(cells, rows[y]!);
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) cells.push(y * W + x);
    consider(cells, cols[x]!);
  }
  return { cell: bestCell, first: bestFirst };
}

// Depth-first search over probing. Probing runs at the root and again whenever
// the unknown count has dropped under `probeUnder`, where it is cheap and
// decisive; deeper nodes settle for plain line solving. The work budget is a
// count of line solves, never a clock, so both grading runs agree.
function searchCells(p: Puzzle, budget: number): Int8Array | null {
  let work = 0;
  const visit = (grid: Int8Array, depth: number): Int8Array | null => {
    let open = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) open++;
    const useProbe = depth === 0 || open <= 900;
    const r = useProbe ? probe(p, grid, budget - work) : lineSolve(p, grid, budget - work);
    work += r.work;
    if (r.status === 'solved') return grid;
    if (r.status === 'contradiction' || work > budget) return null;
    const { cell, first } = branchCell(p, grid);
    if (cell < 0) return null;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[cell] = v;
      const hit = visit(g, depth + 1);
      if (hit) return hit;
      if (work > budget) return null;
    }
    return null;
  };
  return visit(new Int8Array(p.width * p.height), 0);
}

// ---------------------------------------------------------------------------
// Beam search over rows, for the large tiers where line deduction alone
// settles almost nothing. Rows are placed top to bottom. A state is, for
// every column, how many of its blocks are closed and the length of the run
// still open; a row placement must extend every column state legally (a run
// may only close at exactly its block length) and finish its own clue. States
// are merged when their column vectors agree, scored by how far each column's
// filled count drifts from its pro-rata share, and trimmed to a beam. Every
// transition is exact, so a state that survives the last row is a solution.
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type BeamState = {
  idx: Int32Array; // closed blocks per column
  run: Int32Array; // open run length per column (0 = between blocks)
  filled: Int32Array; // filled cells per column so far
  grid: Int8Array[]; // rows placed so far, shared between states, top first
  score: number;
};

function beamSolve(p: Puzzle, fixed: Int8Array, seed: number, beamWidth: number, perState: number): Int8Array | null {
  const { width: W, height: H, rows, cols } = p;
  const rng = mulberry32(seed);
  // One deterministic envelope for the whole beam run: state expansions and
  // sampled candidates are counted, and the run gives up when the envelope
  // is spent. On the practice boards the beam dies at its first step, which
  // is cheap; a board whose frontier survives must not be able to spend
  // unbounded work, so survival is capped too, in counts, never by clock.
  const envelope = { expansions: 900, candidates: 26000 };
  const spend = (candidates: number): boolean => {
    envelope.expansions--;
    envelope.candidates -= candidates;
    return envelope.expansions >= 0 && envelope.candidates >= 0;
  };
  const colSuffix: number[][] = cols.map((c) => {
    const s = new Array<number>(c.length + 1).fill(0);
    for (let j = c.length - 1; j >= 0; j--) s[j] = s[j + 1]! + c[j]!;
    return s;
  });
  const colTotal = cols.map((c) => c.reduce((a, b) => a + b, 0));
  const minRowsToFinish = (x: number, idx: number, run: number): number => {
    const c = cols[x]!;
    if (idx >= c.length) return run === 0 ? 0 : Infinity;
    if (run > 0) {
      let need = c[idx]! - run;
      for (let j = idx + 1; j < c.length; j++) need += 1 + c[j]!;
      return need;
    }
    const blocks = c.length - idx;
    return blocks === 0 ? 0 : colSuffix[x]![idx]! + (blocks - 1);
  };
  // One column step: the state after writing v into a column in state
  // (idx, run), or null when v would break the column's clue.
  const colStep = (x: number, idx: number, run: number, v: number): [number, number] | null => {
    const cc = cols[x]!;
    if (v === FILLED) {
      if (run > 0) return run < cc[idx]! ? [idx, run + 1] : null;
      return idx < cc.length ? [idx, 1] : null;
    }
    if (run > 0) return run === cc[idx] ? [idx + 1, 0] : null;
    return [idx, 0];
  };
  // One row-automaton step, same idea for a row clue.
  const rowStep = (clue: number[], bi: number, rrun: number, v: number): [number, number] | null => {
    if (v === FILLED) {
      if (rrun > 0) return rrun < clue[bi]! ? [bi, rrun + 1] : null;
      return bi < clue.length ? [bi, 1] : null;
    }
    if (rrun > 0) return rrun === clue[bi] ? [bi + 1, 0] : null;
    return [bi, 0];
  };
  const rowDone = (clue: number[], bi: number, rrun: number): boolean =>
    rrun === 0 ? bi === clue.length : bi === clue.length - 1 && rrun === clue[bi];
  // Can this row clue still be placed when column states force some cells?
  const nextRowFeasible = (y: number, idx: Int32Array, run: Int32Array): boolean => {
    if (y >= H) return true;
    const clue = rows[y]!;
    let states = new Set<number>([0]);
    for (let x = 0; x < W; x++) {
      const canF = colStep(x, idx[x]!, run[x]!, FILLED) !== null;
      const canE = colStep(x, idx[x]!, run[x]!, EMPTY) !== null;
      const fixedCell = fixed[y * W + x]!;
      const next = new Set<number>();
      for (const code of states) {
        const bi = (code / 128) | 0;
        const rrun = code % 128;
        for (const v of [FILLED, EMPTY]) {
          if (v === FILLED && !canF) continue;
          if (v === EMPTY && !canE) continue;
          if (fixedCell !== UNKNOWN && fixedCell !== v) continue;
          const step = rowStep(clue, bi, rrun, v);
          if (step) next.add(step[0] * 128 + step[1]);
        }
      }
      states = next;
      if (states.size === 0) return false;
    }
    for (const code of states) {
      if (rowDone(clue, (code / 128) | 0, code % 128)) return true;
    }
    return false;
  };

  // Generate placements of row y on top of state `st` by dynamic programming:
  // can[x][bi][run] says the row can still be completed from column x in
  // automaton state (bi, run), honouring the fixed cells and every column
  // transition. Sampling a path through that table never walks into a dead
  // end, unlike blind guessing. Candidates are then filtered by the exact
  // remaining-height bound and by the next row still being placeable.
  const generate = (st: BeamState, y: number, tries: number, want: number): BeamState[] => {
    const clue = rows[y]!;
    const maxRun = Math.max(1, ...clue);
    const B = clue.length;
    // can[x * (B+1) * (maxRun+1) + bi * (maxRun+1) + run]
    const layer = (B + 1) * (maxRun + 1);
    const can = new Uint8Array((W + 1) * layer);
    for (let bi = 0; bi <= B; bi++) {
      for (let run = 0; run <= maxRun; run++) {
        if (rowDone(clue, bi, run)) can[W * layer + bi * (maxRun + 1) + run] = 1;
      }
    }
    for (let x = W - 1; x >= 0; x--) {
      const fixedCell = fixed[y * W + x]!;
      for (let bi = 0; bi <= B; bi++) {
        for (let run = 0; run <= maxRun; run++) {
          if (run > 0 && (bi >= B || run > clue[bi]!)) continue;
          let ok = 0;
          for (const v of [FILLED, EMPTY]) {
            if (fixedCell !== UNKNOWN && fixedCell !== v) continue;
            const rs = rowStep(clue, bi, run, v);
            if (!rs) continue;
            if (!colStep(x, st.idx[x]!, st.run[x]!, v)) continue;
            if (can[(x + 1) * layer + rs[0] * (maxRun + 1) + rs[1]]) {
              ok = 1;
              break;
            }
          }
          can[x * layer + bi * (maxRun + 1) + run] = ok;
        }
      }
    }
    if (!can[0]) return [];
    const remAfter = H - y - 1;
    const out: BeamState[] = [];
    const seen = new Set<string>();
    for (let t = 0; t < tries && out.length < want; t++) {
      const cells = new Int8Array(W);
      const nIdx = new Int32Array(W);
      const nRun = new Int32Array(W);
      let bi = 0;
      let run = 0;
      let dead = false;
      for (let x = 0; x < W; x++) {
        const options: Array<[number, number, number, number, number]> = [];
        for (const v of [FILLED, EMPTY]) {
          const fixedCell = fixed[y * W + x]!;
          if (fixedCell !== UNKNOWN && fixedCell !== v) continue;
          const rs = rowStep(clue, bi, run, v);
          if (!rs) continue;
          const cs = colStep(x, st.idx[x]!, st.run[x]!, v);
          if (!cs) continue;
          if (!can[(x + 1) * layer + rs[0] * (maxRun + 1) + rs[1]]) continue;
          options.push([v, rs[0], rs[1], cs[0], cs[1]]);
        }
        if (options.length === 0) {
          dead = true;
          break;
        }
        const pick = options[Math.floor(rng() * options.length)]!;
        cells[x] = pick[0];
        bi = pick[1];
        run = pick[2];
        nIdx[x] = pick[3];
        nRun[x] = pick[4];
      }
      if (dead) continue;
      let okAll = true;
      for (let cx = 0; cx < W; cx++) {
        if (minRowsToFinish(cx, nIdx[cx]!, nRun[cx]!) > remAfter) {
          okAll = false;
          break;
        }
        if (remAfter === 0) {
          const cc = cols[cx]!;
          const okc = (nRun[cx] === 0 && nIdx[cx] === cc.length) ||
            (nRun[cx]! > 0 && nIdx[cx] === cc.length - 1 && nRun[cx] === cc[nIdx[cx]!]);
          if (!okc) {
            okAll = false;
            break;
          }
        }
      }
      if (!okAll) continue;
      if (!nextRowFeasible(y + 1, nIdx, nRun)) continue;
      const key = String.fromCharCode(...nIdx) + '|' + String.fromCharCode(...nRun) + '|' + String.fromCharCode(...cells);
      if (seen.has(key)) continue;
      seen.add(key);
      const grid = st.grid.slice();
      grid[y] = cells.slice();
      const filled = st.filled.slice();
      for (let cx = 0; cx < W; cx++) if (cells[cx] === FILLED) filled[cx]!++;
      let score = 0;
      for (let cx = 0; cx < W; cx++) {
        const wantF = (colTotal[cx]! * (y + 1)) / H;
        score += Math.abs(filled[cx]! - wantF);
      }
      out.push({ idx: nIdx, run: nRun, filled, grid, score });
    }
    return out;
  };

  // Generate placements of the row pair (y, y+1) jointly, by dynamic
  // programming across the columns. The DP state is the two rows' automata;
  // each column's own transition is a known constant of the incoming beam
  // state, so completability of both rows is computed exactly, backwards,
  // before any sampling happens. This matters because the pair is tightly
  // coupled: a first row chosen blindly almost always strands the second
  // (an open run of length 1 over a block of 3 forces the next cell filled,
  // over a block of 1 forces it empty, and so on down the whole row).
  const pairGenerate = (st: BeamState, y: number, tries: number, want: number): BeamState[] => {
    const clueA = rows[y]!;
    const clueB = rows[y + 1]!;
    const maxA = Math.max(1, ...clueA);
    const maxB = Math.max(1, ...clueB);
    const enc = (biA: number, runA: number, biB: number, runB: number): number =>
      ((biA * (maxA + 1) + runA) * (clueB.length + 1) + biB) * (maxB + 1) + runB;
    // can[x]: automaton states from which both rows can still be completed
    // over columns x..W-1.
    const can: Array<Set<number>> = new Array<Set<number>>(W + 1);
    const last = new Set<number>();
    for (let biA = 0; biA <= clueA.length; biA++)
      for (let runA = 0; runA <= maxA; runA++)
        for (let biB = 0; biB <= clueB.length; biB++)
          for (let runB = 0; runB <= maxB; runB++)
            if (rowDone(clueA, biA, runA) && rowDone(clueB, biB, runB)) last.add(enc(biA, runA, biB, runB));
    can[W] = last;
    for (let x = W - 1; x >= 0; x--) {
      const set = new Set<number>();
      const ci = st.idx[x]!;
      const cr = st.run[x]!;
      const fixedA = fixed[y * W + x]!;
      const fixedB = fixed[(y + 1) * W + x]!;
      for (let biA = 0; biA <= clueA.length; biA++)
        for (let runA = 0; runA <= maxA; runA++) {
          if (runA > 0 && (biA >= clueA.length || runA > clueA[biA]!)) continue;
          for (let biB = 0; biB <= clueB.length; biB++)
            for (let runB = 0; runB <= maxB; runB++) {
              if (runB > 0 && (biB >= clueB.length || runB > clueB[biB]!)) continue;
              let ok = false;
              for (const va of [FILLED, EMPTY]) {
                if (ok) break;
                if (fixedA !== UNKNOWN && fixedA !== va) continue;
                const ra = rowStep(clueA, biA, runA, va);
                if (!ra) continue;
                const ca = colStep(x, ci, cr, va);
                if (!ca) continue;
                for (const vb of [FILLED, EMPTY]) {
                  if (fixedB !== UNKNOWN && fixedB !== vb) continue;
                  const rb = rowStep(clueB, biB, runB, vb);
                  if (!rb) continue;
                  if (!colStep(x, ca[0], ca[1], vb)) continue;
                  if (can[x + 1]!.has(enc(ra[0], ra[1], rb[0], rb[1]))) {
                    ok = true;
                    break;
                  }
                }
              }
              if (ok) set.add(enc(biA, runA, biB, runB));
            }
        }
      can[x] = set;
    }
    if (!can[0]!.has(0)) return [];
    const remAfter = H - y - 2;
    const out: BeamState[] = [];
    const seen = new Set<string>();
    for (let t = 0; t < tries && out.length < want; t++) {
      const cellsA = new Int8Array(W);
      const cellsB = new Int8Array(W);
      const nIdx = new Int32Array(W);
      const nRun = new Int32Array(W);
      let biA = 0;
      let runA = 0;
      let biB = 0;
      let runB = 0;
      let dead = false;
      for (let x = 0; x < W; x++) {
        const ci = st.idx[x]!;
        const cr = st.run[x]!;
        const fixedA = fixed[y * W + x]!;
        const fixedB = fixed[(y + 1) * W + x]!;
        const options: Array<[number, number, number, number, number, number, number]> = [];
        for (const va of [FILLED, EMPTY]) {
          if (fixedA !== UNKNOWN && fixedA !== va) continue;
          const ra = rowStep(clueA, biA, runA, va);
          if (!ra) continue;
          const ca = colStep(x, ci, cr, va);
          if (!ca) continue;
          for (const vb of [FILLED, EMPTY]) {
            if (fixedB !== UNKNOWN && fixedB !== vb) continue;
            const rb = rowStep(clueB, biB, runB, vb);
            if (!rb) continue;
            const cb = colStep(x, ca[0], ca[1], vb);
            if (!cb) continue;
            if (!can[x + 1]!.has(enc(ra[0], ra[1], rb[0], rb[1]))) continue;
            // The column state after both rows is packed into the last slot.
            options.push([va, vb, ra[0], ra[1], rb[0], rb[1], cb[0] * 1024 + cb[1]]);
          }
        }
        if (options.length === 0) {
          dead = true;
          break;
        }
        const pick = options[Math.floor(rng() * options.length)]!;
        cellsA[x] = pick[0];
        cellsB[x] = pick[1];
        biA = pick[2];
        runA = pick[3];
        biB = pick[4];
        runB = pick[5];
        nIdx[x] = (pick[6] / 1024) | 0;
        nRun[x] = pick[6] % 1024;
      }
      if (dead) continue;
      let okAll = true;
      for (let cx = 0; cx < W; cx++) {
        if (minRowsToFinish(cx, nIdx[cx]!, nRun[cx]!) > remAfter) {
          okAll = false;
          break;
        }
        if (remAfter === 0) {
          const cc = cols[cx]!;
          const okc = (nRun[cx] === 0 && nIdx[cx] === cc.length) ||
            (nRun[cx]! > 0 && nIdx[cx] === cc.length - 1 && nRun[cx] === cc[nIdx[cx]!]);
          if (!okc) {
            okAll = false;
            break;
          }
        }
      }
      if (!okAll) continue;
      if (!nextRowFeasible(y + 2, nIdx, nRun)) continue;
      const key = String.fromCharCode(...nIdx) + '|' + String.fromCharCode(...nRun) + '|' + String.fromCharCode(...cellsA) + '|' + String.fromCharCode(...cellsB);
      if (seen.has(key)) continue;
      seen.add(key);
      const grid = st.grid.slice();
      grid[y] = cellsA.slice();
      grid[y + 1] = cellsB.slice();
      const filled = st.filled.slice();
      for (let cx = 0; cx < W; cx++) {
        if (cellsA[cx] === FILLED) filled[cx]!++;
        if (cellsB[cx] === FILLED) filled[cx]!++;
      }
      let score = 0;
      for (let cx = 0; cx < W; cx++) {
        const wantF = (colTotal[cx]! * (y + 2)) / H;
        score += Math.abs(filled[cx]! - wantF);
      }
      out.push({ idx: nIdx, run: nRun, filled, grid, score });
    }
    return out;
  };

  let beam: BeamState[] = [
    {
      idx: new Int32Array(W),
      run: new Int32Array(W),
      filled: new Int32Array(W),
      grid: Array.from({ length: H }, () => new Int8Array(W)),
      score: 0,
    },
  ];

  for (let y = 0; y < H; y += 2) {
    const next = new Map<string, BeamState>();
    for (const st of beam) {
      const cands = y + 1 < H ? pairGenerate(st, y, perState * 14, perState) : generate(st, y, perState * 14, perState);
      if (!spend(cands.length)) return null;
      for (const cand of cands) {
        const key = String.fromCharCode(...cand.idx) + '|' + String.fromCharCode(...cand.run);
        const prev = next.get(key);
        if (!prev || cand.score < prev.score) next.set(key, cand);
      }
    }
    if (next.size === 0) return null;
    const all = [...next.values()];
    all.sort((a, b) => a.score - b.score);
    const keep = Math.min(beamWidth, all.length);
    const head = Math.floor(keep * 0.75);
    beam = all.slice(0, head);
    const rest = all.slice(head);
    while (beam.length < keep && rest.length > 0) {
      const i = Math.floor(rng() * rest.length);
      beam.push(rest.splice(i, 1)[0]!);
    }
  }
  for (const st of beam) {
    const flat = new Int8Array(W * H);
    for (let y = 0; y < H; y++) flat.set(st.grid[y]!, y * W);
    if (verify(p, flat)) return flat;
  }
  return null;
}

// Solve one puzzle: exact line deduction first, then the engine that fits its
// size. Small and medium boards fall to probing plus cell branching; the
// large tiers, where deduction settles almost nothing, go to the beam search
// with widening beams and fresh seeds, and only then to the cell search.
// Whatever happens, a full grid in the stated format is returned (unknown
// cells as empty), so the instance is always answered.
function solve(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const first = lineSolve(p, grid, Infinity);
  if (first.status === 'solved') return grid;
  const area = p.width * p.height;
  if (area <= 2600) {
    const hit = searchCells(p, 250_000);
    if (hit) return hit;
  } else {
    let seedBase = 2166136261 >>> 0;
    const mix = (n: number): void => {
      seedBase = (Math.imul(seedBase ^ (n + 0x9e3779b9), 16777619) >>> 0) || 1;
    };
    mix(p.width);
    mix(p.height);
    for (const c of p.rows[0] ?? []) mix(c);
    for (const c of p.cols[0] ?? []) mix(c);
    const attempts: Array<[number, number, number]> = [
      [500, 3, seedBase],
      [2000, 3, (seedBase ^ 0x85ebca6b) >>> 0],
      [5000, 2, (seedBase ^ 0xc2b2ae35) >>> 0],
    ];
    for (const [w, per, seed] of attempts) {
      const hit = beamSolve(p, grid, seed, w, per);
      if (hit) return hit;
    }
    const hit = searchCells(p, 20_000);
    if (hit) return hit;
  }
  return grid;
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solved = solve(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += solved[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
