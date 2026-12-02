// Nonogram solver for make.fun's nonogram-solver-01 (program/v1, Node 22, no dependencies).
//
// Method: exact line solving (forward/backward dynamic programming over block placements, so a line's
// cells are settled exactly as far as that line alone allows), worklist propagation between rows and
// columns, then depth-first search over the remaining unknowns with probing near the leaves.
// Deterministic: all budgets are counted in line solves (work), never in wall-clock time, and every
// iteration order is fixed, so two executions write the same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", row clues top to bottom, column clues left to
//         right, block lengths space-separated, an empty clue written "0").
// Output: /output/<id>/solution.txt, one line a row, '#' filled, '.' empty. Every instance is answered
//         in format; an instance the search budget cannot finish keeps its settled cells (unknowns
//         written empty), which earns nothing but keeps the format gate.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets, in line solves. One line solve on a 70-cell line costs roughly 2-4 microseconds of
// DP on a single core, so the global cap below is calibrated to stay well inside the 60 s wall for
// the whole set (see the build report for the measurements behind these numbers).
const GLOBAL_WORK_CAP = 5500000; // line solves across the whole set
const PROBE_FOCUS = Infinity; // probing tries every unknown cell (focused probing missed the agreements)
const CELL_PROBE_MAX = 600; // row-major search: full probing at a node once unknowns drop to this

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solving.
//
// solveLine(line, clue, out): line holds UNKNOWN/FILLED/EMPTY cells; out receives, for every cell,
// the value every valid placement of the clue's blocks agrees on (UNKNOWN when placements disagree).
// Returns false when no placement fits (a contradiction).
//
// F[j][i]: the first j blocks fit in cells [0, i).  B[j][i]: blocks j..k-1 fit in cells [i, L).
// A cell can be empty when some split j has F[j][c] and B[j][c+1]; it can be filled when some block
// placement covers it with a fitting prefix before and suffix after.
function makeScratch(maxLen) {
  const stride = maxLen + 2;
  return {
    stride,
    prefE: new Int32Array(maxLen + 1),
    prefF: new Int32Array(maxLen + 1),
    F: new Uint8Array(stride * stride),
    B: new Uint8Array(stride * stride),
    mark: new Int32Array(maxLen + 1),
    canE: new Uint8Array(maxLen),
    counts: new Float64Array(stride * stride),
    // Line-result cache: the same (line, clue) pair recurs constantly across probing and search.
    // Keyed by a caller-supplied line id plus the line's cells; capped, cleared when full (the
    // insertion order is fixed, so the cache behaves identically on every run).
    cache: new Map(),
  };
}

const CACHE_CAP = 250000;

function solveLine(line, clue, out, S, cacheKey = null) {
  const L = line.length;
  const k = clue.length;
  let key = null;
  if (cacheKey !== null) {
    key = cacheKey + String.fromCharCode(...line);
    const hit = S.cache.get(key);
    if (hit !== undefined) {
      if (hit === false) return false;
      out.set(hit);
      return true;
    }
  }
  const finish = (ok) => {
    if (key !== null) {
      if (S.cache.size >= CACHE_CAP) S.cache.clear();
      S.cache.set(key, ok ? out.slice() : false);
    }
    return ok;
  };
  const stride = S.stride;
  const prefE = S.prefE;
  const prefF = S.prefF;
  const F = S.F;
  const B = S.B;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
  const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
  // The scratch tables are reused across lines: clear the rows this call reads (border cells such as
  // F[j][0] and B[j][L] are read but never written by the DP loops below).
  F.fill(0, 0, (k + 1) * stride);
  B.fill(0, 0, (k + 1) * stride);

  // Forward: F[j*stride + i], j blocks placed in the first i cells.
  for (let i = 0; i <= L; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      let ok = F[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = F[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && F[prev + s - 1] === 1;
        }
      }
      F[base + i] = ok ? 1 : 0;
    }
  }
  if (F[k * stride + L] !== 1) return finish(false);

  // Backward: B[j*stride + i], blocks j..k-1 placed in cells [i, L).
  const kbase = k * stride;
  for (let i = 0; i <= L; i++) B[kbase + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && B[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = B[kbase + e] === 1;
          else ok = e < L && line[e] !== FILLED && B[next + e + 1] === 1;
        }
      }
      B[base + i] = ok ? 1 : 0;
    }
  }

  // Cells that can be empty: a split point j with a fitting prefix and suffix around the cell.
  const canE = S.canE;
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (F[j * stride + c] === 1 && B[j * stride + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }

  // Cells that can be filled: covered by some block placement with fitting prefix and suffix.
  const mark = S.mark;
  mark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? F[s] === 1 : s >= 1 && line[s - 1] !== FILLED && F[base + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? B[kbase + e] === 1 : e < L && line[e] !== FILLED && B[next + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return finish(false);
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return finish(true);
}

// ---------------------------------------------------------------------------
// Propagation: solve dirty rows/columns until a fixed point, contradiction, or the work budget runs
// out. `seeds` optionally restricts the first dirty lines (used after setting one cell in search).
function propagate(P, grid, budget, S, seedRows = null, seedCols = null) {
  const W = P.width;
  const H = P.height;
  const rowDirty = seedRows ?? new Uint8Array(H).fill(1);
  const colDirty = seedCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, P.rows[y], rowOut, S, 'r' + y + ':')) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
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
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, P.cols[x], colOut, S, 'c' + x + ':')) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(P, grid) ? 'solved' : 'contradiction', work };
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(P, grid) {
  const W = P.width;
  const H = P.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), P.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), P.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// One propagation trial with a single cell forced, on a copy. Used by probing.
function trial(P, grid, cell, value, budget, S) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(P.height);
  const dc = new Uint8Array(P.width);
  dr[(cell / P.width) | 0] = 1;
  dc[cell % P.width] = 1;
  const r = propagate(P, g, budget, S, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing: try unknown cells both ways; a value that contradicts is ruled out (the other value's
// whole propagated grid is taken), cells both trials agree on are settled, repeat until nothing moves.
// With `focus` set, only cells in a row or column holding at most that many unknowns are probed:
// on the large sparse puzzles a full pass over thousands of unknowns settles almost nothing, while
// the constrained lines are where a forced value can actually be found.
function probe(P, grid, budget, S, focus = Infinity) {
  let work = 0;
  let r = propagate(P, grid, budget, S);
  work += r.work;
  if (r.status !== 'stuck') return { status: r.status, work };
  const W = P.width;
  const H = P.height;
  for (let moved = true; moved; ) {
    moved = false;
    let rowUnk = null;
    let colUnk = null;
    if (focus !== Infinity) {
      rowUnk = new Int32Array(H);
      colUnk = new Int32Array(W);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++)
          if (grid[y * W + x] === UNKNOWN) {
            rowUnk[y]++;
            colUnk[x]++;
          }
    }
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (rowUnk && rowUnk[(cell / W) | 0] > focus && colUnk[cell % W] > focus) continue;
      const a = trial(P, grid, cell, FILLED, budget - work, S);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(P, grid, cell, EMPTY, budget - work, S);
      work += b.work;
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      if (work > budget) return { status: 'stuck', work };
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
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(P, grid, budget - work, S);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// Deterministic PRNG (mulberry32) for restart diversity: seeded from the puzzle itself, so the
// search still writes the same bytes on every run.
function mulberry32(seed) {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function puzzleSeed(P) {
  let h = 2166136261;
  const mix = (n) => {
    h ^= n & 0xff;
    h = Math.imul(h, 16777619);
    h ^= (n >> 8) & 0xff;
    h = Math.imul(h, 16777619);
  };
  mix(P.width);
  mix(P.height);
  for (const c of P.rows) for (const v of c) mix(v + 1);
  for (const c of P.cols) for (const v of c) mix(v + 1);
  return h | 0;
}

// Luby restart sequence (node limits), so short restarts dominate but long runs still occur.
function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

const NODE_BASE = 400; // nodes per Luby unit (a root-to-leaf path alone needs ~one node per line)
const DEEP_PROBE_UNKNOWNS = 320; // inside the search, full probing once unknowns drop to this
const PLACEMENTS_PER_NODE = 10; // sampled placements tried per branching line
const ENUMERATE_MAX = 64; // at or below this many placements, enumerate them all instead of sampling

// Placement counting for one line: F[j][i] = number of ways to place the first j blocks in the
// first i cells (floats; used as sampling weights and to size a line's branching factor).
function countWays(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const stride = S.stride;
  const F = S.counts;
  const prefE = S.prefE;
  const prefF = S.prefF;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a, b) => prefE[b] - prefE[a] === 0;
  const noF = (a, b) => prefF[b] - prefF[a] === 0;
  F.fill(0, 0, (k + 1) * stride);
  for (let i = 0; i <= L; i++) F[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? F[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += F[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += F[prev + s - 1];
      }
      F[base + i] = v;
    }
  }
  return F[k * stride + L];
}

// Sample one placement of `clue` in `line` (respecting settled cells) by backward sampling on the
// counts: at each step, choose "cell empty" vs "block ends here" in proportion to their weights.
// The counts must already be in the scratch (countWays) and stay untouched while sampling.
function samplePlacement(line, clue, S, rng) {
  const L = line.length;
  const k = clue.length;
  const stride = S.stride;
  const F = S.counts;
  if (F[k * stride + L] === 0) return null;
  const prefE = S.prefE;
  const noE = (a, b) => prefE[b] - prefE[a] === 0;
  const out = new Int8Array(L).fill(EMPTY);
  let j = k;
  let i = L;
  while (j > 0) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    const wEmpty = line[i - 1] !== FILLED ? F[base + i - 1] : 0;
    let wBlock = 0;
    const s = i - len;
    if (s >= 0 && noE(s, i)) {
      if (j === 1) wBlock = F[s];
      else if (s >= 1 && line[s - 1] !== FILLED) wBlock = F[prev + s - 1];
    }
    const tot = wEmpty + wBlock;
    if (tot === 0) return null;
    if (rng() * tot < wBlock) {
      for (let c = s; c < i; c++) out[c] = FILLED;
      i = j === 1 ? s : s - 1;
      j--;
    } else {
      i--;
    }
  }
  return out;
}

// Randomized depth-first search with restarts, branching on whole line placements. On the large
// sparse puzzles single-cell branching barely constrains anything (line solving settles almost no
// cell until many are fixed), while assigning one full line at a time lets propagation cascade
// through the crossing lines. Placements are sampled in proportion to their counts (so they look
// like the planted random grid), restarts reshuffle them, and the work budget is counted in line
// solves throughout. Returns the solved grid, or null when the budget is exhausted.
function search(P, grid, budget, S, state) {
  const seedBase = puzzleSeed(P);
  const W = P.width;
  const H = P.height;

  const settle = (g, seeded) => {
    const r = seeded
      ? propagate(P, g, budget - state.work, S, seeded.rows, seeded.cols)
      : propagate(P, g, budget - state.work, S);
    state.work += r.work;
    if (state.work > budget) state.exhausted = true;
    if (r.status !== 'stuck' || state.exhausted) return r.status;
    if (countUnknown(g) <= DEEP_PROBE_UNKNOWNS) {
      const rp = probe(P, g, budget - state.work, S, Infinity);
      state.work += rp.work;
      if (state.work > budget) state.exhausted = true;
      return rp.status;
    }
    return r.status;
  };

  // The incomplete line with the fewest unknowns (rows first on ties).
  const pickLine = (g) => {
    let bestIsRow = true;
    let bestLine = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = x;
        bestIsRow = false;
      }
    }
    return { isRow: bestIsRow, index: bestLine };
  };

  for (let restart = 0; ; restart++) {
    if (state.exhausted) return null;
    const rng = mulberry32(seedBase ^ Math.imul(restart + 1, 0x9e3779b9));
    const nodeLimit = luby(restart + 1) * NODE_BASE;
    let nodes = 0;
    let aborted = false;
    const visit = (g, seeded, depth = 0) => {
      if (state.exhausted || aborted) return null;
      if (++nodes > nodeLimit) {
        aborted = true;
        return null;
      }
      const status = settle(g, seeded);
      if (status === 'contradiction' || state.exhausted || aborted) return null;
      if (status === 'solved') return g;
      const { isRow, index } = pickLine(g);
      const lineLen = isRow ? W : H;
      const line = new Int8Array(lineLen);
      for (let t = 0; t < lineLen; t++) line[t] = isRow ? g[index * W + t] : g[t * W + index];
      const clue = isRow ? P.rows[index] : P.cols[index];
      const total = countWays(line, clue, S);
      if (total === 0) return null;
      // Few placements: enumerate them all (complete branching). Many: sample a few per node.
      const placements =
        total <= ENUMERATE_MAX ? enumeratePlacements(line, clue, S) : samplePlacements(line, clue, S, rng, PLACEMENTS_PER_NODE);
      for (const placement of placements) {
        const child = g.slice();
        for (let t = 0; t < lineLen; t++) {
          if (isRow) child[index * W + t] = placement[t];
          else child[t * W + index] = placement[t];
        }
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (isRow) {
          dr[index] = 1;
          dc.fill(1);
        } else {
          dc[index] = 1;
          dr.fill(1);
        }
        const found = visit(child, { rows: dr, cols: dc }, depth + 1);
        if (found) return found;
        if (state.exhausted || aborted) return null;
      }
      return null;
    };
    const found = visit(grid.slice(), null);
    if (found) return found;
    // Sampled branching is incomplete, so a failed restart proves nothing: keep restarting with
    // fresh samples until the work budget is gone. (A solution is planted, so one exists.)
  }
}

// All placements of `clue` in `line` (respecting settled cells), by recursion over block starts.
// Only called when the DP count says there are few.
function enumeratePlacements(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const prefE = S.prefE;
  const prefF = S.prefF;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a, b) => prefE[b] - prefE[a] === 0;
  const noF = (a, b) => prefF[b] - prefF[a] === 0;
  // Minimum span of blocks j..k-1 including separators between them.
  const suffixSpan = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixSpan[j] = clue[j] + (j + 1 < k ? 1 + suffixSpan[j + 1] : 0);
  const place = (j, pos) => {
    if (j === k) {
      if (noF(pos, L)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + suffixSpan[j] <= L; s++) {
      if (!noF(pos, s)) break; // a filled cell in the gap stays uncovered if the block starts later
      const sepOk = j + 1 >= k || s + len >= L || line[s + len] !== FILLED;
      if (noE(s, s + len) && sepOk) {
        for (let c = s; c < s + len; c++) cur[c] = FILLED;
        place(j + 1, s + len + (j + 1 < k ? 1 : 0));
        for (let c = s; c < s + len; c++) cur[c] = EMPTY;
      }
      if (line[s] === FILLED) break; // the block must start at or before a filled cell
    }
  };
  place(0, 0);
  return out;
}

// Up to `n` distinct sampled placements of `clue` in `line` (counts computed once, in the scratch).
function samplePlacements(line, clue, S, rng, n) {
  const seen = new Set();
  const out = [];
  for (let p = 0; p < n * 3 && out.length < n; p++) {
    const placement = samplePlacement(line, clue, S, rng);
    if (!placement) break;
    const key = String.fromCharCode(...placement);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(placement);
  }
  return out;
}

// Cell-level depth-first search branching in row-major order (finish the top row, then the next):
// edge rows and columns prune hardest under propagation, so committing cells in reading order
// concentrates the constraints early. Settle = propagation, plus full probing once the unknowns
// are few. Value order follows each crossing line's remaining fill share. This complements the
// line-placement search above: on the kit's practice set and on generated sets each search solves
// mid-size puzzles the other one misses, so solvePuzzle runs both, splitting the budget.
function searchRowMajor(P, grid, budget, S, state) {
  const W = P.width;
  const H = P.height;
  const rowTotal = P.rows.map((c) => c.reduce((a, b) => a + b, 0));
  const colTotal = P.cols.map((c) => c.reduce((a, b) => a + b, 0));
  const settle = (g, seeded) => {
    const r = seeded
      ? propagate(P, g, budget - state.work, S, seeded.rows, seeded.cols)
      : propagate(P, g, budget - state.work, S);
    state.work += r.work;
    if (state.work > budget) state.exhausted = true;
    if (r.status !== 'stuck' || state.exhausted) return r.status;
    if (countUnknown(g) > CELL_PROBE_MAX) return r.status;
    const rp = probe(P, g, budget - state.work, S, Infinity);
    state.work += rp.work;
    if (state.work > budget) state.exhausted = true;
    return rp.status;
  };
  const visit = (g, seeded) => {
    if (state.exhausted) return null;
    const status = settle(g, seeded);
    if (status === 'contradiction' || state.exhausted) return null;
    if (status === 'solved') return g;
    let cell = -1;
    for (let i = 0; i < g.length; i++) {
      if (g[i] === UNKNOWN) {
        cell = i;
        break;
      }
    }
    const y = (cell / W) | 0;
    const x = cell % W;
    let rowFill = 0;
    let rowUnk = 0;
    let colFill = 0;
    let colUnk = 0;
    for (let xx = 0; xx < W; xx++) {
      const v = g[y * W + xx];
      if (v === FILLED) rowFill++;
      else if (v === UNKNOWN) rowUnk++;
    }
    for (let yy = 0; yy < H; yy++) {
      const v = g[yy * W + x];
      if (v === FILLED) colFill++;
      else if (v === UNKNOWN) colUnk++;
    }
    const pFill = 0.5 * ((rowTotal[y] - rowFill) / rowUnk + (colTotal[x] - colFill) / colUnk);
    const first = pFill >= 0.5 ? FILLED : EMPTY;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      const child = g.slice();
      child[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[y] = 1;
      dc[x] = 1;
      const found = visit(child, { rows: dr, cols: dc });
      if (found) return found;
      if (state.exhausted) return null;
    }
    return null;
  };
  return visit(grid, null);
}

function solvePuzzle(P, budget) {
  const S = makeScratch(Math.max(P.width, P.height));
  const grid = new Int8Array(P.width * P.height);
  const state = { work: 0, exhausted: false };
  const r0 = propagate(P, grid, budget, S);
  state.work += r0.work;
  if (r0.status === 'solved') return { grid, solved: true, work: state.work };
  if (r0.status === 'contradiction') return { grid, solved: false, work: state.work };
  {
    const rp = probe(P, grid, budget - state.work, S, PROBE_FOCUS);
    state.work += rp.work;
    if (rp.status === 'solved') return { grid, solved: true, work: state.work };
    if (rp.status === 'contradiction') return { grid, solved: false, work: state.work };
  }
  // Two complementary searches share the budget: the line-placement search gets the first share;
  // whatever it leaves goes to the row-major cell search on a fresh copy of the probed grid.
  const share = state.work + Math.floor((budget - state.work) * 0.45);
  const found = search(P, grid, share, S, state);
  if (found) return { grid: found, solved: true, work: state.work };
  if (state.work < budget) {
    state.exhausted = false;
    const found2 = searchRowMajor(P, grid.slice(), budget, S, state);
    if (found2) return { grid: found2, solved: true, work: state.work };
  }
  return { grid, solved: false, work: state.work };
}

// Per-puzzle work cap: proportional to area, so the small puzzles cannot starve the large ones and
// one pathological puzzle cannot eat the whole wall. Unused budget carries to later puzzles.
function puzzleCap(P, remaining) {
  const area = P.width * P.height;
  // Tiered caps in line solves: small puzzles finish far below theirs; the mid tier (40-50 a side)
  // is where the two searches earn their keep, so it gets the largest share; the big tier (60-70 a
  // side) rarely finishes at any budget tried, so it keeps a moderate share in case the final draw
  // is kinder. The global cap trims from the last puzzles backwards if everything exhausts.
  const cap = area <= 1000 ? 150000 : area <= 2600 ? 1400000 : 700000;
  return Math.max(2000, Math.min(remaining, cap));
}

function gridText(P, grid) {
  const out = [];
  for (let y = 0; y < P.height; y++) {
    let row = '';
    for (let x = 0; x < P.width; x++) row += grid[y * P.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Exported for the local test harness; the grader only runs the file.
export { parsePuzzle, solveLine, propagate, probe, search, solvePuzzle, countUnknown, makeScratch, verify, gridText, countWays, enumeratePlacements, samplePlacement };

if (process.env.MAKEFUN_SOLVER_LIB !== '1') {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let remaining = GLOBAL_WORK_CAP;
  for (const id of readdirSync(I).sort()) {
    const P = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const cap = puzzleCap(P, remaining);
    const { grid, work } = solvePuzzle(P, cap);
    remaining -= work;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(P, grid));
  }
}
