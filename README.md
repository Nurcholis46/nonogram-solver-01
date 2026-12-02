# nonogram-solver-01

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Nurcholis46/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Nurcholis46/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Entry for make.fun's [nonogram-solver-01](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty (program/v1, Node 22, no dependencies).

## Method

- **Exact line solving**: forward/backward dynamic programming over block placements settles every
  cell a single row or column determines on its own; a worklist propagates between rows and columns
  to a fixed point. Line results are memoized.
- **Probing**: every unknown cell is tried both ways; a value that contradicts under propagation is
  ruled out, until nothing moves.
- **Search**: two complementary depth-first searches share the work budget —
  1. a line-placement search that branches on whole placements of the least-open line (enumerated
     when few, DP-sampled otherwise) with Luby restarts, and
  2. a row-major cell search that commits cells in reading order (edge lines prune hardest), with
     probing near the leaves.

Budgets are counted in line solves, never in wall-clock time, and every iteration order is fixed, so
two executions write the same bytes. Every instance is answered in format; an instance the budget
cannot finish keeps its settled cells (unknowns written empty).

## Run

```
node main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt` (overridable with
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`).
