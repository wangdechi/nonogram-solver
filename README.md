# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/wangdechi/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/wangdechi/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for [make.fun](https://make.fun)'s "Build the best nonogram solver" bounty. One program answers 10 puzzles in a set, within 60 seconds total, deterministically. Practice score **600,000** (solves 6/10; the house baseline line-guess 1.0.0 scores 200,000).

## How it works

- **Exact solver**: line solving (forward/backward DP over each row/column to a fixed point), then probing (try each unknown cell both ways), then depth-first search with line solving at every node. This solves the small and medium puzzles outright (15–50 a side).
- **Local search**: for puzzles the exact search cannot finish, min-conflicts with a min-flips energy (minimum cell flips to satisfy a clue), using forward/backward DP tables for a fast incremental flip delta, plus restarts.
- **Deterministic**: a seeded PRNG drives every random choice and every budget is counted in work units (line solves / moves), never wall-clock time, so two executions write the same bytes (verified: `grade-local` L1 regrade reproduced byte for byte).

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, TypeScript source only, standard library only. No dependencies, no network, no clock-based decisions.

## Files

- `main.ts` — the whole solver (exact + local search + driver)
- `LICENSE` — MIT
