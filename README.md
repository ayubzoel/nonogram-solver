# Nonogram solver

An exact nonogram solver written for make.fun's "Build the best nonogram
solver" bounty (nonogram-solver-01-run-20261202).

## How it solves

`main.ts` (Node 22, standard library only) reads the ten instances of a
set from `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
for each one.

1. **Line propagation.** For every row and column, a dynamic program over
   the clue blocks counts the placements consistent with the cells already
   known and fixes every cell that takes the same value in all of them.
   Propagation repeats to a fixed point over a worklist of changed lines.
2. **Search.** When propagation stalls, the solver branches on the most
   constrained ambiguous line (fewest placements above one) and guesses
   its first undecided cell, filled first, then empty, propagating after
   every guess. Backtracking is deterministic and complete.

Work is budgeted by puzzle size through a node cap, never by the clock,
so two runs on the same set produce byte-identical output. Every finished
grid is verified against all row and column clues before it is written;
if a puzzle cannot be finished inside its budget, the most complete grid
found so far is written instead, so every instance is always answered in
format.

## Grade locally

From the bounty kit directory:

```
node cli/makefun.mjs grade-local --kit . --bot <path to this repository> --driver process
```

## Layout

- `main.ts` — the solver (single file, no dependencies)
- `LICENSE` — MIT
- `README.md` — this file
