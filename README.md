# Sliding 15-Puzzle Blitz: Fastest Solver

![make.fun bounty](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)
![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/qaz19qpl/sliding-15-puzzle-20261226/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/qaz19qpl/sliding-15-puzzle-20261226/reward.svg)

An exact solver for the sliding 15-puzzle, built for the
[Sliding 15-Puzzle Blitz: Fastest Solver](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
bounty on [make.fun](https://make.fun) (referral code `mq95vk6b`).

The program reads every board in the input file (four lines of four
numbers per board, boards back to back) and writes the fewest number
of moves that solves each board, one per line. Every answer is
proven optimal by the search itself: A* guided by additive pattern
databases (three divisions of the fifteen tiles into groups of five,
tables precomputed in `tables.txt`), expanding boards in order of
moves made plus an admissible lower bound until the solved board is
reached. No answer is guessed and the search never stops early.

## Files

- `main.py` — the solver (Python 3.13, standard library only). It
  reads the single `.in` file in `$MAKEFUN_INPUT_DIR` (default
  `/input`) and writes the matching `.out` file to
  `$MAKEFUN_OUTPUT_DIR` (default `/output`).
- `tables.txt` — nine pattern-database tables, deflated and written
  as base64 text: for each group of five tiles, half the excess of
  the group's fewest tile moves over its Manhattan distance, indexed
  by the packed tile cells.
- `make_tables.py` — rebuilds `tables.txt` from scratch (uses numpy;
  not needed to run the solver).

## Method in short

For one group of five tiles, a breadth-first search over the abstract
state (the group's tile cells plus the blank) gives the fewest moves
of those tiles that bring them home, sliding other tiles for free.
Summing the three groups of a division lower-bounds the moves left,
because each real move slides a tile of exactly one group. The
heuristic is the best of three such divisions. Boards are packed
into 64-bit integers and the open list is a bucket queue by
f = g + h, deepest boards first inside each bucket.
