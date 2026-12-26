#!/usr/bin/env python3
"""Exact fastest solver for the sliding 15-puzzle.

Reads every board in the single input file (four lines of four numbers
per board, boards back to back) and writes, one per line, the fewest
number of moves that solves each board.  A move slides one tile into
the blank cell.

Method: A* search guided by additive pattern databases.  The fifteen
tiles are divided into three disjoint groups of five, in three
different divisions.  For one group, a table worked out beforehand
(see make_tables.py) gives, for every arrangement of the group's
tiles, the fewest moves of those tiles that bring them home, the
blank being free to start in whichever cell helps most.  Every real
move slides exactly one tile, belonging to exactly one group of a
division, so the three table values of a division add up to a lower
bound on the moves still needed; the largest of the three divisions'
bounds is the heuristic.  It never overshoots the true optimum, and
the search expands boards in order of moves made plus that bound
(pathmax: a child's bound is never taken below its parent's), so the
first time the solved board is taken from the open list its move
count is proven fewest.  Nothing is guessed and the search never
stops early.

Table encoding: a group's value minus the Manhattan distance of its
tiles is always even and small (0..8), so tables.txt stores half of
that difference, one byte per arrangement, the five tile cells packed
as nibbles into a 20-bit index.  The nine tables (three divisions of
three groups) are deflated and written as base64 text.  At run time
the Manhattan total is maintained move by move, and a division's
bound is Manhattan plus twice the sum of its three stored halves.

Boards are packed into 64-bit integers (one nibble per cell), group
arrangements into 20-bit keys updated incrementally, and the open
list is a bucket queue indexed by f = g + h with the deepest boards
(g largest) taken first inside each bucket.
"""
import base64
import os
import sys
import zlib

# Three divisions of the fifteen tiles into groups of five.
PARTITIONS = [
    [(1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)],
    [(1, 2, 3, 7, 11), (4, 8, 12, 14, 15), (5, 6, 9, 10, 13)],
    [(1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15)],
]

# Neighbour cells of each of the 16 cells.
NEIGHBORS = []
for _cell in range(16):
    _row, _col = divmod(_cell, 4)
    _near = []
    if _row > 0:
        _near.append(_cell - 4)
    if _row < 3:
        _near.append(_cell + 4)
    if _col > 0:
        _near.append(_cell - 1)
    if _col < 3:
        _near.append(_cell + 1)
    NEIGHBORS.append(tuple(_near))
NEIGHBORS = tuple(NEIGHBORS)

# Manhattan distance from each cell to each tile's home cell.
MD = [tuple(abs(cell // 4 - (tile - 1) // 4) + abs(cell % 4 - (tile - 1) % 4)
            for cell in range(16)) if tile else (0,) * 16
      for tile in range(16)]

GOAL = sum(tile << (4 * (tile - 1)) for tile in range(1, 16))


def _tile_info():
    """Per tile: its group and key shift in each division, and MD row."""
    info = []
    for tile in range(16):
        entry = []
        for groups in PARTITIONS:
            for gi, group in enumerate(groups):
                if tile in group:
                    entry += [gi, 4 * group.index(tile)]
        entry.append(MD[tile])
        info.append(tuple(entry))
    return info


TILE = _tile_info()


def load_tables():
    """Unpack the nine residual tables stored beside this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
    size = 1 << 20
    return [raw[i * size:(i + 1) * size] for i in range(9)]


def solve(board, tables):
    """Fewest moves solving one board (a list of 16 ints, 0 = blank)."""
    ta0, ta1, ta2, tb0, tb1, tb2, tc0, tc1, tc2 = tables
    state = 0
    blank = 0
    manh = 0
    keys = [0] * 9
    for cell, tile in enumerate(board):
        state |= tile << (4 * cell)
        if tile:
            manh += MD[tile][cell]
            info = TILE[tile]
            keys[info[0]] |= cell << info[1]
            keys[3 + info[2]] |= cell << info[3]
            keys[6 + info[4]] |= cell << info[5]
        else:
            blank = cell
    ra = ta0[keys[0]] + ta1[keys[1]] + ta2[keys[2]]
    rb = tb0[keys[3]] + tb1[keys[4]] + tb2[keys[5]]
    rc = tc0[keys[6]] + tc1[keys[7]] + tc2[keys[8]]
    h = manh + 2 * max(ra, rb, rc)
    # Open list: buckets[f][g] is a stack of boards; top_g[f] is the
    # largest g that has received a board in bucket f.
    buckets = [[[] for _ in range(96)] for _ in range(160)]
    top_g = [-1] * 160
    buckets[h][0].append((state, blank, manh, *keys))
    top_g[h] = 0
    best = {state: 0}  # board -> fewest moves it has been reached in
    best_get = best.get
    neighbors = NEIGHBORS
    tile_info = TILE
    f = h
    while f < 160:
        stacks = buckets[f]
        g = top_g[f]
        while g >= 0:
            stack = stacks[g]
            while stack:
                (state, blank, manh, a0, a1, a2,
                 b0, b1, b2, c0, c1, c2) = stack.pop()
                if best_get(state, -1) != g:
                    continue  # reached again in fewer moves since
                if state == GOAL:
                    return g
                ng = g + 1
                bshift = 4 * blank
                for cell in neighbors[blank]:
                    tile = (state >> (4 * cell)) & 15
                    nstate = state ^ (tile << (4 * cell)) ^ (tile << bshift)
                    if best_get(nstate, 99) <= ng:
                        continue
                    ga, sa, gb, sb, gc, sc, md = tile_info[tile]
                    da = (blank - cell) << sa
                    if ga == 0:
                        na0, na1, na2 = a0 + da, a1, a2
                    elif ga == 1:
                        na0, na1, na2 = a0, a1 + da, a2
                    else:
                        na0, na1, na2 = a0, a1, a2 + da
                    db = (blank - cell) << sb
                    if gb == 0:
                        nb0, nb1, nb2 = b0 + db, b1, b2
                    elif gb == 1:
                        nb0, nb1, nb2 = b0, b1 + db, b2
                    else:
                        nb0, nb1, nb2 = b0, b1, b2 + db
                    dc = (blank - cell) << sc
                    if gc == 0:
                        nc0, nc1, nc2 = c0 + dc, c1, c2
                    elif gc == 1:
                        nc0, nc1, nc2 = c0, c1 + dc, c2
                    else:
                        nc0, nc1, nc2 = c0, c1, c2 + dc
                    best[nstate] = ng
                    nmanh = manh + md[blank] - md[cell]
                    ra = ta0[na0] + ta1[na1] + ta2[na2]
                    rb = tb0[nb0] + tb1[nb1] + tb2[nb2]
                    rc = tc0[nc0] + tc1[nc1] + tc2[nc2]
                    r = ra if ra > rb else rb
                    if rc > r:
                        r = rc
                    nf = ng + nmanh + 2 * r
                    if nf < f:  # pathmax
                        nf = f
                    buckets[nf][ng].append(
                        (nstate, cell, nmanh, na0, na1, na2,
                         nb0, nb1, nb2, nc0, nc1, nc2))
                    if ng > top_g[nf]:
                        top_g[nf] = ng
            # Children just generated may sit in this same bucket one
            # level deeper than the stack just emptied; take those
            # before moving to shallower boards.
            if g + 1 <= top_g[f] and stacks[g + 1]:
                g += 1
            else:
                g -= 1
        if not any(stacks):
            f += 1
    raise ValueError("unsolvable board")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    if len(names) != 1:
        raise ValueError(f"expected one input file, found {names}")
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        numbers = [int(word) for word in fh.read().split()]
    if len(numbers) % 16:
        raise ValueError("input does not hold whole boards")
    tables = load_tables()
    answers = []
    for i in range(0, len(numbers), 16):
        board = numbers[i:i + 16]
        if sorted(board) != list(range(16)):
            raise ValueError(f"board {i // 16} is not a permutation of 0..15")
        answers.append(str(solve(board, tables)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
