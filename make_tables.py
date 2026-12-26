#!/usr/bin/env python3
"""Build tables.txt, the pattern-database tables main.py reads.

For one group of five tiles the abstract state is the cells of those
tiles plus the blank cell, packed as six nibbles.  Sliding a tile
outside the group into the blank costs 0 (only the blank nibble
changes); sliding a group tile into the blank costs 1.  Distances
from the arrangement with the group home (blank anywhere) are found
layer by layer: the 0-cost closure of a frontier, then one cost-1
step, and so on.  The stored value for an arrangement of the group
is the smallest distance over all blank cells, minus the Manhattan
distance of the group's tiles, halved (the difference is always
even).  Nine such tables -- three divisions of the fifteen tiles
into groups of five -- are concatenated, deflated and written as
base64 text.

This script is only needed to rebuild the tables; main.py itself
uses nothing outside the standard library.  Building uses numpy to
vectorise the layer expansion.
"""
import base64
import zlib

import numpy as np

PARTITIONS = [
    [(1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)],
    [(1, 2, 3, 7, 11), (4, 8, 12, 14, 15), (5, 6, 9, 10, 13)],
    [(1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15)],
]

NEIGH = np.full((16, 4), -1, dtype=np.int32)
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
    NEIGH[_cell, :len(_near)] = _near
ADJ = np.zeros((16, 16), dtype=bool)
for _cell in range(16):
    for _nb in NEIGH[_cell]:
        if _nb >= 0:
            ADJ[_cell, _nb] = True


def build_group(group):
    """Residual table (bytes, 16**5) for one group of five tiles."""
    dist = np.full(1 << 24, 255, dtype=np.uint8)
    base_key = 0
    occupied = 0
    for slot, tile in enumerate(group):
        base_key |= (tile - 1) << (4 * slot)
        occupied |= 1 << (tile - 1)
    seeds = [base_key | (blank << 20) for blank in range(16)
             if not (occupied >> blank) & 1]
    frontier = np.array(seeds, dtype=np.int32)
    dist[frontier] = 0
    depth = 0
    while frontier.size:
        # 0-cost closure: the blank slides through non-group cells.
        layer = frontier
        while layer.size:
            blank = layer >> 20
            occ = np.zeros(layer.shape, dtype=np.int32)
            for slot in range(5):
                occ |= 1 << ((layer >> (4 * slot)) & 15)
            nxt = []
            for k in range(4):
                nb = NEIGH[blank, k]
                ok = (nb >= 0) & (((occ >> np.maximum(nb, 0)) & 1) == 0)
                cand = (layer[ok] & ~(15 << 20)) | (nb[ok] << 20)
                cand = cand[dist[cand] == 255]
                if cand.size:
                    dist[cand] = depth
                    nxt.append(cand)
            layer = (np.unique(np.concatenate(nxt)) if nxt
                     else np.empty(0, dtype=np.int32))
            if layer.size:
                frontier = np.concatenate([frontier, layer])
        # One cost-1 step: a group tile slides into the blank.
        blank = frontier >> 20
        nxt = []
        for slot in range(5):
            pos = (frontier >> (4 * slot)) & 15
            ok = ADJ[blank, pos]
            src = frontier[ok]
            cand = ((src & ~(15 << (4 * slot)) & ~(15 << 20))
                    | (blank[ok] << (4 * slot)) | (pos[ok] << 20))
            cand = cand[dist[cand] == 255]
            if cand.size:
                dist[cand] = depth + 1
                nxt.append(cand)
        frontier = (np.unique(np.concatenate(nxt)) if nxt
                    else np.empty(0, dtype=np.int32))
        depth += 1
    # Smallest distance over the blank cell, per arrangement.
    table = dist.reshape(16, 1 << 20)
    base = np.where(table != 255, table, 255).min(axis=0)
    keys = np.arange(1 << 20)
    manh = np.zeros(1 << 20, dtype=np.int16)
    for slot, tile in enumerate(group):
        cell = (keys >> (4 * slot)) & 15
        home = tile - 1
        manh += np.abs(cell // 4 - home // 4) + np.abs(cell % 4 - home % 4)
    valid = base != 255
    assert ((base[valid].astype(np.int16) - manh[valid]) % 2 == 0).all()
    resid = np.where(valid, (base.astype(np.int16) - manh) // 2, 0)
    return resid.astype(np.uint8).tobytes()


def main():
    raw = b"".join(build_group(group)
                   for groups in PARTITIONS for group in groups)
    packed = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    lines = [packed[i:i + 4000] for i in range(0, len(packed), 4000)]
    with open("tables.txt", "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"tables.txt: {len(packed) + len(lines)} bytes "
          f"from {len(raw)} raw table bytes")


if __name__ == "__main__":
    main()
