"""Generator, constraint solver, and grader for Whim/Sudoku-v0 (Variant Sudoku).

Combines 9x9 Sudoku with four visual variant rules:
- Anti-Knight: equal digits cannot be a chess knight's move apart.
- Killer Cages: dashed regions whose digits are distinct and sum to the target.
- Thermometers: paths along which digits strictly increase from bulb to tip.
- Kropki Dots: white dot = consecutive (|a-b|=1); black dot = double (a=2b or b=2a).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

KNIGHT_DELTAS = (
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
)
ORTHO_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Precomputed peer tables for 0..80 cell indices
CLASSIC_PEERS: tuple[tuple[int, ...], ...] = ()
KNIGHT_PEERS: tuple[tuple[int, ...], ...] = ()
ALL_PEERS: tuple[tuple[int, ...], ...] = ()


def _build_peers() -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
]:
    classic = []
    knight = []
    combined = []
    for r in range(9):
        for c in range(9):
            idx = r * 9 + c
            cp = set()
            for k in range(9):
                cp.add(r * 9 + k)
                cp.add(k * 9 + c)
            br, bc = 3 * (r // 3), 3 * (c // 3)
            for dr in range(3):
                for dc in range(3):
                    cp.add((br + dr) * 9 + (bc + dc))
            cp.discard(idx)

            kp = set()
            for dr, dc in KNIGHT_DELTAS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 9 and 0 <= nc < 9:
                    kp.add(nr * 9 + nc)

            classic.append(tuple(sorted(cp)))
            knight.append(tuple(sorted(kp)))
            combined.append(tuple(sorted(cp | kp)))
    return tuple(classic), tuple(knight), tuple(combined)


CLASSIC_PEERS, KNIGHT_PEERS, ALL_PEERS = _build_peers()

# Min/max possible sum of k distinct digits from 1..9
_MIN_SUM = tuple(sum(range(1, k + 1)) for k in range(10))
_MAX_SUM = tuple(sum(range(10 - k, 10)) for k in range(10))


@dataclass(frozen=True)
class Cage:
    cells: tuple[int, ...]  # cell indices 0..80, sorted
    total: int


@dataclass(frozen=True)
class KropkiDot:
    a: int  # cell index
    b: int  # orthogonally adjacent cell index (a < b)
    kind: str  # "white" (|x-y|=1) or "black" (x=2y or y=2x)


@dataclass(frozen=True)
class Arrow:
    circle: int  # cell index of the sum bulb/circle
    shaft: tuple[int, ...]  # ordered orthogonal path cells whose digits sum to circle


@dataclass(frozen=True)
class VariantPuzzle:
    solution: tuple[int, ...]  # length 81, digits 1..9
    givens: tuple[int, ...]  # length 81, 0 = blank, 1..9 = given
    cages: tuple[Cage, ...]
    thermos: tuple[tuple[int, ...], ...]  # each thermo is bulb -> ... -> tip
    kropki: tuple[KropkiDot, ...]
    whispers: tuple[tuple[int, ...], ...] = ()  # German Whispers: adjacent |a-b| >= 5
    arrows: tuple[Arrow, ...] = ()  # Arrow Sudoku: sum(shaft) == circle


def generate_solution(rng: np.random.Generator) -> tuple[int, ...]:
    """Generate a random valid 9x9 Anti-Knight Sudoku solution via MRV backtracking."""
    avail = [0x1FF] * 81
    grid = [0] * 81

    def backtrack(filled: int) -> bool:
        if filled == 81:
            return True
        best = -1
        best_cnt = 10
        for i in range(81):
            if grid[i] == 0:
                cnt = avail[i].bit_count()
                if cnt == 0:
                    return False
                if cnt < best_cnt:
                    best_cnt = cnt
                    best = i
                    if cnt == 1:
                        break
        mask = avail[best]
        digits = [d for d in range(9) if mask & (1 << d)]
        rng.shuffle(digits)
        for d in digits:
            bit = 1 << d
            grid[best] = d + 1
            saved: list[int] = []
            ok = True
            for p in ALL_PEERS[best]:
                if grid[p] == 0 and (avail[p] & bit):
                    avail[p] ^= bit
                    saved.append(p)
                    if avail[p] == 0:
                        ok = False
                        break
            if ok and backtrack(filled + 1):
                return True
            for p in saved:
                avail[p] |= bit
            grid[best] = 0
        return False

    if not backtrack(0):
        raise RuntimeError("Failed to generate Anti-Knight Sudoku solution")
    return tuple(grid)


def _solve_variant_checked(
    givens: tuple[int, ...] | list[int],
    cages: tuple[Cage, ...],
    thermos: tuple[tuple[int, ...], ...],
    kropki: tuple[KropkiDot, ...],
    whispers: tuple[tuple[int, ...], ...] = (),
    arrows: tuple[Arrow, ...] = (),
    *,
    limit: int = 2,
    anti_knight: bool = True,
    max_nodes: int = 50_000,
) -> tuple[list[tuple[int, ...]], bool]:
    """Find up to `limit` solutions and report whether search finished before `max_nodes`."""
    peers = ALL_PEERS if anti_knight else CLASSIC_PEERS

    # Build per-cell constraint lookup tables
    cell_cage: list[int] = [-1] * 81
    for ci, cage in enumerate(cages):
        for idx in cage.cells:
            cell_cage[idx] = ci

    # For each cell: list of (other_cell, must_be_greater_than_other)
    # (other, True) means grid[cell] > grid[other]; (other, False) means grid[cell] < grid[other]
    thermo_rel: list[list[tuple[int, bool]]] = [[] for _ in range(81)]
    for thermo in thermos:
        for pos in range(len(thermo) - 1):
            lo, hi = thermo[pos], thermo[pos + 1]
            thermo_rel[lo].append((hi, False))  # grid[lo] < grid[hi]
            thermo_rel[hi].append((lo, True))  # grid[hi] > grid[lo]

    kropki_rel: list[list[tuple[int, str]]] = [[] for _ in range(81)]
    for dot in kropki:
        kropki_rel[dot.a].append((dot.b, dot.kind))
        kropki_rel[dot.b].append((dot.a, dot.kind))

    whisper_rel: list[list[int]] = [[] for _ in range(81)]
    for line in whispers:
        for a, b in pairwise(line):
            whisper_rel[a].append(b)
            whisper_rel[b].append(a)

    # Arrows: each cell tracks which arrows it participates in (as circle or shaft)
    cell_arrows: list[list[int]] = [[] for _ in range(81)]
    for ai, arrow in enumerate(arrows):
        cell_arrows[arrow.circle].append(ai)
        for s in arrow.shaft:
            cell_arrows[s].append(ai)

    grid = [0] * 81
    avail = [0x1FF] * 81
    cage_sum = [0] * len(cages)
    cage_rem = [len(c.cells) for c in cages]
    cage_used = [0] * len(cages)

    # Pre-tighten thermometer bounds based on position along thermo
    for thermo in thermos:
        length = len(thermo)
        for pos, idx in enumerate(thermo):
            min_d = pos + 1
            max_d = 9 - (length - 1 - pos)
            allowed = 0
            for d in range(min_d, max_d + 1):
                allowed |= 1 << (d - 1)
            avail[idx] &= allowed

    # Pre-tighten black kropki domains (only {1,2,3,4,6,8} can participate in 2:1)
    black_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 7)
    for dot in kropki:
        if dot.kind == "black":
            avail[dot.a] &= black_mask
            avail[dot.b] &= black_mask

    # Pre-tighten German Whispers (5 can never sit on a whisper line)
    no_five = 0x1FF ^ (1 << 4)
    for line in whispers:
        for idx in line:
            avail[idx] &= no_five

    # Pre-tighten Arrow circles (at least len(shaft) and <= 9) and shafts (at most 9 - (len(shaft)-1))
    for arrow in arrows:
        k = len(arrow.shaft)
        circ_mask = 0
        for d in range(k, 10):
            circ_mask |= 1 << (d - 1)
        avail[arrow.circle] &= circ_mask
        shaft_max = 9 - (k - 1)
        shaft_mask = (1 << shaft_max) - 1
        for s in arrow.shaft:
            avail[s] &= shaft_mask

    def assign(idx: int, val: int, trail: list[tuple[int, int]]) -> bool:
        bit = 1 << (val - 1)
        if not (avail[idx] & bit):
            return False
        grid[idx] = val

        # 1. Peers (row/col/box + optional anti-knight)
        for p in peers[idx]:
            if grid[p] == val:
                return False
            if grid[p] == 0 and (avail[p] & bit):
                trail.append((p, avail[p]))
                avail[p] ^= bit
                if avail[p] == 0:
                    return False

        # 2. Killer cage
        ci = cell_cage[idx]
        if ci != -1:
            if cage_used[ci] & bit:
                return False
            cage_used[ci] |= bit
            cage_sum[ci] += val
            cage_rem[ci] -= 1
            rem = cage_rem[ci]
            target = cages[ci].total
            if rem == 0:
                if cage_sum[ci] != target:
                    return False
            else:
                need = target - cage_sum[ci]
                if need < _MIN_SUM[rem] or need > _MAX_SUM[rem]:
                    return False
                # Remove val from other cells in cage, and if rem == 1 force exact value
                for c_idx in cages[ci].cells:
                    if grid[c_idx] == 0:
                        new_m = avail[c_idx] & ~bit
                        if rem == 1:
                            if 1 <= need <= 9:
                                new_m &= 1 << (need - 1)
                            else:
                                new_m = 0
                        if new_m != avail[c_idx]:
                            trail.append((c_idx, avail[c_idx]))
                            avail[c_idx] = new_m
                            if new_m == 0:
                                return False

        # 3. Thermometers
        for other, must_gt in thermo_rel[idx]:
            if grid[other] != 0:
                if must_gt and not (val > grid[other]):
                    return False
                if not must_gt and not (val < grid[other]):
                    return False
            else:
                if must_gt:
                    # other must be < val
                    allowed = (1 << (val - 1)) - 1
                else:
                    # other must be > val
                    allowed = 0x1FF & ~((1 << val) - 1)
                new_m = avail[other] & allowed
                if new_m != avail[other]:
                    trail.append((other, avail[other]))
                    avail[other] = new_m
                    if new_m == 0:
                        return False

        # 4. Kropki dots
        for other, kind in kropki_rel[idx]:
            if kind == "white":
                allowed = 0
                if val > 1:
                    allowed |= 1 << (val - 2)
                if val < 9:
                    allowed |= 1 << val
            else:
                allowed = 0
                if val % 2 == 0:
                    allowed |= 1 << (val // 2 - 1)
                if val * 2 <= 9:
                    allowed |= 1 << (val * 2 - 1)
            if grid[other] != 0:
                if not (allowed & (1 << (grid[other] - 1))):
                    return False
            else:
                new_m = avail[other] & allowed
                if new_m != avail[other]:
                    trail.append((other, avail[other]))
                    avail[other] = new_m
                    if new_m == 0:
                        return False

        # 5. German Whispers (|a - b| >= 5)
        for other in whisper_rel[idx]:
            allowed = 0
            for d in range(1, 10):
                if abs(d - val) >= 5:
                    allowed |= 1 << (d - 1)
            if grid[other] != 0:
                if not (allowed & (1 << (grid[other] - 1))):
                    return False
            else:
                new_m = avail[other] & allowed
                if new_m != avail[other]:
                    trail.append((other, avail[other]))
                    avail[other] = new_m
                    if new_m == 0:
                        return False

        # 6. Arrows (sum(shaft) == circle)
        for ai in cell_arrows[idx]:
            arrow = arrows[ai]
            c_val = grid[arrow.circle]
            s_sum = 0
            s_open: list[int] = []
            for s in arrow.shaft:
                if grid[s] != 0:
                    s_sum += grid[s]
                else:
                    s_open.append(s)
            rem = len(s_open)
            if c_val != 0:
                if rem == 0:
                    if s_sum != c_val:
                        return False
                else:
                    need = c_val - s_sum
                    if need < rem or need > 9 * rem:
                        return False
                    if rem == 1:
                        s_idx = s_open[0]
                        bit_need = 1 << (need - 1)
                        new_m = avail[s_idx] & bit_need
                        if new_m != avail[s_idx]:
                            trail.append((s_idx, avail[s_idx]))
                            avail[s_idx] = new_m
                            if new_m == 0:
                                return False
            else:
                min_total = s_sum + rem
                max_total = min(9, s_sum + 9 * rem)
                if min_total > 9:
                    return False
                allowed = 0
                for d in range(min_total, max_total + 1):
                    allowed |= 1 << (d - 1)
                new_m = avail[arrow.circle] & allowed
                if new_m != avail[arrow.circle]:
                    trail.append((arrow.circle, avail[arrow.circle]))
                    avail[arrow.circle] = new_m
                    if new_m == 0:
                        return False

        return True

    def unassign(idx: int, val: int, trail: list[tuple[int, int]]) -> None:
        for p, old_m in reversed(trail):
            avail[p] = old_m
        ci = cell_cage[idx]
        if ci != -1:
            bit = 1 << (val - 1)
            if cage_used[ci] & bit:
                cage_used[ci] ^= bit
                cage_sum[ci] -= val
                cage_rem[ci] += 1
        grid[idx] = 0

    # Place initial givens
    filled = 0
    for idx, val in enumerate(givens):
        if val != 0:
            trail: list[tuple[int, int]] = []
            if not assign(idx, int(val), trail):
                return [], True
            filled += 1

    solutions: list[tuple[int, ...]] = []
    nodes = 0
    capped = False

    def search(n_filled: int) -> None:
        nonlocal nodes, capped
        if len(solutions) >= limit:
            return
        if nodes >= max_nodes:
            capped = True
            return
        if n_filled == 81:
            solutions.append(tuple(grid))
            return
        nodes += 1

        # MRV heuristic
        best = -1
        best_cnt = 10
        for i in range(81):
            if grid[i] == 0:
                cnt = avail[i].bit_count()
                if cnt == 0:
                    return
                if cnt < best_cnt:
                    best_cnt = cnt
                    best = i
                    if cnt == 1:
                        break

        mask = avail[best]
        while mask:
            lowbit = mask & -mask
            d = lowbit.bit_length()
            mask ^= lowbit
            trail: list[tuple[int, int]] = []
            if assign(best, d, trail):
                search(n_filled + 1)
            unassign(best, d, trail)
            if len(solutions) >= limit:
                return
            if nodes >= max_nodes:
                capped = True
                return

    search(filled)
    return solutions, not capped


def solve_variant(
    givens: tuple[int, ...] | list[int],
    cages: tuple[Cage, ...],
    thermos: tuple[tuple[int, ...], ...],
    kropki: tuple[KropkiDot, ...],
    whispers: tuple[tuple[int, ...], ...] = (),
    arrows: tuple[Arrow, ...] = (),
    *,
    limit: int = 2,
    anti_knight: bool = True,
    max_nodes: int = 50_000,
) -> list[tuple[int, ...]]:
    """Find up to `limit` valid solutions for a Variant Sudoku puzzle."""
    solutions, _ = _solve_variant_checked(
        givens,
        cages,
        thermos,
        kropki,
        whispers,
        arrows,
        limit=limit,
        anti_knight=anti_knight,
        max_nodes=max_nodes,
    )
    return solutions


def _carve_thermos(
    sol: tuple[int, ...], rng: np.random.Generator, count: int = 5
) -> tuple[tuple[int, ...], ...]:
    """Carve non-overlapping strictly-increasing thermometer paths of length 3..5."""
    used: set[int] = set()
    thermos: list[tuple[int, ...]] = []
    starts = [i for i in range(81) if sol[i] <= 4]
    rng.shuffle(starts)

    for start in starts:
        if len(thermos) >= count:
            break
        if start in used:
            continue
        path = [start]
        cur = start
        target_len = int(rng.integers(3, 6))
        while len(path) < target_len:
            r, c = divmod(cur, 9)
            nbrs = []
            for dr, dc in ORTHO_DELTAS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 9 and 0 <= nc < 9:
                    nxt = nr * 9 + nc
                    if (
                        nxt not in used
                        and nxt not in path
                        and sol[nxt] > sol[cur]
                        and sol[nxt] - sol[cur] <= 3
                    ):
                        nbrs.append(nxt)
            if not nbrs:
                break
            cur = int(nbrs[int(rng.integers(0, len(nbrs)))])
            path.append(cur)
        if len(path) >= 3:
            used.update(path)
            thermos.append(tuple(path))
    return tuple(thermos)


def _carve_cages(
    sol: tuple[int, ...], rng: np.random.Generator, count: int = 8
) -> tuple[Cage, ...]:
    """Carve non-overlapping 2..4 cell Killer cages with distinct digits."""
    used: set[int] = set()
    cages: list[Cage] = []
    order = list(range(81))
    rng.shuffle(order)

    for start in order:
        if len(cages) >= count:
            break
        if start in used:
            continue
        size = int(rng.integers(2, 5))
        cells = [start]
        vals = {sol[start]}
        while len(cells) < size:
            frontier = []
            for idx in cells:
                r, c = divmod(idx, 9)
                for dr, dc in ORTHO_DELTAS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 9 and 0 <= nc < 9:
                        nxt = nr * 9 + nc
                        if (
                            nxt not in used
                            and nxt not in cells
                            and sol[nxt] not in vals
                        ):
                            frontier.append(nxt)
            if not frontier:
                break
            pick = int(frontier[int(rng.integers(0, len(frontier)))])
            cells.append(pick)
            vals.add(sol[pick])
        if len(cells) >= 2:
            used.update(cells)
            cells.sort()
            cages.append(Cage(cells=tuple(cells), total=sum(sol[i] for i in cells)))
    return tuple(cages)


def _carve_kropki(
    sol: tuple[int, ...], rng: np.random.Generator, count: int = 10
) -> tuple[KropkiDot, ...]:
    """Sample white (consecutive) and black (2:1) Kropki dots from adjacent pairs."""
    whites: list[KropkiDot] = []
    blacks: list[KropkiDot] = []
    for r in range(9):
        for c in range(9):
            a = r * 9 + c
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr < 9 and nc < 9:
                    b = nr * 9 + nc
                    va, vb = sol[a], sol[b]
                    if va == 2 * vb or vb == 2 * va:
                        blacks.append(KropkiDot(a=a, b=b, kind="black"))
                    elif abs(va - vb) == 1:
                        whites.append(KropkiDot(a=a, b=b, kind="white"))
    rng.shuffle(blacks)
    rng.shuffle(whites)
    chosen: list[KropkiDot] = []
    used_cells: set[int] = set()
    # Aim for ~half black, ~half white without crowding the same cell with too many dots
    for pool, cap in ((blacks, count // 2), (whites, count - count // 2)):
        added = 0
        for dot in pool:
            if added >= cap:
                break
            if dot.a in used_cells and dot.b in used_cells:
                continue
            chosen.append(dot)
            used_cells.add(dot.a)
            used_cells.add(dot.b)
            added += 1
    return tuple(chosen)


def _carve_whispers(
    sol: tuple[int, ...],
    rng: np.random.Generator,
    blocked: set[int],
    count: int = 3,
) -> tuple[tuple[int, ...], ...]:
    """Carve non-overlapping orthogonal German Whisper lines (adjacent |a-b| >= 5)."""
    used = set(blocked)
    lines: list[tuple[int, ...]] = []
    for min_len in (4, 3, 2):
        if len(lines) >= count:
            break
        starts = [i for i in range(81) if i not in used and sol[i] != 5]
        rng.shuffle(starts)
        for start in starts:
            if len(lines) >= count:
                break
            if start in used:
                continue
            path = [start]
            target_len = max(min_len, int(rng.integers(4, 6)))
            while len(path) < target_len:
                cur = path[-1]
                r, c = divmod(cur, 9)
                nxt: list[int] = []
                for dr, dc in ORTHO_DELTAS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 9 and 0 <= nc < 9:
                        ni = nr * 9 + nc
                        if (
                            ni not in used
                            and ni not in path
                            and abs(sol[ni] - sol[cur]) >= 5
                        ):
                            nxt.append(ni)
                if not nxt:
                    break
                path.append(int(nxt[int(rng.integers(0, len(nxt)))]))
            if len(path) >= min_len:
                lines.append(tuple(path))
                used.update(path)
    return tuple(lines)


def _carve_arrows(
    sol: tuple[int, ...],
    rng: np.random.Generator,
    blocked: set[int],
    count: int = 3,
) -> tuple[Arrow, ...]:
    """Carve non-overlapping orthogonal Arrows whose shaft digits sum to the circle digit."""
    used = set(blocked)
    arrows: list[Arrow] = []

    def dfs(
        circ: int,
        target: int,
        cur: int,
        shaft: list[int],
        total: int,
        found: list[tuple[int, ...]],
    ) -> None:
        if len(found) >= 6:
            return
        if len(shaft) >= 2 and total == target:
            found.append(tuple(shaft))
            return
        if len(shaft) >= 3 or total >= target:
            return
        r, c = divmod(cur, 9)
        for dr, dc in ORTHO_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 9 and 0 <= nc < 9:
                ni = nr * 9 + nc
                if (
                    ni != circ
                    and ni not in used
                    and ni not in shaft
                    and total + sol[ni] <= target
                ):
                    dfs(circ, target, ni, [*shaft, ni], total + sol[ni], found)

    circles = [i for i in range(81) if i not in used and sol[i] >= 4]
    rng.shuffle(circles)
    for circ in circles:
        if len(arrows) >= count:
            break
        if circ in used:
            continue
        found: list[tuple[int, ...]] = []
        dfs(circ, sol[circ], circ, [], 0, found)
        if found:
            pick = found[int(rng.integers(0, len(found)))]
            arrows.append(Arrow(circle=circ, shaft=pick))
            used.add(circ)
            used.update(pick)
    return tuple(arrows)


def generate_puzzle(
    rng: np.random.Generator, target_givens: int = 3
) -> VariantPuzzle:
    """Generate a very sparse, uniquely-solvable 6-variant Sudoku puzzle."""
    sol = generate_solution(rng)
    thermos = _carve_thermos(sol, rng, count=3)
    line_used = {idx for t in thermos for idx in t}
    whispers = _carve_whispers(sol, rng, blocked=line_used, count=3)
    line_used.update(idx for w in whispers for idx in w)
    arrows = _carve_arrows(sol, rng, blocked=line_used, count=3)
    cages = _carve_cages(sol, rng, count=5)
    kropki = _carve_kropki(sol, rng, count=6)

    # Start from all 81 givens and greedily prune while preserving proven uniqueness
    givens = list(sol)
    order = list(range(81))
    rng.shuffle(order)

    remaining = 81
    for idx in order:
        if remaining <= target_givens:
            break
        backup = givens[idx]
        givens[idx] = 0
        sols, exhausted = _solve_variant_checked(
            givens, cages, thermos, kropki, whispers, arrows, limit=2, max_nodes=10_000
        )
        if exhausted and len(sols) == 1:
            remaining -= 1
        else:
            givens[idx] = backup

    return VariantPuzzle(
        solution=sol,
        givens=tuple(givens),
        cages=cages,
        thermos=thermos,
        kropki=kropki,
        whispers=whispers,
        arrows=arrows,
    )


def grade_grid(
    grid: list[int] | tuple[int, ...],
    puzzle: VariantPuzzle,
) -> tuple[bool, str]:
    """Verify a submitted 81-cell grid against every classic and variant constraint."""
    if len(grid) != 81:
        return False, f"expected 81 digits, got {len(grid)}"
    for i, v in enumerate(grid):
        if not (1 <= v <= 9):
            r, c = divmod(i, 9)
            return False, f"R{r + 1}C{c + 1} has invalid digit {v}"

    # 1. Givens
    for i, g in enumerate(puzzle.givens):
        if g != 0 and grid[i] != g:
            r, c = divmod(i, 9)
            return False, f"R{r + 1}C{c + 1} overwrote given {g} with {grid[i]}"

    # 2. Rows, columns, 3x3 boxes
    for r in range(9):
        row = [grid[r * 9 + c] for c in range(9)]
        if len(set(row)) != 9:
            return False, f"row R{r + 1} has duplicate digits"
    for c in range(9):
        col = [grid[r * 9 + c] for r in range(9)]
        if len(set(col)) != 9:
            return False, f"column C{c + 1} has duplicate digits"
    for br in range(3):
        for bc in range(3):
            box = [
                grid[(br * 3 + dr) * 9 + (bc * 3 + dc)]
                for dr in range(3)
                for dc in range(3)
            ]
            if len(set(box)) != 9:
                return False, f"3x3 box ({br + 1},{bc + 1}) has duplicate digits"

    # 3. Anti-Knight
    for i in range(81):
        v = grid[i]
        for p in KNIGHT_PEERS[i]:
            if p > i and grid[p] == v:
                r1, c1 = divmod(i, 9)
                r2, c2 = divmod(p, 9)
                return (
                    False,
                    f"anti-knight violation: R{r1 + 1}C{c1 + 1} and R{r2 + 1}C{c2 + 1} both have {v}",
                )

    # 4. Killer cages
    for cage in puzzle.cages:
        vals = [grid[i] for i in cage.cells]
        if len(set(vals)) != len(vals):
            r, c = divmod(cage.cells[0], 9)
            return False, f"killer cage at R{r + 1}C{c + 1} has duplicate digits"
        if sum(vals) != cage.total:
            r, c = divmod(cage.cells[0], 9)
            return (
                False,
                f"killer cage at R{r + 1}C{c + 1} sums to {sum(vals)}, expected {cage.total}",
            )

    # 5. Thermometers
    for thermo in puzzle.thermos:
        for a, b in pairwise(thermo):
            if not (grid[a] < grid[b]):
                r1, c1 = divmod(a, 9)
                r2, c2 = divmod(b, 9)
                return (
                    False,
                    f"thermometer violation: R{r1 + 1}C{c1 + 1}={grid[a]} not < R{r2 + 1}C{c2 + 1}={grid[b]}",
                )

    # 6. Kropki dots
    for dot in puzzle.kropki:
        va, vb = grid[dot.a], grid[dot.b]
        r1, c1 = divmod(dot.a, 9)
        r2, c2 = divmod(dot.b, 9)
        if dot.kind == "white" and abs(va - vb) != 1:
            return (
                False,
                f"white kropki dot violation: R{r1 + 1}C{c1 + 1}={va} and R{r2 + 1}C{c2 + 1}={vb} are not consecutive",
            )
        if dot.kind == "black" and not (va == 2 * vb or vb == 2 * va):
            return (
                False,
                f"black kropki dot violation: R{r1 + 1}C{c1 + 1}={va} and R{r2 + 1}C{c2 + 1}={vb} are not 2:1",
            )

    # 7. German Whispers
    for line in puzzle.whispers:
        for a, b in pairwise(line):
            if abs(grid[a] - grid[b]) < 5:
                r1, c1 = divmod(a, 9)
                r2, c2 = divmod(b, 9)
                return (
                    False,
                    f"german whisper violation: |R{r1 + 1}C{c1 + 1}={grid[a]} - R{r2 + 1}C{c2 + 1}={grid[b]}| < 5",
                )

    # 8. Arrows
    for arrow in puzzle.arrows:
        shaft_sum = sum(grid[s] for s in arrow.shaft)
        if shaft_sum != grid[arrow.circle]:
            r, c = divmod(arrow.circle, 9)
            return (
                False,
                f"arrow violation at R{r + 1}C{c + 1}: shaft sums to {shaft_sum}, expected {grid[arrow.circle]}",
            )

    return True, "solved variant sudoku"
