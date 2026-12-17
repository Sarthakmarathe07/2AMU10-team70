#  (C) Copyright Wieger Wesselink 2021. Distributed under the GPL-3.0-or-later
#  Software License, (See accompanying file LICENSE or copy at
#  https://www.gnu.org/licenses/gpl-3.0.txt)

import random
import time
import copy
from competitive_sudoku.sudoku import GameState, Move, SudokuBoard, TabooMove
import competitive_sudoku.sudokuai


# ===========================================================================
# PART 1 - MOVES  (Mert)
#
#   get_legal_moves(state)    -> list of all legal Moves for the player to move
#   apply_move(state, move)   -> NEW GameState after the move (input is not changed)
#   move_points(board, sq)    -> points earned by the move just placed on `sq`
#   pass_turn(state)          -> NEW GameState where the player skipped their turn
#   is_board_full(state)      -> True when the sudoku is completed (game over)
#
# How search should use these (rules: a player with no allowed empty cell skips):
#   if is_board_full(state):            -> game over
#   moves = get_legal_moves(state)
#   if not moves:                       -> player skips: state = pass_turn(state)
#       moves = get_legal_moves(state)
#       if not moves:                   -> neither player can move: treat as game over
# ===========================================================================

# Points for completing 0, 1, 2 or 3 regions (row / column / block) with one move
POINTS = [0, 1, 3, 7]


def get_legal_moves(state: GameState) -> list:
    """All moves that don't immediately lose: empty + allowed cell, value not already
    in the same row/column/block, and not a known taboo move."""
    board = state.board
    N = board.N
    h, w = board.region_height(), board.region_width()   # block = h rows x w columns
    blocks_per_row = N // w
    empty = SudokuBoard.empty

    # Which values are already used in each row / column / block (one pass over the board)
    rows = [set() for _ in range(N)]
    cols = [set() for _ in range(N)]
    blocks = [set() for _ in range(N)]
    for k, v in enumerate(board.squares):
        if v != empty:
            r, c = divmod(k, N)
            rows[r].add(v)
            cols[c].add(v)
            blocks[(r // h) * blocks_per_row + c // w].add(v)

    # Cells this player may play in. None = classic game (every cell allowed)
    squares = state.player_squares()
    if squares is None:
        squares = [(r, c) for r in range(N) for c in range(N)]

    taboo = {(t.square, t.value) for t in state.taboo_moves}

    moves = []
    for (r, c) in dict.fromkeys(squares):          # dedupe, keep order
        if board.get((r, c)) != empty:
            continue
        used = rows[r] | cols[c] | blocks[(r // h) * blocks_per_row + c // w]
        for v in range(1, N + 1):
            if v not in used and ((r, c), v) not in taboo:
                moves.append(Move((r, c), v))
    return moves


def move_points(board: SudokuBoard, square) -> int:
    """Call AFTER the value is placed. Counts how many regions the move completed."""
    N = board.N
    h, w = board.region_height(), board.region_width()
    empty = SudokuBoard.empty
    r, c = square

    completed = 0
    if all(board.get((r, j)) != empty for j in range(N)):
        completed += 1
    if all(board.get((i, c)) != empty for i in range(N)):
        completed += 1
    r0, c0 = (r // h) * h, (c // w) * w
    if all(board.get((i, j)) != empty
           for i in range(r0, r0 + h) for j in range(c0, c0 + w)):
        completed += 1
    return POINTS[completed]


def apply_move(state: GameState, move: Move) -> GameState:
    """Simulate a (legal, non-taboo) move: place the value, add the points,
    mark the cell as occupied, switch player. Returns a new state."""
    new = copy.copy(state)                         # shallow copy = fast
    new.board = copy.copy(state.board)
    new.board.squares = state.board.squares.copy()
    new.board.put(move.square, move.value)

    player = state.current_player                  # 1 or 2
    new.scores = state.scores.copy()
    new.scores[player - 1] += move_points(new.board, move.square)
    new.moves = state.moves + [move]

    if not state.is_classic_game():
        if player == 1:
            new.occupied_squares1 = state.occupied_squares1 + [move.square]
        else:
            new.occupied_squares2 = state.occupied_squares2 + [move.square]

    new.current_player = 3 - player
    return new


def pass_turn(state: GameState) -> GameState:
    """No allowed empty cell -> the player skips their turn. Only the player changes."""
    new = copy.copy(state)
    new.current_player = 3 - state.current_player
    return new


def is_board_full(state: GameState) -> bool:
    return SudokuBoard.empty not in state.board.squares



# ===========================================================================
# PART 2 - SEARCH  (A2: solver-guided search on a fast engine)
#
#   NEW IN A2 (compared to team70_A1):
#     1) At the start of every turn a small sudoku solver finds one complete
#        solution of the current board.
#     2) The search only plays the solution's value in each cell. Points only
#        depend on WHICH cell is filled, not the value, so this loses nothing,
#        but it makes the tree ~5-10x smaller -> the search looks deeper.
#        It also means every move we play is accepted by the oracle.
#     3) The solver PROVES that some moves make the sudoku unsolvable. Those are
#        used as a guaranteed "pass" (skip a turn on purpose).
#     If the solver ever fails, the agent falls back to the A1 behaviour.
#
#   The search does NOT copy a GameState for every move. It keeps the board as
#   flat lists and bitmasks and changes it in place (make / unmake), which is
#   many times faster, so it looks deeper in the same time.
#   It follows exactly the same rules as Part 1 (checked on 2000+ positions):
#   same legal moves, same points, same allowed cells.
#
#   Search = PVS (a variant of alpha-beta with the same result) with:
#     - iterative deepening (depth 1, 2, 3, ... until the time runs out)
#     - aspiration windows (search near last depth's value first)
#     - a transposition table (remember positions we already searched)
#     - move ordering: best move from the table, scoring moves, killer moves
#     - quiescence search (at the end of the depth, keep looking at moves that
#       complete a region, so we don't stop in the middle of an exchange)
#     - the pass trick (a hopeless move = skip a turn on purpose)
# ===========================================================================

WIN = 10_000_000   # POINTS comes from Part 1
USE_LMR = True     # late move reductions (see Searcher.search); False = exact alpha-beta
INF = 10 ** 12


class _OutOfBudget(Exception):
    pass


UNKNOWN = 'unknown'


def solve_sudoku(board, N, h, w, taboo_mask=None, budget=20000):
    """Find ONE complete solution of the sudoku with depth-first search.
    board: flat list (0 = empty). taboo_mask: {cell: bitmask of values not allowed}.
    Returns the solved flat list, None if there is no solution, or UNKNOWN if it
    gave up after `budget` steps."""
    NN = N * N
    bpr = N // w
    full = ((1 << (N + 1)) - 1) & ~1
    rc = [(k // N, k % N, ((k // N) // h) * bpr + (k % N) // w) for k in range(NN)]
    b = list(board)
    row = [0] * N; col = [0] * N; blk = [0] * N
    for k, v in enumerate(b):
        if v:
            r, c, bk = rc[k]
            bit = 1 << v
            if (row[r] | col[c] | blk[bk]) & bit:
                return None
            row[r] |= bit; col[c] |= bit; blk[bk] |= bit
    empties = [k for k in range(NN) if b[k] == 0]
    tab = taboo_mask or {}
    steps = [0]

    def rec():
        steps[0] += 1
        if steps[0] > budget:
            raise _OutOfBudget
        best, best_m, best_n = -1, 0, N + 1
        for k in empties:
            if b[k] == 0:
                r, c, bk = rc[k]
                m = full & ~(row[r] | col[c] | blk[bk]) & ~tab.get(k, 0)
                n = bin(m).count('1')
                if n == 0:
                    return False
                if n < best_n:
                    best, best_m, best_n = k, m, n
                    if n == 1:
                        break
        if best < 0:
            return True
        r, c, bk = rc[best]
        m = best_m
        while m:
            low = m & -m
            m ^= low
            b[best] = low.bit_length() - 1
            row[r] |= low; col[c] |= low; blk[bk] |= low
            if rec():
                return True
            row[r] ^= low; col[c] ^= low; blk[bk] ^= low
        b[best] = 0
        return False

    try:
        return b if rec() else None
    except _OutOfBudget:
        return UNKNOWN


class Engine:
    def __init__(self, gs):
        b = gs.board
        N = b.N
        h, w = b.region_height(), b.region_width()
        self.N = N
        NN = N * N
        self.NN = NN
        self.full = ((1 << (N + 1)) - 1) & ~1          # bits 1..N
        self.board = list(b.squares)
        self.rc = [(k // N, k % N, ((k // N) // h) * (N // w) + (k % N) // w) for k in range(NN)]

        self.row = [0] * N; self.col = [0] * N; self.blk = [0] * N
        self.rowE = [0] * N; self.colE = [0] * N; self.blkE = [0] * N
        self.empties = 0
        for k, v in enumerate(self.board):
            r, c, bk = self.rc[k]
            if v:
                bit = 1 << v
                self.row[r] |= bit; self.col[c] |= bit; self.blk[bk] |= bit
            else:
                self.rowE[r] += 1; self.colE[c] += 1; self.blkE[bk] += 1
                self.empties += 1

        self.peers = []
        for k in range(NN):
            r, c, bk = self.rc[k]
            self.peers.append([q for q in range(NN) if q != k and
                               (self.rc[q][0] == r or self.rc[q][1] == c or self.rc[q][2] == bk)])
        self.nbrs = []
        for k in range(NN):
            r, c = divmod(k, N)
            self.nbrs.append([(r + dr) * N + (c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                              if (dr or dc) and 0 <= r + dr < N and 0 <= c + dc < N])

        self.classic = gs.is_classic_game()
        self.base = [None, [False] * NN, [False] * NN]
        self.adj = [None, [0] * NN, [0] * NN]
        if not self.classic:
            for p, allowed, occ in ((1, gs.allowed_squares1, gs.occupied_squares1),
                                    (2, gs.allowed_squares2, gs.occupied_squares2)):
                for (r, c) in (allowed or []):
                    self.base[p][r * N + c] = True
                for (r, c) in (occ or []):
                    for q in self.nbrs[r * N + c]:
                        self.adj[p][q] += 1

        self.scores = list(gs.scores)
        self.player = gs.current_player
        self.h, self.w = h, w
        self.sol = None          # A2: one full solution of the sudoku (or None = A1 mode)
        self.pass_moves = []     # A2: moves PROVEN to make the sudoku unsolvable
        self.taboo = set((t.square[0] * N + t.square[1], t.value) for t in gs.taboo_moves)

        rnd = random.Random(12345)
        self.Zv = [[rnd.getrandbits(64) for _ in range(N + 1)] for _ in range(NN)]
        self.Zo = [None, [rnd.getrandbits(64) for _ in range(NN)], [rnd.getrandbits(64) for _ in range(NN)]]
        self.Zside = rnd.getrandbits(64)
        self.Zt = [[rnd.getrandbits(64) for _ in range(N + 1)] for _ in range(NN)]   # taboo moves
        self.hash = 0
        for (k, v) in self.taboo:
            self.hash ^= self.Zt[k][v]
        for k, v in enumerate(self.board):
            if v:
                self.hash ^= self.Zv[k][v]
        if not self.classic:
            for p, occ in ((1, gs.occupied_squares1), (2, gs.occupied_squares2)):
                for (r, c) in (occ or []):
                    self.hash ^= self.Zo[p][r * N + c]
        if self.player == 2:
            self.hash ^= self.Zside

    # ---------------- queries ----------------
    def cand(self, k):
        r, c, bk = self.rc[k]
        return self.full & ~(self.row[r] | self.col[c] | self.blk[bk])

    def allowed(self, p):
        board = self.board
        if self.classic:
            return [k for k in range(self.NN) if board[k] == 0]
        base, adj = self.base[p], self.adj[p]
        return [k for k in range(self.NN) if board[k] == 0 and (adj[k] or base[k])]

    def gain(self, k):
        """Points for filling cell k now (value doesn't matter)."""
        r, c, bk = self.rc[k]
        return POINTS[(self.rowE[r] == 1) + (self.colE[c] == 1) + (self.blkE[bk] == 1)]

    def hopeless_marks(self):
        """Set of (cell, value) moves that certainly make the sudoku unsolvable."""
        marks = set()
        board, row, col, blk, rc, full, peers = self.board, self.row, self.col, self.blk, self.rc, self.full, self.peers
        for k in range(self.NN):
            if board[k] == 0:
                r, c, bk = rc[k]
                m = full & ~(row[r] | col[c] | blk[bk])
                if m and m & (m - 1) == 0:
                    v = m.bit_length() - 1
                    for q in peers[k]:
                        if board[q] == 0:
                            marks.add((q, v))
        return marks

    def values(self, mask, _cache={}):
        """List of the values in a bitmask (cached)."""
        vs = _cache.get(mask)
        if vs is None:
            vs = _cache[mask] = [v for v in range(1, mask.bit_length()) if mask >> v & 1]
        return vs

    def moves(self, p, one_value_per_cell=False):
        """(normal moves, one hopeless move or None) for player p."""
        if self.sol is not None:
            return self.solution_moves(p)
        marks = self.hopeless_marks()
        taboo = self.taboo
        normal, hopeless = [], None
        row, col, blk, rc, full, values = self.row, self.col, self.blk, self.rc, self.full, self.values
        for k in self.allowed(p):
            r, c, bk = rc[k]
            picked = False
            for v in values(full & ~(row[r] | col[c] | blk[bk])):
                if (k, v) in taboo:
                    continue
                if (k, v) in marks:
                    if hopeless is None:
                        hopeless = (k, v)
                    continue
                if one_value_per_cell and picked:
                    continue
                normal.append((k, v))
                picked = True
        return normal, hopeless

    def solution_moves(self, p):
        """A2: one move per allowed cell (the solution's value) + one proven pass."""
        sol, taboo, board = self.sol, self.taboo, self.board
        allowed = self.allowed(p)
        normal = [(k, sol[k]) for k in allowed if (k, sol[k]) not in taboo]
        if not allowed:
            return normal, None
        allowed_set = set(allowed)
        row, col, blk, rc, full = self.row, self.col, self.blk, self.rc, self.full
        # a) a pass the solver proved at the start of the turn (if still legal here)
        for (k, v) in self.pass_moves:
            if board[k] == 0 and k in allowed_set and (k, v) not in taboo:
                r, c, bk = rc[k]
                if not (row[r] | col[c] | blk[bk]) >> v & 1:
                    return normal, (k, v)
        # b) the quick certain check, done in THIS position: an empty cell q has only
        #    one possible value v; putting v in a neighbour k leaves q with nothing.
        peers = self.peers
        for q in range(self.NN):
            if board[q] == 0:
                r, c, bk = rc[q]
                m = full & ~(row[r] | col[c] | blk[bk])
                if m and m & (m - 1) == 0:
                    v = m.bit_length() - 1
                    for k in peers[q]:
                        if board[k] == 0 and k in allowed_set and (k, v) not in taboo:
                            r2, c2, bk2 = rc[k]
                            if not (row[r2] | col[c2] | blk[bk2]) >> v & 1:
                                return normal, (k, v)
        return normal, None

    def has_move(self, p):
        if self.sol is not None:
            normal, hopeless = self.solution_moves(p)
            return bool(normal) or hopeless is not None
        taboo = self.taboo
        for k in self.allowed(p):
            m = self.cand(k)
            while m:
                low = m & -m
                if (k, low.bit_length() - 1) not in taboo:
                    return True
                m ^= low
        return False

    # ---------------- changes ----------------
    def make(self, k, v):
        r, c, bk = self.rc[k]
        bit = 1 << v
        p = self.player
        self.board[k] = v
        self.row[r] |= bit; self.col[c] |= bit; self.blk[bk] |= bit
        self.rowE[r] -= 1; self.colE[c] -= 1; self.blkE[bk] -= 1
        self.empties -= 1
        pts = POINTS[(self.rowE[r] == 0) + (self.colE[c] == 0) + (self.blkE[bk] == 0)]
        self.scores[p - 1] += pts
        if not self.classic:
            a = self.adj[p]
            for q in self.nbrs[k]:
                a[q] += 1
            self.hash ^= self.Zo[p][k]
        self.hash ^= self.Zv[k][v] ^ self.Zside
        self.player = 3 - p
        return pts

    def unmake(self, k, v, pts):
        p = 3 - self.player
        self.player = p
        r, c, bk = self.rc[k]
        bit = 1 << v
        self.board[k] = 0
        self.row[r] &= ~bit; self.col[c] &= ~bit; self.blk[bk] &= ~bit
        self.rowE[r] += 1; self.colE[c] += 1; self.blkE[bk] += 1
        self.empties += 1
        self.scores[p - 1] -= pts
        if not self.classic:
            a = self.adj[p]
            for q in self.nbrs[k]:
                a[q] -= 1
            self.hash ^= self.Zo[p][k]
        self.hash ^= self.Zv[k][v] ^ self.Zside

    def pass_with(self, k, v):
        self.taboo.add((k, v))
        self.player = 3 - self.player
        self.hash ^= self.Zside ^ self.Zt[k][v]

    def unpass_with(self, k, v):
        self.taboo.discard((k, v))
        self.player = 3 - self.player
        self.hash ^= self.Zside ^ self.Zt[k][v]

    def skip(self):
        self.player = 3 - self.player
        self.hash ^= self.Zside

    # =======================================================================
    # PART 3 - EVALUATION
    #   static_eval(): how good the position is for the player to move.
    #   Must return a whole number. Points count x100, so small extras
    #   (like the room-to-play bonus) never outweigh a real point.
    # =======================================================================
    def final_value(self):
        p = self.player
        d = self.scores[p - 1] - self.scores[2 - p]
        return (WIN if d > 0 else -WIN if d < 0 else 0) + 100 * d

    def static_eval(self):
        """Points difference (x100) + small bonus for having more room to play."""
        p = self.player
        d = 100 * (self.scores[p - 1] - self.scores[2 - p])
        if not self.classic:
            d += 3 * (len(self.allowed(p)) - len(self.allowed(3 - p)))
        return d


class Searcher:
    """Alpha-beta family search on an Engine with a transposition table."""

    EXACT, LOWER, UPPER = 0, 1, 2

    def __init__(self, eng, one_value_per_cell=False, use_qsearch=True):
        self.e = eng
        self.tt = {}
        self.one = one_value_per_cell
        self.use_q = use_qsearch
        self.killers = {}
        self.history = {}

    def key(self):
        e = self.e
        return (e.hash, e.scores[0] - e.scores[1])

    def ordered(self, normal, hopeless, depth, tt_move, shuffle=False):
        e = self.e
        hist = self.history
        kill = self.killers.get(depth, ())
        def score(m):
            s = e.gain(m[0]) * 1000
            if m == tt_move:
                s += 10 ** 7
            elif m in kill:
                s += 500
            return s + hist.get(m, 0) / 1000.0
        if shuffle:
            random.shuffle(normal)
        normal.sort(key=score, reverse=True)
        opts = [('m', m) for m in normal]
        if hopeless is not None:
            opts.append(('p', hopeless))
        return opts

    def qsearch(self, alpha, beta, qdepth):
        """Only look at moves that complete a region, until things are quiet."""
        e = self.e
        if e.empties == 0:
            return e.final_value()
        stand = e.static_eval()
        if stand >= beta or qdepth == 0:
            return stand
        if stand > alpha:
            alpha = stand
        p = e.player
        best = stand
        seen = set()
        for k in e.allowed(p):
            if k in seen or e.gain(k) == 0:
                continue
            if e.sol is not None:
                v = e.sol[k]
                if (k, v) in e.taboo:
                    continue
            else:
                m = e.cand(k)
                while m:
                    low = m & -m
                    v = low.bit_length() - 1
                    m ^= low
                    if (k, v) not in e.taboo:
                        break
                else:
                    continue
            seen.add(k)
            pts = e.make(k, v)
            val = -self.qsearch(-beta, -alpha, qdepth - 1)
            e.unmake(k, v, pts)
            if val > best:
                best = val
                if val > alpha:
                    alpha = val
                    if alpha >= beta:
                        break
        return best

    def search(self, depth, alpha, beta, pvs=True):
        e = self.e
        if e.empties == 0:
            return e.final_value()
        alpha0 = alpha
        key = self.key()
        ent = self.tt.get(key)
        tt_move = None
        if ent is not None:
            d, val, flag, tt_move = ent
            if d >= depth:
                if flag == self.EXACT:
                    return val
                if flag == self.LOWER and val >= beta:
                    return val
                if flag == self.UPPER and val <= alpha:
                    return val

        p = e.player
        best, best_move = -INF, None
        first = True
        if tt_move is not None and depth > 0 and (tt_move[1], tt_move[2]) not in e.taboo:
            kind, k, v = tt_move
            if kind == 'm':
                pts = e.make(k, v)
            else:
                e.pass_with(k, v)
            val = -self.search(depth - 1, -beta, -alpha, pvs)
            if kind == 'm':
                e.unmake(k, v, pts)
            else:
                e.unpass_with(k, v)
            first = False
            best, best_move = val, tt_move
            if val > alpha:
                alpha = val
                if alpha >= beta:
                    self.tt[key] = (depth, best, self.LOWER, best_move)
                    return best

        normal, hopeless = e.moves(p, self.one)
        if not normal and hopeless is None:
            if not e.has_move(3 - p):
                return e.final_value()
            e.skip()
            val = -self.search(depth, -beta, -alpha, pvs)
            e.skip()
            return val

        if depth <= 0:
            return self.qsearch(alpha, beta, 6) if self.use_q else e.static_eval()

        skip_move = (tt_move[1], tt_move[2]) if tt_move is not None and not first else None
        tried_cells = set()
        n_searched = 0
        for kind, (k, v) in self.ordered(normal, hopeless, depth, None):
            if (k, v) == skip_move:
                tried_cells.add(k)
                continue
            # Late move reduction: a quiet move late in the list (or another value
            # for a cell we already tried) is first searched one or two levels less
            # deep. Only if it looks better than our best so far, it gets a full search.
            # Every legal move is still searched.
            reduce = 0
            if USE_LMR and depth >= 3 and n_searched >= 3 and kind == 'm' and e.gain(k) == 0:
                reduce = 2 if k in tried_cells else 1
            tried_cells.add(k)
            n_searched += 1
            if kind == 'm':
                pts = e.make(k, v)
            else:
                e.pass_with(k, v)
            if pvs and not first:
                val = -self.search(depth - 1 - reduce, -alpha - 1, -alpha, pvs)
                if reduce and val > alpha:
                    val = -self.search(depth - 1, -alpha - 1, -alpha, pvs)
                if alpha < val < beta:
                    val = -self.search(depth - 1, -beta, -val, pvs)
            else:
                val = -self.search(depth - 1, -beta, -alpha, pvs)
            if kind == 'm':
                e.unmake(k, v, pts)
            else:
                e.unpass_with(k, v)
            first = False
            if val > best:
                best, best_move = val, (kind, k, v)
                if val > alpha:
                    alpha = val
                    if alpha >= beta:
                        if kind == 'm':
                            ks = self.killers.setdefault(depth, [])
                            if (k, v) not in ks:
                                ks.insert(0, (k, v)); del ks[2:]
                            self.history[(k, v)] = self.history.get((k, v), 0) + depth * depth
                        break

        flag = self.UPPER if best <= alpha0 else self.LOWER if best >= beta else self.EXACT
        self.tt[key] = (depth, best, flag, best_move)
        return best

    def root_moves(self):
        e = self.e
        normal, hopeless = e.moves(e.player, self.one)
        return self.ordered(normal, hopeless, 99, None, shuffle=True)

    def search_root(self, depth, alpha, beta, opts, pvs, on_better):
        """Search all root options. Returns (best value, best option, values)."""
        e = self.e
        best, best_opt = -INF, None
        vals = []
        for i, (kind, (k, v)) in enumerate(opts):
            if kind == 'm':
                pts = e.make(k, v)
            else:
                e.pass_with(k, v)
            if pvs and i > 0:
                val = -self.search(depth - 1, -alpha - 1, -alpha, pvs)
                if alpha < val < beta:
                    val = -self.search(depth - 1, -beta, -val, pvs)
            else:
                val = -self.search(depth - 1, -beta, -alpha, pvs)
            if kind == 'm':
                e.unmake(k, v, pts)
            else:
                e.unpass_with(k, v)
            vals.append(val)
            if val > best:
                best, best_opt = val, (kind, (k, v))
                if val > alpha:
                    alpha = val
                    if on_better:
                        on_better(best_opt)
                if alpha >= beta:
                    break
        return best, best_opt, vals


# ===========================================================================
# THE AI
# ===========================================================================

class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    Sudoku AI that computes a move for a given sudoku configuration.
    """

    def __init__(self):
        super().__init__()

    def compute_best_move(self, game_state: GameState) -> None:
        # 1) Propose a legal move immediately, so we can never time out.
        legal = get_legal_moves(game_state)
        if not legal:
            return
        self.propose_move(random.choice(legal))
        N = game_state.board.N
        legal_set = {(m.square[0] * N + m.square[1], m.value) for m in legal}

        def propose(opt):
            k, v = opt[1]
            if (k, v) in legal_set:                 # never propose anything illegal
                self.propose_move(Move(divmod(k, N), v))

        eng = Engine(game_state)

        # 2) A2: solve the sudoku once. If that works, search only solution values.
        taboo_mask = {}
        for (k, v) in eng.taboo:
            taboo_mask[k] = taboo_mask.get(k, 0) | (1 << v)
        sol = solve_sudoku(eng.board, N, eng.h, eng.w, taboo_mask,
                           budget=200000 if N <= 9 else 20000)   # smaller cap on big boards
        if isinstance(sol, list):
            eng.sol = sol
            s = Searcher(eng)
            opts = s.root_moves()
            if opts:
                propose(opts[0])                    # best-looking safe move
            eng.pass_moves = self.find_pass_moves(eng, legal_set, taboo_mask)
        s = Searcher(eng)
        opts = s.root_moves()
        if not opts:
            return
        propose(opts[0])

        # 3) Iterative deepening with aspiration windows.
        prev, depth = None, 1
        while depth <= 2 * eng.empties + 2:
            if prev is None or abs(prev) >= WIN // 2:
                a, b = -INF, INF
            else:
                a, b = prev - 60, prev + 60
            best, opt, vals = s.search_root(depth, a, b, opts, True, propose)
            if best <= a or best >= b:          # outside the window: search again, full window
                best, opt, vals = s.search_root(depth, -INF, INF, opts, True, propose)
            propose(opt)
            order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
            opts = [opts[i] for i in order] + opts[len(vals):]
            prev = best
            depth += 1

    @staticmethod
    def find_pass_moves(eng, legal_set, taboo_mask, per_player=4, max_checks=60):
        """A2: find legal moves that certainly make the sudoku unsolvable, for the
        cells of BOTH players (the search also lets the opponent pass).
        First the quick neighbour check, then the solver proves it."""
        N, sol, board = eng.N, eng.sol, eng.board
        marks = eng.hopeless_marks()
        found, checks = [], 0
        for p in (eng.player, 3 - eng.player):
            count = 0
            cells = eng.allowed(p)
            random.shuffle(cells)
            cands = [(k, v) for k in cells for v in eng.values(eng.cand(k))
                     if v != sol[k] and (k, v) not in eng.taboo]
            cands.sort(key=lambda kv: kv not in marks)          # certain ones first
            for (k, v) in cands:
                if count >= per_player:
                    break
                if (k, v) in found:
                    count += 1
                    continue
                if (k, v) in marks:
                    proven = True
                else:
                    if checks >= max_checks:
                        continue
                    checks += 1
                    board[k] = v
                    res = solve_sudoku(board, N, eng.h, eng.w, taboo_mask, budget=3000)
                    board[k] = 0
                    proven = res is None
                if proven:
                    found.append((k, v))
                    count += 1
        return found
