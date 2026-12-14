#  (C) Copyright Wieger Wesselink 2021. Distributed under the GPL-3.0-or-later
#  Software License, (See accompanying file LICENSE or copy at
#  https://www.gnu.org/licenses/gpl-3.0.txt)

# A2 agent = the A1 agent (Parts 1-3, unchanged) + PART 4: an exact sudoku solver
# that sorts moves into "proven safe" (the oracle will accept them) and "proven
# dead" (the oracle will reject them). Dead moves are removed from the search
# tree and only used as deliberate passes. Search all changes: grep "A2:".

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
# PART 2 - SEARCH  (fast engine + Principal Variation Search)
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
        self.taboo = set((t.square[0] * N + t.square[1], t.value) for t in gs.taboo_moves)
        # A2: (cell, value) pairs proven to be in NO solution of the current board.
        # Adding values only removes solutions, so a dead pair stays dead in every
        # position below the root: it is safe to use this set in the whole tree.
        self.dead = set()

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
        marks = self.hopeless_marks()
        dead = self.dead                       # A2: proven dead = also hopeless (a sure pass)
        taboo = self.taboo
        normal, hopeless = [], None
        row, col, blk, rc, full, values = self.row, self.col, self.blk, self.rc, self.full, self.values
        for k in self.allowed(p):
            r, c, bk = rc[k]
            picked = False
            for v in values(full & ~(row[r] | col[c] | blk[bk])):
                if (k, v) in taboo:
                    continue
                if (k, v) in marks or (k, v) in dead:
                    if hopeless is None:
                        hopeless = (k, v)
                    continue
                if one_value_per_cell and picked:
                    continue
                normal.append((k, v))
                picked = True
        return normal, hopeless

    def has_move(self, p):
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
            m = e.cand(k)
            dead = e.dead
            while m:
                low = m & -m
                v = low.bit_length() - 1
                m ^= low
                if (k, v) not in e.taboo and (k, v) not in dead:   # A2: no fake captures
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
# PART 4 - EXACT SOLVER + MOVE CLASSIFICATION  (A2)
#
#   A move (cell k, value v) is
#     SAFE  if the sudoku still has a solution after k := v  -> oracle accepts it
#     DEAD  if no solution has k = v                         -> oracle rejects it
#   One solution proves ALL of its values safe at once, so we keep a pool of
#   solutions (also saved between turns with self.save / self.load) and only
#   call the solver for pairs that no known solution covers.
#   Everything is time- and node-limited; a pair we could not decide in time is
#   "unknown" and is treated exactly like in A1.
# ===========================================================================

class _Abort(Exception):
    pass


class Solver:
    """Exact sudoku solver: bitmasks, most-constrained cell first, plus a
    per-unit check (a missing value with no place = dead end; a value with only
    one place = forced)."""

    def __init__(self, N, h, w):
        self.N = N
        self.NN = NN = N * N
        self.full = ((1 << (N + 1)) - 1) & ~1
        self.rc = [(k // N, k % N, ((k // N) // h) * (N // w) + (k % N) // w) for k in range(NN)]
        units = [[r * N + c for c in range(N)] for r in range(N)]
        units += [[r * N + c for r in range(N)] for c in range(N)]
        blocks = [[] for _ in range(N)]
        for k in range(NN):
            blocks[self.rc[k][2]].append(k)
        self.units = units + blocks
        self.nodes = 0          # total nodes, for statistics

    def solve(self, board, rng=None, node_limit=20000, deadline=None):
        """Returns (1, solution), (0, None) if there is no solution,
        or (-1, None) if the node / time budget ran out first."""
        N, rc = self.N, self.rc
        self.b = b = list(board)
        self.row = row = [0] * N
        self.col = col = [0] * N
        self.blk = blk = [0] * N
        for k, v in enumerate(b):
            if v:
                r, c, bk = rc[k]
                bit = 1 << v
                if (row[r] | col[c] | blk[bk]) & bit:
                    return 0, None
                row[r] |= bit; col[c] |= bit; blk[bk] |= bit
        self.todo = [k for k in range(self.NN) if b[k] == 0]
        self.cand = [0] * self.NN
        self.rng = rng
        self.limit = node_limit
        self.deadline = deadline
        self.count = 0
        try:
            ok = self._dfs()
        except _Abort:
            return -1, None
        finally:
            self.nodes += self.count
        return (1, b) if ok else (0, None)

    def _dfs(self):
        self.count += 1
        if self.count > self.limit:
            raise _Abort
        if self.deadline is not None and not (self.count & 127) and time.time() > self.deadline:
            raise _Abort
        b, row, col, blk, rc, full, cand = self.b, self.row, self.col, self.blk, self.rc, self.full, self.cand
        best, bestm, bestc = -1, 0, 99
        for k in self.todo:
            if b[k]:
                continue
            r, c, bk = rc[k]
            m = full & ~(row[r] | col[c] | blk[bk])
            if not m:
                return False
            cand[k] = m
            n = m.bit_count()
            if n < bestc:
                best, bestm, bestc = k, m, n
                if n == 1:
                    break
        if best < 0:
            return True                                  # board full = solved
        if bestc > 1:                                    # no naked single: check the units
            for unit in self.units:
                once = twice = filled = 0
                for q in unit:
                    v = b[q]
                    if v:
                        filled |= 1 << v
                    else:
                        m = cand[q]
                        twice |= once & m
                        once |= m
                miss = full & ~filled
                if miss & ~once:
                    return False                         # a value has no place left
                hid = miss & ~twice
                if hid:                                  # a value with exactly one place
                    low = hid & -hid
                    for q in unit:
                        if not b[q] and cand[q] & low:
                            best, bestm = q, low
                            break
                    break
        r, c, bk = rc[best]
        vals = [v for v in range(1, self.N + 1) if bestm >> v & 1]
        if self.rng is not None and len(vals) > 1:
            self.rng.shuffle(vals)
        for v in vals:
            bit = 1 << v
            b[best] = v
            row[r] |= bit; col[c] |= bit; blk[bk] |= bit
            if self._dfs():
                return True
            row[r] &= ~bit; col[c] &= ~bit; blk[bk] &= ~bit
        b[best] = 0
        return False


class MoveClassifier:
    """Keeps the proven-safe / proven-dead sets for one position."""

    POOL_SIZE = 150

    def __init__(self, solver, board, pool, rng):
        self.solver = solver
        self.board = list(board)
        self.rng = rng
        self.empties = [k for k, v in enumerate(board) if v == 0]
        filled = [k for k, v in enumerate(board) if v]
        # Old solutions that still agree with the board are still solutions.
        self.pool = [s for s in (pool or [])
                     if len(s) == len(board) and all(s[k] == board[k] for k in filled)]
        self.safe = set()
        self.dead = set()
        self.solved = 0         # solver calls, for statistics
        for s in self.pool:
            self._learn(s)

    def _learn(self, sol):
        safe = self.safe
        for k in self.empties:
            safe.add((k, sol[k]))

    def run(self, pairs, deadline, node_limit):
        """Classify the pairs in order until the deadline. True = all done."""
        board, solver = self.board, self.solver
        if not self.pool:
            st, sol = solver.solve(board, self.rng, node_limit * 5, deadline)
            self.solved += 1
            if st != 1:
                return False
            self.pool.append(bytes(sol))
            self._learn(sol)
        safe, dead = self.safe, self.dead
        for k, v in pairs:
            if (k, v) in safe or (k, v) in dead:
                continue
            if time.time() > deadline:
                return False
            board[k] = v
            st, sol = solver.solve(board, self.rng, node_limit, deadline)
            board[k] = 0
            self.solved += 1
            if st == 1:
                self.pool.append(bytes(sol))
                self._learn(sol)
            elif st == 0:
                dead.add((k, v))
        return True

    def pool_to_save(self):
        return self.pool[-self.POOL_SIZE:]


# ===========================================================================
# THE AI
# ===========================================================================

# A2 settings (seconds after the start of the turn / solver nodes per pair).
# The time limit per move is not known to the agent, so the solver work is
# capped and a good move is always proposed before it starts.
OWN_DEADLINE = 0.10      # classify the moves of the player to move
ALL_DEADLINE = 0.20      # then the opponent's cells and the cells around both players
NODE_LIMIT = 4000        # per (cell, value) check; harder pairs stay "unknown"

class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    Sudoku AI that computes a move for a given sudoku configuration.
    """

    def __init__(self):
        super().__init__()
        self.use_solver = True      # A2: False = exactly the A1 agent (for experiments)

    def compute_best_move(self, game_state: GameState) -> None:
        t0 = time.time()
        # 1) Propose a legal move immediately, so we can never time out.
        legal = get_legal_moves(game_state)
        if not legal:
            return
        self.propose_move(random.choice(legal))

        eng = Engine(game_state)
        s = Searcher(eng)
        opts = s.root_moves()
        if not opts:
            return
        N = eng.N
        propose = lambda opt: self.propose_move(Move(divmod(opt[1][0], N), opt[1][1]))
        propose(opts[0])

        # A2: 2) Sort moves into proven safe / proven dead with the exact solver.
        if self.use_solver:
            opts = self.classify(game_state, eng, s, t0, propose) or opts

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

    # ---------------- A2 helpers ----------------
    def classify(self, gs, eng, s, t0, propose):
        """Run the solver on the root player's moves first, then on the rest of
        the board. Returns the root options (proven-safe moves only, if any)."""
        b = gs.board
        solver = Solver(eng.N, b.region_height(), b.region_width())
        cls = MoveClassifier(solver, eng.board, self.load_pool(), random.Random())
        p = eng.player
        own_cells = eng.allowed(p)
        own_set = set(own_cells)
        opp_cells = [k for k in eng.allowed(3 - p) if k not in own_set]
        seen = own_set | set(opp_cells)
        # one ring further: cells either player can reach with their next move
        ring = []
        for k in list(seen):
            for q in eng.nbrs[k]:
                if eng.board[q] == 0 and q not in seen:
                    seen.add(q)
                    ring.append(q)

        # a) our own moves: decides which root moves are real
        cls.run(self.pairs(eng, own_cells), t0 + OWN_DEADLINE, NODE_LIMIT)
        eng.dead = cls.dead
        opts = self.root_options(eng, s, cls.safe)
        if opts:
            propose(opts[0])
        # b) the opponent's cells and the next ring: more dead moves to prune in the tree
        cls.run(self.pairs(eng, opp_cells + ring), t0 + ALL_DEADLINE, NODE_LIMIT)
        self.save_pool(cls.pool_to_save())
        return self.root_options(eng, s, cls.safe)

    @staticmethod
    def pairs(eng, cells):
        out = []
        taboo = eng.taboo
        for k in cells:
            for v in eng.values(eng.cand(k)):
                if (k, v) not in taboo:
                    out.append((k, v))
        return out

    @staticmethod
    def root_options(eng, s, safe):
        normal, hopeless = eng.moves(eng.player, s.one)
        proven = [m for m in normal if m in safe]
        if proven:
            normal = proven
        return s.ordered(normal, hopeless, 99, None, shuffle=True)

    def load_pool(self):
        try:
            data = self.load()
        except Exception:
            self._release_lock()
            return []
        return data if isinstance(data, list) else []

    def save_pool(self, pool):
        try:
            self.save(pool)
        except Exception:
            self._release_lock()

    def _release_lock(self):
        # save()/load() keep the lock if the file operation itself fails
        try:
            self.lock.release()
        except Exception:
            pass
