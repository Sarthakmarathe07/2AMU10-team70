import random

POINTS = (0, 1, 3, 7)
WIN = 10_000_000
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

    # ---------------- evaluation ----------------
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
        for kind, (k, v) in self.ordered(normal, hopeless, depth, None):
            if (k, v) == skip_move:
                continue
            if kind == 'm':
                pts = e.make(k, v)
            else:
                e.pass_with(k, v)
            if pvs and not first:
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


