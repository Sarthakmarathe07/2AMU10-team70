"""Sparring opponent 1: PVS (NegaScout) + transposition table + aspiration windows
+ killer/history move ordering + quiescence search + pass trick. Searches all values."""
import competitive_sudoku.sudokuai
from competitive_sudoku.sudoku import Move
from .engine import Engine, Searcher, INF, WIN


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    def compute_best_move(self, gs):
        eng = Engine(gs)
        s = Searcher(eng, one_value_per_cell=False, use_qsearch=True)
        opts = s.root_moves()
        if not opts:
            return
        N = eng.N
        prop = lambda opt: self.propose_move(Move(divmod(opt[1][0], N), opt[1][1]))
        prop(opts[0])
        prev, depth = None, 1
        while depth <= 2 * eng.empties + 2:
            a, b = (-INF, INF) if prev is None or abs(prev) >= WIN // 2 else (prev - 60, prev + 60)
            best, opt, vals = s.search_root(depth, a, b, opts, True, prop)
            if best <= a or best >= b:
                best, opt, vals = s.search_root(depth, -INF, INF, opts, True, prop)
            prop(opt)
            order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
            opts = [opts[i] for i in order] + opts[len(vals):]
            prev = best
            depth += 1
