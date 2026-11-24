"""Sparring opponent 2: MTD(f) (zero-window alpha-beta) + transposition table +
quiescence search + pass trick. Tries only ONE value per cell, so it searches deeper."""
import competitive_sudoku.sudokuai
from competitive_sudoku.sudoku import Move
from .engine import Engine, Searcher, INF


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    def compute_best_move(self, gs):
        eng = Engine(gs)
        s = Searcher(eng, one_value_per_cell=True, use_qsearch=True)
        opts = s.root_moves()
        if not opts:
            return
        N = eng.N
        prop = lambda opt: self.propose_move(Move(divmod(opt[1][0], N), opt[1][1]))
        prop(opts[0])
        f, depth = 0, 1
        while depth <= 2 * eng.empties + 2:
            g, lower, upper = f, -INF, INF
            while lower < upper:
                beta = g + 1 if g == lower else g
                g, _, _ = s.search_root(depth, beta - 1, beta, opts, False, None)
                if g < beta:
                    upper = g
                else:
                    lower = g
            best, opt, vals = s.search_root(depth, g - 1, g + 1, opts, False, None)
            prop(opt)
            order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
            opts = [opts[i] for i in order] + opts[len(vals):]
            f = g
            depth += 1
