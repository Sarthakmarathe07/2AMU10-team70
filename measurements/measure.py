"""In-process games between team 70 agents, with the same rules as simulate_game.py.

Every turn is cut off at the time limit with a timer signal, and moves are judged by an
exact solver (accepted = the sudoku still has a solution). Per turn it records the number
of root options, the deepest finished search depth, and for each opponent move whether it
used another value than the one in A2's stored solution.

Usage: python measure.py REPO OUT.csv AGENT_A AGENT_B GAMES SECONDS SEED
Agent names: a folder name, or 'nopass' = A2_Sarthak_Agent without any deliberate pass.
"""
import copy
import csv
import importlib
import random
import signal
import sys
import time

repo, out, name_a, name_b = sys.argv[1:5]
games, secs, seed = int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
sys.path.insert(0, repo)
from competitive_sudoku.sudoku import GameState, SudokuBoard, Move, TabooMove, allowed_squares
import A2_Mert_Agent.sudokuai as mert


class TimeUp(BaseException):
    pass


def on_alarm(*_):
    raise TimeUp


signal.signal(signal.SIGALRM, on_alarm)


def load(name):
    folder = 'A2_Sarthak_Agent' if name == 'nopass' else name
    path = f'{folder}.sudokuai'
    sys.modules.pop(path, None)                 # separate module copy per agent
    mod = importlib.import_module(path)
    stats = {'depth': 0, 'root': 0, 'sol': None}

    if name == 'nopass':
        old = mod.Engine.solution_moves

        def only_normal(self, p, _old=old):
            normal, hopeless = _old(self, p)
            # keep a pass only if there is nothing else to play
            return normal, (None if normal else hopeless)
        mod.Engine.solution_moves = only_normal

    old_root = mod.Searcher.search_root

    def search_root(self, depth, alpha, beta, opts, pvs, on_better):
        stats['root'] = len(opts)
        stats['sol'] = getattr(self.e, 'sol', None)
        res = old_root(self, depth, alpha, beta, opts, pvs, on_better)
        if alpha < res[0] < beta:
            stats['depth'] = depth
        return res
    mod.Searcher.search_root = search_root

    ai = mod.SudokuAI()
    ai.best = None
    ai.propose_move = lambda m: setattr(ai, 'best', (m.square, m.value))
    mem = {'pool': None}
    ai.load = lambda: mem['pool']
    ai.save = lambda data: mem.__setitem__('pool', data)
    return ai, stats, mem


def points(board, sq):
    N, h, w = board.N, board.region_height(), board.region_width()
    r, c = sq
    r0, c0 = r // h * h, c // w * w
    done = all(board.get((r, j)) for j in range(N))
    done += all(board.get((i, c)) for i in range(N))
    done += all(board.get((i, j)) for i in range(r0, r0 + h) for j in range(c0, c0 + w))
    return (0, 1, 3, 7)[done]


def play(first, second, writer, gid):
    agents = {1: load(first), 2: load(second)}
    names = {1: first, 2: second}
    b = SudokuBoard(3, 3)
    a1, a2 = allowed_squares(b, 'rows')
    gs = GameState(b, copy.deepcopy(b), allowed_squares1=a1, allowed_squares2=a2,
                   occupied_squares1=[], occupied_squares2=[])
    judge = mert.Solver(9, 3, 3)
    finished, placed, turn = set(), 0, 0
    last_sol = {1: None, 2: None}
    while placed < 81 and len(finished) < 2:
        p = gs.current_player
        if gs.player_squares() == []:
            finished.add(p)
            gs.current_player = 3 - p
            continue
        ai, st, _ = agents[p]
        ai.best, st['depth'], st['root'], st['sol'] = None, 0, 0, None
        signal.setitimer(signal.ITIMER_REAL, secs)
        try:
            ai.compute_best_move(copy.deepcopy(gs))
        except TimeUp:
            pass
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        sq, v = ai.best
        assert gs.board.get(sq) == 0 and sq in gs.player_squares()
        assert TabooMove(sq, v) not in gs.taboo_moves
        k = sq[0] * 9 + sq[1]
        cells = list(gs.board.squares)
        cells[k] = v
        ok = judge.solve(cells, None, 10 ** 7)[0] == 1
        other = last_sol[3 - p]
        off = '' if other is None or not ok else int(other[k] != v)
        turn += 1
        if ok:
            gs.board.put(sq, v)
            gs.moves.append(Move(sq, v))
            gs.occupied_squares().append(sq)
            placed += 1
            gs.scores[p - 1] += points(gs.board, sq)
        else:
            gs.moves.append(TabooMove(sq, v))
            gs.taboo_moves.append(TabooMove(sq, v))
        last_sol[p] = st['sol']
        writer.writerow([gid, turn, placed, names[p], st['root'], st['depth'], int(ok), off, '', ''])
        gs.current_player = 3 - p
    s1, s2 = gs.scores
    writer.writerow([gid, 'end', placed, first, '', '', '', '', s1, s2])
    print(gid, first, second, s1, s2, flush=True)


with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['game', 'turn', 'placed', 'agent', 'root', 'depth', 'accepted', 'off_solution', 's_first', 's_second'])
    for g in range(games):
        random.seed(seed * 1000 + g)
        pair = (name_a, name_b) if g % 2 == 0 else (name_b, name_a)
        play(*pair, w, f'{seed}-{g}')
        f.flush()
