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
# PART 3 - EVALUATION  (placeholder until the evaluation part is done)
#
#   evaluate(state, player) -> how good `state` is for `player` (1 or 2).
#                              Higher = better for `player`.
# ===========================================================================

def evaluate(state: GameState, player: int) -> float:
    """Simple version: my points minus the opponent's points."""
    return state.scores[player - 1] - state.scores[2 - player]


# ===========================================================================
# PART 2 - SEARCH
#
#   Minimax with alpha-beta pruning, written in "negamax" form: instead of a
#   separate MAX and MIN function, every position is scored from the point of
#   view of the player to move, and we flip the sign when we go one level down
#   (what is good for me is bad for you).
#
#   Iterative deepening: we search depth 1, then 2, then 3, ... and propose
#   the best move after each one. The framework kills our process when the
#   time is up, so we never need to check the clock ourselves; the last
#   proposed move is played.
# ===========================================================================

WIN = 1_000_000      # bonus for a finished game that we win (always beats any normal score)

# True  = Principal Variation Search (a faster variant of alpha-beta, same result)
# False = plain alpha-beta
# Note: PVS uses a window of width 1, so it needs evaluate() to return whole numbers.
USE_PVS = False


def game_over_value(state: GameState, player: int) -> float:
    """Score of a finished game for `player`: winning matters more than the margin."""
    diff = state.scores[player - 1] - state.scores[2 - player]
    if diff > 0:
        return WIN + diff
    if diff < 0:
        return -WIN + diff
    return 0


def split_moves(state: GameState, moves: list):
    """Split the legal moves into (normal, hopeless).

    A move is hopeless if it certainly makes the sudoku unsolvable: after the
    move, some empty cell in the same row, column or block has no possible
    value left. The oracle will reject such a move: it becomes taboo, nothing is
    placed, no points are scored, and the turn goes to the opponent.
    So a hopeless move is really a way to PASS your turn on purpose.
    This is NOT solving the sudoku; it only looks at the cells next to the move."""
    board = state.board
    N = board.N
    h, w = board.region_height(), board.region_width()
    bpr = N // w
    empty = SudokuBoard.empty
    sq = board.squares

    rows = [set() for _ in range(N)]
    cols = [set() for _ in range(N)]
    blocks = [set() for _ in range(N)]
    for k, v in enumerate(sq):
        if v != empty:
            r, c = divmod(k, N)
            rows[r].add(v)
            cols[c].add(v)
            blocks[(r // h) * bpr + c // w].add(v)

    # For every empty cell that has exactly ONE possible value, remember that value.
    only_value = {}
    for k, v in enumerate(sq):
        if v == empty:
            r, c = divmod(k, N)
            used = rows[r] | cols[c] | blocks[(r // h) * bpr + c // w]
            if len(used) == N - 1:
                only_value[(r, c)] = next(x for x in range(1, N + 1) if x not in used)

    def hopeless(move):
        r, c = move.square
        r0, c0 = (r // h) * h, (c // w) * w
        peers = [(r, j) for j in range(N)] + [(i, c) for i in range(N)] + \
                [(i, j) for i in range(r0, r0 + h) for j in range(c0, c0 + w)]
        return any(p != (r, c) and only_value.get(p) == move.value for p in peers)

    normal, bad = [], []
    for m in moves:
        (bad if hopeless(m) else normal).append(m)
    return normal, bad


def taboo_pass(state: GameState, move: Move) -> GameState:
    """What really happens after a hopeless move: the board stays the same,
    the move becomes taboo, and the other player is to move."""
    new = pass_turn(state)
    new.taboo_moves = state.taboo_moves + [TabooMove(move.square, move.value)]
    return new


def ordered_children(state: GameState, moves: list) -> list:
    """All the options for the player to move, as (move, resulting state).

    Normal moves are sorted so the ones that score the most points come first
    (good moves first = alpha-beta can prune much more). Moves that score the
    same are shuffled, so we don't always pick the top-left cell and number 1.

    If there are hopeless moves, ONE of them is added at the end as the
    "pass" option (all of them lead to the same position, so one is enough)."""
    me = state.current_player - 1
    normal, hopeless = split_moves(state, moves)
    random.shuffle(normal)
    children = [(m, apply_move(state, m)) for m in normal]
    children.sort(key=lambda mc: mc[1].scores[me] - state.scores[me], reverse=True)
    if hopeless:
        m = random.choice(hopeless)
        children.append((m, taboo_pass(state, m)))
    return children


class Search:
    def __init__(self):
        self.reached_depth_limit = False   # did this iteration stop anywhere because of the depth?

    def negamax(self, state: GameState, depth: int, alpha: float, beta: float) -> float:
        """Value of `state` for the player to move, searching `depth` more moves."""
        player = state.current_player

        if is_board_full(state):
            return game_over_value(state, player)

        moves = get_legal_moves(state)
        if not moves:
            # This player has no move, so they skip their turn (rules).
            passed = pass_turn(state)
            if not get_legal_moves(passed):
                return game_over_value(state, player)   # nobody can move: game over
            # A skip is not a real move, so it doesn't use up depth.
            return -self.negamax(passed, depth, -beta, -alpha)

        if depth == 0:
            self.reached_depth_limit = True
            return evaluate(state, player)

        best = -float('inf')
        first = True
        for move, child in ordered_children(state, moves):
            if USE_PVS and not first:
                # PVS: first test with a tiny window whether this move can beat alpha.
                # Usually it can't, and that test is much cheaper than a full search.
                value = -self.negamax(child, depth - 1, -alpha - 1, -alpha)
                if alpha < value < beta:
                    value = -self.negamax(child, depth - 1, -beta, -value)   # it can: search properly
            else:
                value = -self.negamax(child, depth - 1, -beta, -alpha)
            first = False

            if value > best:
                best = value
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break          # cut-off: the opponent will never allow this position
        return best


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
        moves = get_legal_moves(game_state)
        if not moves:
            return

        # 1) Propose something right away, so we never time out without a move.
        root = ordered_children(game_state, moves)
        self.propose_move(root[0][0])

        search = Search()
        depth = 1
        while True:
            search.reached_depth_limit = False
            alpha, beta = -float('inf'), float('inf')
            best_move, best_value = None, -float('inf')
            scores = []

            for move, child in root:
                if USE_PVS and best_move is not None:
                    value = -search.negamax(child, depth - 1, -alpha - 1, -alpha)
                    if value > alpha:
                        value = -search.negamax(child, depth - 1, -float('inf'), -value)
                else:
                    value = -search.negamax(child, depth - 1, -beta, -alpha)
                scores.append(value)

                if value > best_value:
                    best_value, best_move = value, move
                    alpha = value
                    # The first move searched is last iteration's best, so any move
                    # that beats it at this depth is really better: propose it now.
                    self.propose_move(best_move)

            # 2) Next iteration: search the best moves from this depth first.
            order = sorted(range(len(root)), key=lambda k: scores[k], reverse=True)
            root = [root[k] for k in order]

            # 3) If no line was cut off by the depth, we searched the whole game: stop.
            if not search.reached_depth_limit:
                return
            depth += 1
