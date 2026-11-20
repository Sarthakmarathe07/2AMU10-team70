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
# THE AI
# ===========================================================================

class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    Sudoku AI that computes a move for a given sudoku configuration.
    """

    def __init__(self):
        super().__init__()

    def compute_best_move(self, game_state: GameState) -> None:
        # TEMPORARY: plays a random legal move, only to test the moves part.
        # Will be replaced by minimax with alpha-beta (Part 2: Search).
        moves = get_legal_moves(game_state)
        if moves:
            self.propose_move(random.choice(moves))
