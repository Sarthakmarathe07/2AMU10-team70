"""Baseline evaluation for the Competitive Sudoku search."""
from typing import NamedTuple, Sequence


def score_difference(scores: Sequence[int], root_player: int) -> int:
    """Return our points minus theirs, keeping the root player fixed."""
    if root_player not in (1, 2):
        raise ValueError("root_player must be 1 or 2")
    return scores[root_player - 1] - scores[2 - root_player]


def evaluate_state(game_state, root_player: int) -> int:
    """Evaluate a course GameState from the player who started this search.

    Pass the same root_player at every depth, even after simulated moves
    update game_state.current_player. This function only reads scores.
    """
    return score_difference(game_state.scores, root_player)


def evaluate_with_threat(game_state, root_player: int, candidate_moves,
                         *, weight: float = 0.5) -> float:
    """Add the best immediate scoring opportunity at a nonterminal leaf.

    candidate_moves must come from Moves for game_state.current_player.
    They already apply row, column, block, position and taboo checks.
    """
    base = evaluate_state(game_state, root_player)
    squares = {move.square for move in candidate_moves}
    if not squares or weight == 0:
        return float(base)

    highest_reward = best_immediate_reward(game_state.board, squares)
    direction = 1 if game_state.current_player == root_player else -1
    return base + direction * weight * highest_reward


def best_immediate_reward(board, squares) -> int:
    """Return the highest region-completion reward over candidate squares."""
    size = board.N
    height, width = board.region_height(), board.region_width()
    row_blanks = [0] * size
    column_blanks = [0] * size
    block_blanks = {}
    for row in range(size):
        for column in range(size):
            if board.get((row, column)) != board.empty:
                continue
            row_blanks[row] += 1
            column_blanks[column] += 1
            block = row // height, column // width
            block_blanks[block] = block_blanks.get(block, 0) + 1

    highest_reward = 0
    for row, column in squares:
        block = row // height, column // width
        completed = (
            int(row_blanks[row] == 1)
            + int(column_blanks[column] == 1)
            + int(block_blanks[block] == 1)
        )
        highest_reward = max(highest_reward, (0, 1, 3, 7)[completed])
    return highest_reward


class ThreatEvaluation(NamedTuple):
    score_delta: int
    best_reward: int
    adjustment: float
    value: float


def explain_threat_v2(game_state, root_player: int, candidate_moves,
                      *, weight: float = 0.5) -> ThreatEvaluation:
    """Show each component of the evaluation for testing or debugging."""
    base = evaluate_state(game_state, root_player)
    squares = {move.square for move in candidate_moves}
    reward = best_immediate_reward(game_state.board, squares) if squares else 0
    sign = 1 if game_state.current_player == root_player else -1
    adjustment = sign * weight * reward
    return ThreatEvaluation(base, reward, adjustment, base + adjustment)


def evaluate_with_threat_v2(game_state, root_player: int, candidate_moves,
                             *, weight: float = 0.5) -> float:
    """Return the scalar expected by fixed-perspective minimax."""
    if weight == 0:
        return float(evaluate_state(game_state, root_player))
    return explain_threat_v2(
        game_state, root_player, candidate_moves, weight=weight
    ).value
