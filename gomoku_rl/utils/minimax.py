"""Minimax policy with alpha-beta pruning for Gomoku evaluation.

Key optimizations vs naive implementation:
- In-place board modification (no array copies per recursion level)
- Fast directional win check (_would_win_at) instead of full convolution per move
- Vectorized heuristic evaluation via correlate2d (only at leaf nodes)
- Candidate generation via binary_dilation instead of Python loops
- Kernel and structuring-element caching
- Immediate return on winning move found during ordering
"""

import numpy as np
import torch
from tensordict import TensorDict
from scipy.signal import correlate2d
from scipy.ndimage import binary_dilation

WIN_SCORE = 100_000

_PLAYER_WEIGHTS  = {1: 1, 2: 10, 3: 1_000}
_OPPONENT_WEIGHTS = {1: -1, 2: -10, 3: -900}

# ── Caches ────────────────────────────────────────────────────────────────────

_kernel_cache: dict = {}
_struct_cache: dict = {}


def _get_kernels(n: int):
    if n not in _kernel_cache:
        h  = np.ones((1, n), dtype=np.float32)
        v  = np.ones((n, 1), dtype=np.float32)
        d1 = np.eye(n, dtype=np.float32)
        d2 = np.fliplr(d1.copy())
        _kernel_cache[n] = (h, v, d1, d2)
    return _kernel_cache[n]


def _get_struct(radius: int) -> np.ndarray:
    if radius not in _struct_cache:
        s = 2 * radius + 1
        _struct_cache[radius] = np.ones((s, s), dtype=bool)
    return _struct_cache[radius]


# ── Core helpers ──────────────────────────────────────────────────────────────

def _would_win_at(board: np.ndarray, r: int, c: int, player: int, n_in_row: int) -> bool:
    """Fast win check for the piece just placed at (r, c).

    Counts in both directions along each of the 4 axes.
    O(4 * B) vs O(B²) for full-board convolution.
    board[r, c] must already equal `player`.
    """
    B = board.shape[0]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            nr, nc = r + sign * dr, c + sign * dc
            while 0 <= nr < B and 0 <= nc < B and board[nr, nc] == player:
                count += 1
                nr += sign * dr
                nc += sign * dc
        if count >= n_in_row:
            return True
    return False


def _evaluate(board: np.ndarray, n_in_row: int, current_player: int) -> float:
    """Vectorized heuristic via correlate2d (called only at leaf nodes).

    Scores windows of length n_in_row that contain only one player's pieces.
    `current_player` is +1 or -1; positive score means advantage for current_player.
    """
    kernels = _get_kernels(n_in_row)
    p   = (board == current_player).astype(np.float32)
    opp = (board == -current_player).astype(np.float32)

    score = 0.0
    for kernel in kernels:
        p_s = correlate2d(p,   kernel, mode='valid')
        o_s = correlate2d(opp, kernel, mode='valid')

        no_opp = (o_s == 0)
        no_me  = (p_s == 0)

        for k, w in _PLAYER_WEIGHTS.items():
            score += w * int((no_opp & (p_s == k)).sum())
        for k, w in _OPPONENT_WEIGHTS.items():
            score += w * int((no_me  & (o_s == k)).sum())

    return score


def _get_candidates(board: np.ndarray, radius: int = 1, restrict_center: bool = False) -> list:
    """Empty cells within `radius` of any occupied cell, using binary dilation."""
    B = board.shape[0]
    occupied = board != 0
    center = B // 2 * B + B // 2

    if not occupied.any():
        # First move of the game
        if restrict_center:
            # Return cells adjacent to center (not center itself)
            cr, cc = B // 2, B // 2
            candidates = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    r, c = cr + dr, cc + dc
                    if 0 <= r < B and 0 <= c < B:
                        candidates.append(r * B + c)
            return candidates
        return [center]

    dilated = binary_dilation(occupied, structure=_get_struct(radius))
    idxs = np.argwhere(dilated & ~occupied)
    return (idxs[:, 0] * B + idxs[:, 1]).tolist()


# ── Negamax with alpha-beta ───────────────────────────────────────────────────

def _negamax(
    board: np.ndarray,
    depth: int,
    alpha: float,
    beta: float,
    n_in_row: int,
    current_player: int,
    restrict_center: bool = False,
) -> float:
    """In-place negamax (board is modified then restored at each level).

    current_player: +1 or -1 — the player whose turn it is.
    Returns score from current_player's perspective.
    """
    candidates = _get_candidates(board, restrict_center=restrict_center)
    if not candidates:
        return 0.0
    if depth == 0:
        return _evaluate(board, n_in_row, current_player)

    B = board.shape[0]

    # ── Move ordering: wins → blocks → others ──
    wins, blocks, others = [], [], []
    for move in candidates:
        r, c = move // B, move % B

        board[r, c] = current_player
        if _would_win_at(board, r, c, current_player, n_in_row):
            board[r, c] = 0
            wins.append(move)
            continue
        board[r, c] = 0

        board[r, c] = -current_player
        if _would_win_at(board, r, c, -current_player, n_in_row):
            board[r, c] = 0
            blocks.append(move)
            continue
        board[r, c] = 0

        others.append(move)

    # Immediate win: no need to search further
    if wins:
        return WIN_SCORE + depth

    best = -float('inf')
    for move in blocks + others:
        r, c = move // B, move % B
        board[r, c] = current_player

        score = -_negamax(board, depth - 1, -beta, -alpha, n_in_row, -current_player,
                          restrict_center=False)  # center only restricted on first move
        board[r, c] = 0

        if score > best:
            best = score
        alpha = max(alpha, score)
        if alpha >= beta:
            break

    return best


def _best_move(board: np.ndarray, n_in_row: int, depth: int, current_player: int,
               restrict_center: bool = False) -> int:
    """Return best move index (r * B + c) for current_player."""
    B = board.shape[0]
    candidates = [m for m in _get_candidates(board, restrict_center=restrict_center)
                  if board[m // B, m % B] == 0]

    if not candidates:
        empty = np.argwhere(board == 0)
        return int(empty[0, 0] * B + empty[0, 1]) if len(empty) else 0

    if len(candidates) == 1:
        return candidates[0]

    wins, blocks, others = [], [], []
    for move in candidates:
        r, c = move // B, move % B

        board[r, c] = current_player
        if _would_win_at(board, r, c, current_player, n_in_row):
            board[r, c] = 0
            return move  # take immediate win
        board[r, c] = 0

        board[r, c] = -current_player
        if _would_win_at(board, r, c, -current_player, n_in_row):
            board[r, c] = 0
            blocks.append(move)
            continue
        board[r, c] = 0

        others.append(move)

    best_score  = -float('inf')
    best_action = (blocks + others)[0]
    alpha, beta = -float('inf'), float('inf')

    for move in blocks + others:
        r, c = move // B, move % B
        board[r, c] = current_player

        score = -_negamax(board, depth - 1, -beta, -alpha, n_in_row, -current_player,
                          restrict_center=False)
        board[r, c] = 0

        if score > best_score:
            best_score  = score
            best_action = move
        alpha = max(alpha, score)

    return best_action


# ── Policy interface ──────────────────────────────────────────────────────────

class MinimaxPolicy:
    """Minimax policy compatible with the _policy_t interface.

    Observation convention:
        channel 0 = current player's pieces
        channel 1 = opponent's pieces

    Works in relative coordinates (current player always = +1) so no need to
    track absolute color (black/white) — the in-place search handles it.

    Args:
        board_size: Side length of the board.
        n_in_row:   Win condition.
        depth:      Search depth (4 = strong, 6 = very strong but slower).
    """

    def __init__(self, board_size: int, n_in_row: int, depth: int = 4,
                 restrict_center: bool = False):
        self.board_size      = board_size
        self.n_in_row        = n_in_row
        self.depth           = depth
        self.restrict_center = restrict_center
        _get_kernels(n_in_row)   # pre-warm cache
        _get_struct(1)

    def __call__(self, tensordict: TensorDict) -> TensorDict:
        observations = tensordict["observation"]  # (E, 3, B, B)
        E      = observations.shape[0]
        device = tensordict.device

        actions = []
        for i in range(E):
            obs   = observations[i].cpu().float().numpy()
            board = (obs[0] - obs[1]).astype(np.int8)  # +1=me, -1=opp, 0=empty
            action = _best_move(board, self.n_in_row, self.depth, current_player=1,
                               restrict_center=self.restrict_center)
            actions.append(action)

        tensordict.set(
            "action",
            torch.tensor(actions, dtype=torch.long, device=device),
        )
        return tensordict
