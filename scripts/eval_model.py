"""
Evaluate a trained Gomoku model against:
  1. Random policy
  2. Minimax (alpha-beta, configurable depth)

Usage:
    python scripts/eval_model.py \
        --black /path/to/black_final.pt \
        --white /path/to/white_final.pt \
        --board-size 7 \
        --n-in-row 4 \
        --depth 4 \
        --n-games 50 \
        --device cpu
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from omegaconf import OmegaConf

from gomoku_rl.env import GomokuEnv
from gomoku_rl.policy import get_pretrained_policy
from gomoku_rl.utils.eval import eval_win_rate
from gomoku_rl.utils.policy import uniform_policy
from gomoku_rl.utils.minimax import MinimaxPolicy


def load_model(checkpoint_path: str, env: GomokuEnv, device: str):
    cfg = OmegaConf.create({
        "name": "ppo",
        "ppo_epochs": 3,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "gae_lambda": 0.95,
        "gamma": 0.99,
        "max_grad_norm": 0.5,
        "batch_size": 4096,
        "normalize_advantage": True,
        "average_gae": False,
        "share_network": True,
        "optimizer": {"name": "adam", "kwargs": {"lr": 1e-4}},
        "num_channels": 32,
        "num_residual_blocks": 3,
    })
    return get_pretrained_policy(
        name="ppo",
        cfg=cfg,
        action_spec=env.action_spec,
        observation_spec=env.observation_spec,
        checkpoint_path=checkpoint_path,
        device=device,
    )


def fmt(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--black", required=True, help="Path to black policy checkpoint")
    parser.add_argument("--white", required=True, help="Path to white policy checkpoint")
    parser.add_argument("--board-size", type=int, default=7)
    parser.add_argument("--n-in-row", type=int, default=4)
    parser.add_argument("--restrict-center", action="store_true", help="First move cannot be center")
    parser.add_argument("--depth", type=int, default=4, help="Minimax search depth")
    parser.add_argument("--n-games", type=int, default=50, help="Games per evaluation matchup")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # Batched env for fast random/self-play evaluation
    batch_env = GomokuEnv(
        num_envs=256,
        board_size=args.board_size,
        n_in_row=args.n_in_row,
        device=args.device,
        restrict_center=args.restrict_center,
    )

    # Single-env for minimax (one game at a time)
    single_env = GomokuEnv(
        num_envs=1,
        board_size=args.board_size,
        n_in_row=args.n_in_row,
        device=args.device,
        restrict_center=args.restrict_center,
    )

    print(f"Loading models from:\n  black: {args.black}\n  white: {args.white}")
    model_black = load_model(args.black, batch_env, args.device)
    model_white = load_model(args.white, batch_env, args.device)
    model_black.eval()
    model_white.eval()

    minimax = MinimaxPolicy(
        board_size=args.board_size,
        n_in_row=args.n_in_row,
        depth=args.depth,
    )

    print(f"\nBoard: {args.board_size}x{args.board_size}, win condition: {args.n_in_row}-in-a-row")
    print(f"Minimax depth: {args.depth} | Games per matchup: {args.n_games}")

    # ── Sanity check: first-player advantage baseline ──────────────────────
    print("\n[Sanity check] Measuring first-player (black) advantage...")
    wr_random_black = eval_win_rate(batch_env, uniform_policy, uniform_policy, n=1)
    print(f"  Random vs Random   — Black (1st) wins: {fmt(wr_random_black)}")

    wr_mm_black_rand = eval_win_rate(single_env, minimax, uniform_policy, n=args.n_games)
    print(f"  Minimax vs Random  — Minimax (black) wins: {fmt(wr_mm_black_rand)}")

    wr_rand_mm_white = eval_win_rate(single_env, uniform_policy, minimax, n=args.n_games)
    print(f"  Random vs Minimax  — Minimax (white) wins: {fmt(1 - wr_rand_mm_white)}")

    wr_mm_vs_mm = eval_win_rate(single_env, minimax, minimax, n=args.n_games)
    print(f"  Minimax vs Minimax — Black (1st) wins: {fmt(wr_mm_vs_mm)}")

    # ── Model evaluation ────────────────────────────────────────────────────
    print("-" * 60)
    wr_black_vs_random = eval_win_rate(batch_env, model_black, uniform_policy, n=1)
    wr_random_vs_white = eval_win_rate(batch_env, uniform_policy, model_white, n=1)
    print(f"[vs Random]  Model black wins: {fmt(wr_black_vs_random)}  |  Model white wins: {fmt(1 - wr_random_vs_white)}")

    wr_bvw = eval_win_rate(batch_env, model_black, model_white, n=1)
    print(f"[Self-play]  Black wins: {fmt(wr_bvw)}")

    print(f"\nRunning {args.n_games} games vs Minimax (depth={args.depth}) — this may take a moment...")
    wr_black_vs_mm = eval_win_rate(single_env, model_black, minimax, n=args.n_games)
    print(f"[vs Minimax] Model (black) wins: {fmt(wr_black_vs_mm)}")

    wr_mm_vs_white = eval_win_rate(single_env, minimax, model_white, n=args.n_games)
    print(f"[vs Minimax] Model (white) wins: {fmt(1 - wr_mm_vs_white)}")

    print("-" * 60)
    model_score = (wr_black_vs_mm + (1 - wr_mm_vs_white)) / 2
    print(f"Average win rate vs Minimax: {fmt(model_score)}")


if __name__ == "__main__":
    main()
