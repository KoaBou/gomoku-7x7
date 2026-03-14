# Gomoku RL — Release Index

**Môn học:** Reinforcement Learning — FPT University SP26
**Game:** Gomoku 7×7, thắng khi có 4 quân liên tiếp, `restrict_center=True`
**Thuật toán:** PPO (Proximal Policy Optimization) + MixedRL (Self-play + Minimax)

---

## Versions

| Version | Ngày | Thuật toán | Black vs Minimax(d=4) | Ghi chú |
|---|---|---|---|---|
| [v0.0.2](v0.0.2/report.md) | 2026-03-14 | + White Self-Play (1000 ep) | **100%** | Improved white policy |
| [v0.0.1](v0.0.1/report.md) | 2026-03-14 | IndependentRL → MixedRL | **100%** | First release |

---

## Cấu trúc

```
release/
├── README.md              ← index này
└── v0.0.1/
    ├── report.md          ← mô tả training, kết quả, phân tích
    ├── figures/
    │   ├── training_progress.png
    │   ├── black_winrate_full.png
    │   └── final_results.png
    └── checkpoints/
        ├── black.pt       ← best black policy (100% vs Minimax d=4)
        └── white.pt       ← best white policy
```

---

## Quick start

```bash
cd gomoku_rl
pip install -e ".[gui]"

# Demo với model v0.0.1
python scripts/demo.py \
  checkpoint_black=release/v0.0.2/checkpoints/black.pt \
  checkpoint_white=release/v0.0.2/checkpoints/white.pt \
  device=cpu grid_size=80 piece_radius=30
```
