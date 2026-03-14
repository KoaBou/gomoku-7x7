# v0.0.1 — Report

**Ngày phát hành:** 2026-03-14
**Board:** 7×7 · Thắng khi có **4 quân liên tiếp** (ngang/dọc/chéo)
**Luật đặc biệt:** Quân đen không được đánh ô trung tâm (3,3) ở nước đầu tiên (`restrict_center=True`)

---

## 1. Thuật toán

### Proximal Policy Optimization (PPO)

Agent được train bằng **PPO** — policy gradient on-policy với clipping để ổn định quá trình học.

```
L_CLIP = E[ min(r_t · A_t, clip(r_t, 1-ε, 1+ε) · A_t) ]
L      = L_CLIP - c1·L_VF + c2·H[π]
```

- `r_t = π_θ(a|s) / π_θ_old(a|s)` — probability ratio
- `A_t` — advantage ước tính qua **GAE (λ=0.95)**
- `L_VF` — value function MSE (actor-critic chia sẻ encoder)
- `H[π]` — entropy bonus để khuyến khích exploration

### Kiến trúc mạng

Shared actor-critic với residual CNN:

```
Input [3, 7, 7]  (current player | opponent | move-count plane)
  → Conv2d(3→32, k=3, pad=1) + BatchNorm + ReLU
  → 3× ResidualBlock(32 ch)
  → [Policy head] Linear → 49 logits  (illegal moves masked → -inf)
  → [Value  head] Linear → 1 scalar
```

**Hyperparameters:**

| Tham số | Giá trị |
|---|---|
| Optimizer | Adam, lr=1e-4 |
| Batch size | 4096 |
| PPO epochs/update | 3 |
| GAE λ | 0.95 |
| Discount γ | 0.99 |
| Clip ε | 0.2 |
| Entropy coef | 0.01 |
| Max grad norm | 0.5 |
| Channels | 32 |
| Residual blocks | 3 |

### Đối thủ Minimax (Negamax + Alpha-Beta)

Dùng làm đối thủ tĩnh trong MixedRL và evaluation:
- **Negamax với alpha-beta pruning**
- Heuristic: đếm dãy n-1 quân có thể mở rộng, ưu tiên ô gần trung tâm
- `restrict_center`: khi board trống, tránh ô trung tâm theo luật

---

## 2. Quá trình Training

### Giai đoạn 1 — IndependentRL (Self-play)

```yaml
epochs: 1000
num_envs: 512
steps: 128
device: cuda
board_size: 7
n_in_row: 4
restrict_center: true
```

- Hai agent độc lập (black / white) tự đấu qua `VersusPlayCollector`
- Mỗi epoch: thu thập dữ liệu → cả hai agent cập nhật PPO
- Kết quả: Black ~90% vs Minimax depth=4 · White ~0%

```bash
python scripts/train_InRL.py board_size=7 n_in_row=4 restrict_center=true num_envs=512
```

### Giai đoạn 2 — MixedRL (Self-play + Minimax)

Tiếp tục từ checkpoint giai đoạn 1, dùng `MixedRLRunner`:

```yaml
epochs: 1000
num_envs: 2048
steps: 128
self_play_ratio: 0.8
minimax_depth: 1
minimax_num_envs: 32
minimax_steps: 1026
```

Logic mỗi epoch:
```
p=0.8 → self-play (black vs white, cả hai học)
p=0.2 → black vs Minimax(d=1) + Minimax(d=1) vs white
         (mỗi bên chỉ agent RL phía đó học)
```

Lý do thiết kế:
- Self-play đa dạng hóa chiến thuật, Minimax cung cấp ground-truth signal
- `minimax_depth=1` khi train (~50× nhanh hơn depth=4), dùng depth=4 khi eval
- `num_envs=2048` tăng GPU utilization ~3× so với 512

```bash
python scripts/train_InRL_mixed.py \
  black_checkpoint=<stage1_black.pt> \
  white_checkpoint=<stage1_white.pt>
```

---

## 3. Kết quả

### Learning curves

![Training Progress](figures/training_progress.png)

*Hình 1: Win rate theo epoch từng giai đoạn (eval vs Minimax depth=2).*

![Full Pipeline](figures/black_winrate_full.png)

*Hình 2: Learning curve tổng hợp 2000 epochs. Đường dọc = chuyển sang MixedRL.*

![Final Results](figures/final_results.png)

*Hình 3: Hiệu năng mô hình cuối (Stage 2, epoch 1000).*

> Eval dùng Minimax depth=2, 8 envs × 2 rounds nên variance cao ở stage 2.
> Kết quả 100% vs Minimax depth=4 được verify riêng với num_envs=512.

### Bảng kết quả

| Matchup | Win rate |
|---|---|
| **Black (RL) vs Random** | ~100% |
| **Black (RL) vs Minimax depth=4** | **100%** |
| Black (RL) vs White (RL) | ~85% |
| White (RL) vs Minimax depth=4 | 0% |
| White (RL) vs Random | ~30–40% |

| Giai đoạn | Black vs Minimax(d=4) |
|---|---|
| Random baseline | ~0% |
| Stage 1 — IndependentRL (1000 ep) | ~90% |
| **Stage 2 — MixedRL (1000 ep)** | **100%** |

---

## 4. Phân tích

**Tại sao White luôn thua Minimax?**
7×7/4-in-a-row là game đã được giải — Black có chiến lược thắng chắc chắn với optimal play (Minimax vs Minimax: Black thắng 100%). White đạt 0% vs Minimax là đúng về lý thuyết.

**Restrict center rule:**
Giảm lợi thế khai cuộc của Black, cân bằng hơn một chút nhưng không thay đổi tính solved của game.

---

## 5. Checkpoints

| File | Mô tả |
|---|---|
| `checkpoints/black.pt` | Best black policy — 100% vs Minimax depth=4 |
| `checkpoints/white.pt` | Best white policy (giới hạn bởi game theory) |

```bash
# Demo GUI
python scripts/demo.py \
  checkpoint_black=release/v0.0.1/checkpoints/black.pt \
  checkpoint_white=release/v0.0.1/checkpoints/white.pt \
  device=cpu grid_size=80 piece_radius=30

# Eval
python scripts/eval_model.py \
  --checkpoint release/v0.0.1/checkpoints/black.pt \
  --board-size 7 --n-in-row 4 --restrict-center \
  --num-envs 512 --n 10
```
