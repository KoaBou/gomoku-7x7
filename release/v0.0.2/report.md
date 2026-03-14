# v0.0.2 — Report

**Ngày phát hành:** 2026-03-14
**Thay đổi so với v0.0.1:** Cải thiện White policy bằng self-play thuần

---

## Tóm tắt thay đổi

| | v0.0.1 | v0.0.2 |
|---|---|---|
| Black policy | IndependentRL + MixedRL | Giữ nguyên |
| White policy | IndependentRL + MixedRL | **+ White SP (1000 ep)** |

---

## Training White Self-Play (Stage 3)

Sau v0.0.1, white policy học thêm bằng cách **tự đấu với chính mình** (`IndependentRLSPRunner`) — một policy duy nhất đóng vai cả đen lẫn trắng trong mỗi game.

**Lý do:** 7×7/4-in-a-row là game đã được giải (black thắng với optimal play), nên white không thể thắng Minimax. Tuy nhiên khi gặp đối thủ yếu hơn, white vẫn có thể tận dụng sơ hở. Self-play giúp white học cách tấn công (khi đóng vai đen) và phản công (khi đóng vai trắng).

```yaml
# cfg/train_white_sp.yaml
num_envs: 2048
board_size: 7
n_in_row: 4
restrict_center: true
device: cuda
epochs: 1000
steps: 128
save_interval: 300
checkpoint: release/v0.0.1/checkpoints/white.pt  # khởi đầu từ v0.0.1
```

```bash
python scripts/train_InRL_sp.py --config-name=train_white_sp
```

---

## Kết quả

Eval trong quá trình train (policy tự đấu với baseline):

| Metric | Giá trị cuối |
|---|---|
| Player vs Player (self) | ~100% |
| **Player vs Baseline** (policy đánh đen) | **~99–100%** |
| Baseline vs Player (policy đánh trắng) | ~96% thua |

*"Player vs Baseline" = policy đóng vai đen vs baseline → policy thắng gần tuyệt đối.*
*"Baseline vs Player" = baseline đóng vai đen vs policy đóng vai trắng → policy thua ~96% (đúng kỳ vọng với game đã giải).*

---

## Checkpoints

| File | Mô tả |
|---|---|
| `checkpoints/black.pt` | Giống v0.0.1 — 100% vs Minimax depth=4 |
| `checkpoints/white.pt` | **Mới** — White SP sau 1000 epochs tự luyện |

```bash
# Demo với v0.0.2
python scripts/demo.py \
  checkpoint_black=release/v0.0.2/checkpoints/black.pt \
  checkpoint_white=release/v0.0.2/checkpoints/white.pt \
  device=cpu grid_size=80 piece_radius=30
```
