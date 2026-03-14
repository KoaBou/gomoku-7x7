from typing import Any
from omegaconf import DictConfig
from .base import SPRunner, Runner
from gomoku_rl.env import GomokuEnv
from gomoku_rl.utils.misc import add_prefix
from gomoku_rl.utils.eval import eval_win_rate
from gomoku_rl.collector import SelfPlayCollector, VersusPlayCollector
from gomoku_rl.utils.minimax import MinimaxPolicy
import torch


class IndependentRLRunner(Runner):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self._collector = VersusPlayCollector(
            self.env, self.policy_black, self.policy_white, out_device=self.cfg.get("out_device", None), augment=self.cfg.get("augment", False),)

    def _epoch(self, epoch: int) -> dict[str, Any]:
        data_black, data_white, info = self._collector.rollout(self.steps)
        info = add_prefix(info, "versus_play/")
        info['fps'] = info['versus_play/fps']
        del info['versus_play/fps']
        info.update(
            add_prefix(
                self.policy_black.learn(
                    data_black.to_tensordict()), "policy_black/"
            )
        )
        del data_black
        info.update(
            add_prefix(
                self.policy_white.learn(
                    data_white.to_tensordict()), "policy_white/"
            )
        )
        del data_white

        if epoch % 50 == 0 and epoch != 0:
            torch.cuda.empty_cache()

        return info

    def _post_run(self):
        pass

    def _log(self, info: dict[str, Any], epoch: int):
        if epoch % 5 == 0:
            info.update(
                {
                    "eval/black_vs_white": eval_win_rate(
                        self.eval_env,
                        player_black=self.policy_black,
                        player_white=self.policy_white,
                    ),
                    "eval/black_vs_baseline": eval_win_rate(
                        self.eval_env,
                        player_black=self.policy_black,
                        player_white=self.baseline,
                    ),
                    "eval/baseline_vs_white": eval_win_rate(
                        self.eval_env,
                        player_black=self.baseline,
                        player_white=self.policy_white,
                    ),
                }
            )

            print(
                "Black vs White:{:.2f}%\tBlack vs Baseline:{:.2f}%\tBaseline vs White:{:.2f}%".format(
                    info["eval/black_vs_white"] * 100,
                    info["eval/black_vs_baseline"] * 100,
                    info["eval/baseline_vs_white"] * 100,
                )
            )
        return super()._log(info, epoch)


class MixedRLRunner(Runner):
    """IndependentRL với mixed opponent: xen kẽ self-play và đấu minimax.

    Mỗi epoch:
      - `self_play_ratio` tỉ lệ epoch: black vs white (cả hai học)
      - phần còn lại: black vs minimax (chỉ black học) + minimax vs white (chỉ white học)

    Args (từ cfg):
        minimax_depth (int): Độ sâu minimax, mặc định 4.
        self_play_ratio (float): Tỉ lệ epoch dùng self-play, mặc định 0.5.
        black_checkpoint, white_checkpoint: Load từ checkpoint sẵn có.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self._self_play_collector = VersusPlayCollector(
            self.env, self.policy_black, self.policy_white,
            out_device=cfg.get("out_device", None),
            augment=cfg.get("augment", False),
        )
        minimax = MinimaxPolicy(
            board_size=cfg.board_size,
            n_in_row=cfg.get("n_in_row", 5),
            depth=cfg.get("minimax_depth", 4),
            restrict_center=cfg.get("restrict_center", False),
        )
        # Minimax envs: cần 2 env riêng vì mỗi collector giữ state riêng
        mm_num_envs = cfg.get("minimax_num_envs", 8)
        def _make_mm_env():
            return GomokuEnv(
                num_envs=mm_num_envs,
                board_size=cfg.board_size,
                n_in_row=cfg.get("n_in_row", 5),
                device=cfg.device,
                restrict_center=cfg.get("restrict_center", False),
            )
        self._black_vs_mm_collector = VersusPlayCollector(
            _make_mm_env(), self.policy_black, minimax,
            out_device=cfg.get("out_device", None),
            augment=cfg.get("augment", False),
        )
        self._mm_vs_white_collector = VersusPlayCollector(
            _make_mm_env(), minimax, self.policy_white,
            out_device=cfg.get("out_device", None),
            augment=cfg.get("augment", False),
        )
        self._mm_env = self._black_vs_mm_collector._env  # reference for eval
        self._self_play_ratio: float = cfg.get("self_play_ratio", 0.5)

    def _epoch(self, epoch: int) -> dict[str, Any]:
        use_self_play = torch.rand(1).item() < self._self_play_ratio

        info = {}
        if use_self_play:
            data_black, data_white, step_info = self._self_play_collector.rollout(self.steps)
            info.update(add_prefix(step_info, "self_play/"))
            info['fps'] = step_info['fps']
            info.update(add_prefix(self.policy_black.learn(data_black.to_tensordict()), "policy_black/"))
            del data_black
            info.update(add_prefix(self.policy_white.learn(data_white.to_tensordict()), "policy_white/"))
            del data_white
        else:
            mm_steps = self.cfg.get("minimax_steps", self.steps)
            # Black learns from playing against minimax
            data_black, _, step_info_b = self._black_vs_mm_collector.rollout(mm_steps)
            info.update(add_prefix(step_info_b, "black_vs_mm/"))
            info['fps'] = step_info_b['fps']
            info.update(add_prefix(self.policy_black.learn(data_black.to_tensordict()), "policy_black/"))
            del data_black

            # White learns from playing against minimax
            _, data_white, step_info_w = self._mm_vs_white_collector.rollout(mm_steps)
            info.update(add_prefix(step_info_w, "mm_vs_white/"))
            info.update(add_prefix(self.policy_white.learn(data_white.to_tensordict()), "policy_white/"))
            del data_white

        if epoch % 50 == 0 and epoch != 0:
            torch.cuda.empty_cache()

        return info

    def _post_run(self):
        pass

    def _log(self, info: dict[str, Any], epoch: int):
        if epoch % 5 == 0:
            wr_bvw = eval_win_rate(self.eval_env, self.policy_black, self.policy_white)
            info.update({"eval/black_vs_white": wr_bvw})
            print(f"[{epoch}] B vs W:{wr_bvw*100:.1f}%", end="")

        if epoch % 20 == 0:
            minimax_eval = MinimaxPolicy(
                board_size=self.cfg.board_size,
                n_in_row=self.cfg.get("n_in_row", 5),
                depth=self.cfg.get("minimax_depth", 4),
                restrict_center=self.cfg.get("restrict_center", False),
            )
            # n=1: 8 games per matchup (minimax_num_envs=8)
            wr_bvmm = eval_win_rate(self._mm_env, self.policy_black, minimax_eval, n=1)
            wr_mmvw = eval_win_rate(self._mm_env, minimax_eval, self.policy_white, n=1)
            info.update({
                "eval/black_vs_minimax": wr_bvmm,
                "eval/minimax_vs_white": wr_mmvw,
            })
            print(f"  B vs MM:{wr_bvmm*100:.1f}%  W vs MM(white):{(1-wr_mmvw)*100:.1f}%")
        elif epoch % 5 == 0:
            print()
        return super()._log(info, epoch)


class IndependentRLSPRunner(SPRunner):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self._collector = SelfPlayCollector(self.env, self.policy, out_device=self.cfg.get(
            "out_device", None), augment=self.cfg.get("augment", False),)

    def _epoch(self, epoch: int) -> dict[str, Any]:
        data, info = self._collector.rollout(self.steps)
        info = add_prefix(info, "self_play/")
        info['fps'] = info['self_play/fps']
        del info['self_play/fps']
        info.update(add_prefix(self.policy.learn(
            data.to_tensordict()), "policy/"))
        del data

        if epoch % 50 == 0 and epoch != 0:
            torch.cuda.empty_cache()

        return info

    def _post_run(self):
        pass

    def _log(self, info: dict[str, Any], epoch: int):
        if epoch % 5 == 0:
            info.update(
                {
                    "eval/player_vs_player": eval_win_rate(
                        self.eval_env,
                        player_black=self.policy,
                        player_white=self.policy,
                    ),
                    "eval/player_vs_baseline": eval_win_rate(
                        self.eval_env,
                        player_black=self.policy,
                        player_white=self.baseline,
                    ),
                    "eval/baseline_vs_player": eval_win_rate(
                        self.eval_env,
                        player_black=self.baseline,
                        player_white=self.policy,
                    ),
                }
            )
            print(
                "Player vs Player:{:.2f}%\tPlayer vs Baseline:{:.2f}%\tBaseline vs Player:{:.2f}%".format(
                    info["eval/player_vs_player"] * 100,
                    info["eval/player_vs_baseline"] * 100,
                    info["eval/baseline_vs_player"] * 100,
                )
            )
        return super()._log(info, epoch)
