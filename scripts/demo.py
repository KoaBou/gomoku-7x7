import hydra
from omegaconf import DictConfig, OmegaConf
from gomoku_rl import CONFIG_PATH
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow
import logging
from gomoku_rl.policy import get_policy, Policy
from gomoku_rl.utils.policy import uniform_policy, _policy_t
from gomoku_rl.utils.minimax import MinimaxPolicy
from torchrl.data.tensor_specs import (
    DiscreteTensorSpec,
    CompositeSpec,
    UnboundedContinuousTensorSpec,
    BinaryDiscreteTensorSpec,
)
import torch
from PyQt5.QtWidgets import (
    QWidget,
    QAction,
    QActionGroup,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
)
from PyQt5.QtGui import (
    QPainter,
    QColor,
    QBrush,
    QPen,
    QPaintEvent,
    QFont,
    QMouseEvent,
    QKeySequence,
)
from PyQt5.QtCore import Qt, QSize, pyqtSignal
import logging

import enum
import os
import random as _random

from gomoku_rl.core import Gomoku
import torch
from tensordict import TensorDict


class Piece(enum.Enum):
    EMPTY = enum.auto()
    BLACK = enum.auto()
    WHITE = enum.auto()


def _is_action_valid(x: int, y: int, board_size: int):
    return 0 <= x < board_size and 0 <= y < board_size


_RELEASE_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release")
)


def find_release_versions() -> list[tuple[str, str]]:
    """Return [(version_name, checkpoints_dir), ...] sorted by version, newest first."""
    if not os.path.isdir(_RELEASE_DIR):
        return []
    versions = []
    for name in os.listdir(_RELEASE_DIR):
        ckpt_dir = os.path.join(_RELEASE_DIR, name, "checkpoints")
        if os.path.isdir(ckpt_dir):
            versions.append((name, ckpt_dir))
    versions.sort(key=lambda x: x[0], reverse=True)
    return versions


def make_model(cfg: DictConfig):
    board_size = cfg.board_size
    device = cfg.device
    action_spec = DiscreteTensorSpec(
        board_size * board_size,
        shape=[
            1,
        ],
        device=device,
    )
    # when using PPO, setting num_envs=1 will cause an error in critic
    observation_spec = CompositeSpec(
        {
            "observation": UnboundedContinuousTensorSpec(
                device=cfg.device,
                shape=[2, 3, board_size, board_size],
            ),
            "action_mask": BinaryDiscreteTensorSpec(
                n=board_size * board_size,
                device=device,
                shape=[2, board_size * board_size],
                dtype=torch.bool,
            ),
        },
        shape=[
            2,
        ],
        device=device,
    )
    model = get_policy(
        name=cfg.algo.name,
        cfg=cfg.algo,
        action_spec=action_spec,
        observation_spec=observation_spec,
        device=cfg.device,
    )
    return model


class ColorChoiceOverlay(QWidget):
    """Full-cover overlay shown before each game to pick human color."""

    color_chosen = pyqtSignal(object)  # emits Piece.BLACK / Piece.WHITE / None (random)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background-color: rgba(0,0,0,170);")

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(14)

        title = QLabel("Chọn màu quân cờ")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setStyleSheet("color: white; background: transparent;")
        layout.addWidget(title)

        subtitle = QLabel("Đen đi trước · Trắng đi sau")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setFont(QFont("Arial", 11))
        subtitle.setStyleSheet("color: #ccc; background: transparent;")
        layout.addWidget(subtitle)
        layout.addSpacing(10)

        _BTN = (
            "QPushButton { background:#f5f5f5; border-radius:10px; "
            "padding:12px 28px; font-size:15px; font-weight:bold; color:#222; }"
            "QPushButton:hover { background:#4a90d9; color:white; }"
        )
        for text, piece in [
            ("⬛  Đi trước  (Đen)", Piece.BLACK),
            ("⬜  Đi sau    (Trắng)", Piece.WHITE),
            ("🎲  Ngẫu nhiên", None),
        ]:
            btn = QPushButton(text)
            btn.setMinimumWidth(240)
            btn.setStyleSheet(_BTN)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked, p=piece: self._choose(p))
            layout.addWidget(btn, alignment=Qt.AlignCenter)

    def _choose(self, piece):
        self.color_chosen.emit(piece)
        self.hide()

    def showOver(self, parent_rect):
        self.setGeometry(parent_rect)
        self.show()
        self.raise_()


class GomokuBoard(QWidget):
    def __init__(
        self,
        grid_size: int,
        piece_radius: int,
        board_size: int = 19,
        n_in_row: int = 5,
        human_color: Piece | None = Piece.BLACK,
        model: _policy_t | None = None,
        model_black: _policy_t | None = None,
        model_white: _policy_t | None = None,
        model_name: str = "Unknown",
        restrict_center: bool = False,
        random_color: bool = False,
    ):
        super().__init__()
        self.board_size = board_size
        self.n_in_row = n_in_row
        self.restrict_center = restrict_center
        self.random_color = random_color
        self.grid_size = grid_size
        self.piece_radius = piece_radius
        self.model_name = model_name
        assert self.board_size >= n_in_row

        self.board: list[list[Piece]] = [
            [Piece.EMPTY] * board_size for _ in range(board_size)
        ]  # 0 represents an empty intersection

        self.latest_move: tuple[int, int] | None = None

        if random_color:
            self.human_color = _random.choice([Piece.BLACK, Piece.WHITE])
        else:
            self.human_color = human_color
        # Dual-model support: model_black/model_white override single model
        self.model_black = model_black or model or uniform_policy
        self.model_white = model_white or model or uniform_policy

        self._env = Gomoku(num_envs=1, board_size=board_size, n_in_row=n_in_row, device="cpu",
                           restrict_center=restrict_center)
        self._env.reset()

        self.setStyleSheet("background-color: rgba(255,212,101,255);")
        tmp = (self.board_size - 1) * self.grid_size + 100
        self.setMinimumHeight(tmp)
        self.setMinimumWidth(tmp)

        # Overlay — shown immediately; game starts after color is picked
        self._overlay = ColorChoiceOverlay(self)
        self._overlay.color_chosen.connect(self._on_color_chosen)

    def _on_color_chosen(self, piece):
        if piece is None:
            self.random_color = True
            self.human_color = _random.choice([Piece.BLACK, Piece.WHITE])
            logging.info(f"Random color: Human plays {self.human_color.name}")
        else:
            self.random_color = False
            self.human_color = piece
        if self.human_color == Piece.WHITE:
            self._AI_step()
        self.update()

    def resizeEvent(self, event):
        self._overlay.setGeometry(self.rect())
        super().resizeEvent(event)

    def reset(self):
        for i in range(len(self.board)):
            for j in range(len(self.board[0])):
                self.board[i][j] = Piece.EMPTY

        self._env.reset()
        self.latest_move = None
        self.update()

        # Show overlay so player picks color for the new game
        self._overlay.showOver(self.rect())

    @property
    def current_player(self):
        turn = self._env.turn.item()
        if turn == 0:
            return Piece.BLACK
        else:
            return Piece.WHITE

    @property
    def done(self):
        return self._env.done.item()

    def _is_action_valid(self, action: int):
        return self._env.is_valid(torch.tensor([action])).item()

    def _AI_step(self):
        if self.done:
            logging.warning(f"_AI_step:Game already done!!!")
            return

        tensordict = TensorDict(
            {
                "observation": self._env.get_encoded_board(),
                "action_mask": self._env.get_action_mask(),
            },
            batch_size=1,
        )
        ai_model = self.model_black if self.current_player == Piece.BLACK else self.model_white
        with torch.no_grad():
            tensordict = ai_model(tensordict).cpu()
        action: int = tensordict["action"].item()
        x = action // self.board_size
        y = action % self.board_size

        assert self._is_action_valid(action)

        logging.info(f"AI [{self.model_name}]:{self.current_player} ({x},{y})")
        self.step([x, y])

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter()
        painter.begin(self)
        self.drawBoard(painter)
        painter.end()

    def drawBoard(self, painter: QPainter):
        # Define the size of the board and calculate intersection size
        w, h = self.width(), self.height()
        # assert w < h
        self.total_board_size = (self.board_size - 1) * self.grid_size
        assert self.total_board_size < h
        self.margin_size_x = int((w - self.total_board_size) / 2)
        self.margin_size_y = min(int((h - self.total_board_size) / 2), 80)

        # Draw board grid
        painter.setPen(QColor(0, 0, 0))
        painter.setFont(QFont("Arial", 16))
        for i in range(self.board_size):
            painter.drawLine(
                self.margin_size_x,
                self.margin_size_y + i * self.grid_size,
                self.margin_size_x + self.total_board_size,
                self.margin_size_y + i * self.grid_size,
            )
            painter.drawLine(
                self.margin_size_x + i * self.grid_size,
                self.margin_size_y,
                self.margin_size_x + i * self.grid_size,
                self.margin_size_y + self.total_board_size,
            )

            painter.drawText(
                self.margin_size_x - 35,
                self.margin_size_y + i * self.grid_size + 10,
                f"{i:>2d}",
            )

            painter.drawText(
                self.margin_size_x + i * self.grid_size - 10,
                self.margin_size_y - 15,
                f"{i:2d}",
            )

        # Draw stones
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.board[i][j] == Piece.BLACK:
                    painter.setBrush(QBrush(QColor(0, 0, 0)))
                    painter.drawEllipse(
                        self.margin_size_x - self.piece_radius + i * self.grid_size,
                        self.margin_size_y - self.piece_radius + j * self.grid_size,
                        self.piece_radius * 2,
                        self.piece_radius * 2,
                    )
                elif self.board[i][j] == Piece.WHITE:
                    painter.setBrush(QBrush(QColor(255, 255, 255)))
                    painter.drawEllipse(
                        self.margin_size_x - self.piece_radius + i * self.grid_size,
                        self.margin_size_y - self.piece_radius + j * self.grid_size,
                        self.piece_radius * 2,
                        self.piece_radius * 2,
                    )

        if self.latest_move is not None:
            x, y = self.latest_move
            if self.board[x][y] == Piece.BLACK:
                painter.setPen(QPen(QColor(255, 255, 255), 2))
            elif self.board[x][y] == Piece.WHITE:
                painter.setPen(QPen(QColor(0, 0, 0), 2))

            painter.drawLine(
                self.margin_size_x + x * self.grid_size,
                self.margin_size_y + y * self.grid_size - int(self.piece_radius * 0.75),
                self.margin_size_x + x * self.grid_size,
                self.margin_size_y + y * self.grid_size + int(self.piece_radius * 0.75),
            )
            painter.drawLine(
                self.margin_size_x + x * self.grid_size - int(self.piece_radius * 0.75),
                self.margin_size_y + y * self.grid_size,
                self.margin_size_x + x * self.grid_size + int(self.piece_radius * 0.75),
                self.margin_size_y + y * self.grid_size,
            )

    def step(self, action: list[int]):
        assert 2 == len(action)
        x = action[0]
        y = action[1]

        valid = self._is_action_valid(x * self.board_size + y)

        if not valid:
            logging.warning(f"Invalid Action: ({x},{y})")
            return

        self.board[x][y] = self.current_player
        self.latest_move = (x, y)

        self._env.step(torch.tensor([x * self.board_size + y]))
        self.update()  # Redraw the board

        if self.done:
            if self.current_player == Piece.BLACK:
                color = "WHITE"
            else:
                color = "BLACK"
            print("{} wins.".format(color))

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            # Calculate the clicked intersection
            x = int(
                (event.x() - self.margin_size_x + self.piece_radius) / self.grid_size
            )
            y = int(
                (event.y() - self.margin_size_y + self.piece_radius) / self.grid_size
            )

            if self.done:
                return

            if not self._is_action_valid(x * self.board_size + y):
                return

            human_turn = (
                self.human_color is not None and self.current_player == self.human_color
            )

            if human_turn and _is_action_valid(x, y, self.board_size):
                logging.info(f"Human:{self.current_player} ({x},{y})")
                self.step([x, y])
                if not self.done:
                    self._AI_step()

    def sizeHint(self) -> QSize:
        tmp = (self.board_size - 1) * self.grid_size + 100
        return QSize(tmp, tmp)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="demo")
def main(cfg: DictConfig):
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)

    # 设计的有点问题，耦合了
    # 有空再改

    human_black_cfg = cfg.get("human_black", True)
    random_color = (str(human_black_cfg).lower() == "random")
    if random_color:
        human_color = _random.choice([Piece.BLACK, Piece.WHITE])
    elif human_black_cfg:
        human_color = Piece.BLACK
    else:
        human_color = Piece.WHITE

    model = model_black = model_white = None

    if cfg.get("use_minimax", False):
        depth = cfg.get("minimax_depth", 4)
        model = MinimaxPolicy(
            board_size=cfg.get("board_size", 15),
            n_in_row=cfg.get("n_in_row", 5),
            depth=depth,
            restrict_center=cfg.get("restrict_center", False),
        )
        model_name = f"Minimax(depth={depth})"
        print(f"AI: {model_name}")
    elif cfg.get("checkpoint_black", None) or cfg.get("checkpoint_white", None):
        # Dual-model mode: separate checkpoints for black and white
        ckpt_black = cfg.get("checkpoint_black", None)
        ckpt_white = cfg.get("checkpoint_white", None)
        if ckpt_black:
            model_black = make_model(cfg)
            model_black.load_state_dict(torch.load(ckpt_black, map_location=cfg.device))
            model_black.eval()
        if ckpt_white:
            model_white = make_model(cfg)
            model_white.load_state_dict(torch.load(ckpt_white, map_location=cfg.device))
            model_white.eval()
        b_name = ckpt_black.split("/")[-1] if ckpt_black else "Random"
        w_name = ckpt_white.split("/")[-1] if ckpt_white else "Random"
        model_name = f"RL(B={b_name}, W={w_name})"
        print(f"AI: Dual RL model — Black: {b_name}, White: {w_name}")
    elif model_ckpt_path := cfg.get("checkpoint", None):
        model = make_model(cfg)
        model.load_state_dict(torch.load(model_ckpt_path, map_location=cfg.device))
        model.eval()
        model_name = f"RL({model_ckpt_path.split('/')[-1]})"
        print(f"AI: RL model ({model_ckpt_path})")
    else:
        model = uniform_policy
        model_name = "Random"
        print("AI: Random")

    app = QApplication(sys.argv)

    board = GomokuBoard(
        grid_size=cfg.get("grid_size", 28),
        piece_radius=cfg.get("piece_radius", 12),
        board_size=cfg.get("board_size", 15),
        n_in_row=cfg.get("n_in_row", 5),
        human_color=human_color,
        model=model,
        model_black=model_black,
        model_white=model_white,
        model_name=model_name,
        restrict_center=cfg.get("restrict_center", False),
        random_color=random_color,
    )

    window = QMainWindow()
    window.setMinimumSize(board.sizeHint())
    window.setWindowTitle("demo")

    central_widget = QWidget()
    label = QLabel()
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFont(QFont("Arial", 24))
    label.setText("")
    label.setMinimumHeight(32)

    layout = QVBoxLayout(central_widget)
    layout.addWidget(label, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignVCenter)
    layout.addWidget(board, Qt.AlignmentFlag.AlignCenter)
    window.setCentralWidget(central_widget)

    menu = window.menuBar().addMenu("&Menu")
    status_bar = window.statusBar()
    open_action = QAction("&Open")

    def open_file():
        path = QFileDialog.getOpenFileName(
            parent=window, caption="Open", filter="*.pt"
        )[0]
        if path:
            if not isinstance(board.model, Policy):
                board.model = make_model(cfg)

            try:
                board.model.load_state_dict(torch.load(path, map_location=cfg.device))
                board.model.eval()
                status_bar.showMessage(f"Checkpoint path:{path}")
            except Exception:
                logging.warning(
                    f"Failed to load checkpoint {path}. Use the random policy"
                )
                board.model = uniform_policy

    open_action.triggered.connect(open_file)
    open_action.setShortcut(QKeySequence.Open)
    open_action.setToolTip("Load a pretrained checkpoint.")
    menu.addAction(open_action)

    reset_action = QAction("&Reset")
    reset_action.triggered.connect(board.reset)
    reset_action.setShortcut("Ctrl+R")
    reset_action.setToolTip("Reset the board.")
    menu.addAction(reset_action)

    human_color_action_group = QActionGroup(window)

    black_color_action = QAction("&Black")
    black_color_action.setCheckable(True)
    human_color_action_group.addAction(black_color_action)

    def _black():
        board.human_color = Piece.BLACK
        board.reset()

    black_color_action.triggered.connect(_black)

    white_color_action = QAction("&White")
    white_color_action.setCheckable(True)
    human_color_action_group.addAction(white_color_action)

    def _white():
        board.human_color = Piece.WHITE
        board.reset()

    white_color_action.triggered.connect(_white)

    random_color_action = QAction("&Random")
    random_color_action.setCheckable(True)
    human_color_action_group.addAction(random_color_action)

    def _random_color():
        board.random_color = True
        board.reset()

    random_color_action.triggered.connect(_random_color)

    black_color_action.setChecked(not random_color and board.human_color == Piece.BLACK)
    white_color_action.setChecked(not random_color and board.human_color == Piece.WHITE)
    random_color_action.setChecked(random_color)

    # Menu color actions: set color directly (skip overlay) then reset
    def _black():
        board.random_color = False
        board.human_color = Piece.BLACK
        board.reset()

    def _white():
        board.random_color = False
        board.human_color = Piece.WHITE
        board.reset()

    def _random_color_full():
        board.random_color = True
        board.reset()

    black_color_action.triggered.disconnect()
    black_color_action.triggered.connect(_black)
    white_color_action.triggered.disconnect()
    white_color_action.triggered.connect(_white)
    random_color_action.triggered.disconnect()
    random_color_action.triggered.connect(_random_color_full)

    menu.addSeparator().setText("Human Color")
    menu.addAction(black_color_action)
    menu.addAction(white_color_action)
    menu.addAction(random_color_action)

    # ── Release version menu ────────────────────────────────────────────────
    versions = find_release_versions()
    if versions:
        release_menu = window.menuBar().addMenu("&Release")
        version_group = QActionGroup(window)
        version_group.setExclusive(True)

        # Detect which version (if any) is currently loaded
        current_ckpt_b = cfg.get("checkpoint_black", "")
        active_version = None
        for vname, _ in versions:
            if vname in str(current_ckpt_b):
                active_version = vname
                break

        for vname, ckpt_dir in versions:
            action = QAction(vname, window)
            action.setCheckable(True)
            action.setChecked(vname == active_version)
            version_group.addAction(action)
            release_menu.addAction(action)

            def _load_version(_checked, _vname=vname, _ckpt_dir=ckpt_dir):
                ckpt_b = os.path.join(_ckpt_dir, "black.pt")
                ckpt_w = os.path.join(_ckpt_dir, "white.pt")
                try:
                    new_black = make_model(cfg)
                    new_black.load_state_dict(torch.load(ckpt_b, map_location=cfg.device))
                    new_black.eval()
                    board.model_black = new_black
                except Exception as e:
                    logging.warning(f"Failed to load black.pt from {_vname}: {e}")

                try:
                    new_white = make_model(cfg)
                    new_white.load_state_dict(torch.load(ckpt_w, map_location=cfg.device))
                    new_white.eval()
                    board.model_white = new_white
                except Exception as e:
                    logging.warning(f"Failed to load white.pt from {_vname}: {e}")

                board.model_name = f"RL({_vname})"
                status_bar.showMessage(f"Loaded release {_vname}")
                board.reset()

            action.triggered.connect(_load_version)

    window.show()
    board._overlay.showOver(board.rect())
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
