"""Experiment configuration, registered only when this package is requested."""

from dataclasses import dataclass

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config

from .settings_flow2act import Flow2ActSettings


@dataclass(init=False)
class Gr00tFlow2ActConfig(Gr00tN1d7Config):
    model_type: str = "Gr00tN1d7Flow2Act"
    select_layer: int = 16
    stage: str = "baseline"
    memory_length: int | None = None
    supervised_action_horizon: int = 16
    future_horizon: int = 10
    execute_horizon: int = 10
    student_taps: tuple[int, ...] = (7, 10, 12, 15)
    teacher_dim: int = 3072
    teacher_taps: tuple[int, ...] = (19, 27, 33, 39)
    adapter_hidden_dim: int = 1024
    motion_width: int = 512
    readout_hidden_dim: int = 256
    motion_grid_size: int = 32
    geo_loss_weight: float = 0.02
    motion_2d_loss_weight: float = 1.0
    motion_3d_loss_weight: float = 0.1
    motion_2d_beta: float = 1.0 / 256.0
    motion_3d_beta: float = 0.01
    moving_threshold_px: float = 1.0
    readout_horizon_chunk: int = 4
    teacher_weights_dir: str | None = None
    motion_cache_root: str | None = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.memory_length is None:
            self.memory_length = 3 if self.stage in ("motion2d", "motion3d") else 1
        self.student_taps = tuple(self.student_taps)
        self.teacher_taps = tuple(self.teacher_taps)
        if self.teacher_taps != (19, 27, 33, 39):
            raise ValueError("The frozen DA3 teacher uses layers [19,27,33,39]")
        self.stage_config()
        if self.supervised_action_horizon > self.action_horizon:
            raise ValueError("Supervised actions exceed the pretrained model's action capacity")
        if max(self.student_taps) >= self.select_layer:
            raise ValueError("Student taps must fit the retained VLM layers")

    def stage_config(self):
        return Flow2ActSettings(
            stage=self.stage,
            action_horizon=self.supervised_action_horizon,
            future_horizon=self.future_horizon,
            execute_horizon=self.execute_horizon,
            memory_length=self.memory_length,
            vlm_hidden_dim=self.backbone_embedding_dim,
            state_dim=self.max_state_dim,
            student_taps=self.student_taps,
            teacher_taps=self.teacher_taps,
            teacher_dim=self.teacher_dim,
            adapter_hidden_dim=self.adapter_hidden_dim,
            width=self.motion_width,
            readout_hidden_dim=self.readout_hidden_dim,
            motion_grid_size=self.motion_grid_size,
            geo_loss_weight=self.geo_loss_weight,
            motion_2d_loss_weight=self.motion_2d_loss_weight,
            motion_3d_loss_weight=self.motion_3d_loss_weight,
            motion_2d_beta=self.motion_2d_beta,
            motion_3d_beta=self.motion_3d_beta,
            moving_threshold_px=self.moving_threshold_px,
            readout_horizon_chunk=self.readout_horizon_chunk,
        )
