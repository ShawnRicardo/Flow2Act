"""GR00T's original action head with isolated geometry/motion supervision."""

from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7ActionHead
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7DataCollator
from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
import torch
from transformers import AutoConfig, AutoModel, PreTrainedModel

from .auxiliary import Flow2ActGeometryMotion
from .backbone import action_context, encode, image_grids
from .config import Gr00tFlow2ActConfig


class Gr00tFlow2Act(Gr00tN1d7):
    config_class = Gr00tFlow2ActConfig

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Flow2ActGeometryMotion) and module.config.has_motion:
            torch.nn.init.normal_(module.future_queries, std=0.02)

    def __init__(self, config, transformers_loading_kwargs=None):
        # Same modules/names as Gr00tN1d7.__init__, with an explicit Qwen class:
        # the official name-based selector rejects absolute local model paths.
        PreTrainedModel.__init__(self, config)
        loading = transformers_loading_kwargs or {}
        self.backbone = Qwen3Backbone(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=loading,
        )
        self.action_head = Gr00tN1d7ActionHead(config)
        self.collator = Gr00tN1d7DataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=loading,
        )
        # These outputs are unused by GR00T's native hidden-state interface.
        self.backbone.model.language_model.norm.requires_grad_(False)
        head = self.backbone.model.lm_head
        if head.weight is not self.backbone.model.get_input_embeddings().weight:
            head.requires_grad_(False)
        self.geo_motion = Flow2ActGeometryMotion(config.stage_config())
        # A length-one ablation has no historical inputs or trainable history branch.
        if config.stage_config().has_motion and config.memory_length == 1:
            self.geo_motion.memory_norm.requires_grad_(False)
            self.geo_motion.memory_projection.requires_grad_(False)
            self.geo_motion.camera_embedding.requires_grad_(False)

    def _history_suffix(self, inputs, state):
        cfg = self.geo_motion.config
        if not cfg.has_motion:
            return None, None
        histories = inputs.get("history_inputs", [])
        count = cfg.memory_length - 1
        if len(histories) != count:
            raise ValueError("History count must equal memory_length minus one")
        grids = []
        # History encoding is detached, but the memory adapter remains differentiable.
        # AMP must not cache detached casts from history and reuse them for
        # the differentiable current observation (or checkpoint recomputation).
        with (
            torch.no_grad(),
            torch.autocast(
                self.device.type,
                enabled=torch.is_autocast_enabled(self.device.type),
                dtype=torch.get_autocast_dtype(self.device.type),
                cache_enabled=False,
            ),
        ):
            for history in histories:
                output = encode(self.backbone, history)
                grids.append(image_grids(self.backbone, history, output.backbone_features))
        return self.geo_motion.build_suffix(
            grids,
            inputs.get("history_state", state.new_empty(state.shape[0], 0, state.shape[-1])),
            inputs.get("history_valid", state.new_empty(state.shape[0], 0, dtype=torch.bool)),
            inputs.get("history_ages", state.new_empty(state.shape[0], 0, dtype=torch.long)),
            state[:, 0],
        )

    def _encode_inputs(self, inputs, *, training):
        # Keep auxiliary labels out of GR00T.prepare_input's dtype conversion.
        native = {
            k: v
            for k, v in inputs.items()
            if k
            not in (
                "teacher_features",
                "motion_2d",
                "motion_3d",
                "valid_2d",
                "valid_3d",
                "teacher_images",
            )
        }
        backbone_inputs, action_inputs = self.prepare_input(native)
        cfg = self.geo_motion.config
        suffix, mask = self._history_suffix(backbone_inputs, action_inputs.state)
        encoded = encode(
            self.backbone,
            backbone_inputs,
            taps=cfg.student_taps if training and cfg.has_static else (),
            suffix=suffix,
            suffix_mask=mask,
        )
        context = action_context(encoded, cfg.future_horizon) if cfg.has_motion else encoded
        return backbone_inputs, action_inputs, encoded, context

    def forward(self, inputs):
        backbone_inputs, action_inputs, encoded, context = self._encode_inputs(
            inputs, training=True
        )
        output = self.action_head(context, action_inputs)
        cfg = self.geo_motion.config
        result = dict(output)
        result["loss_action"] = output["loss"]
        if cfg.has_static:
            if "teacher_features" not in inputs:
                raise ValueError("Static/motion training requires frozen DA3 targets")
            taps = tuple(image_grids(self.backbone, backbone_inputs, h) for h in encoded.tap_hidden)
            predictions, targets = {}, {}
            if cfg.has_motion:
                queries = encoded.backbone_features[:, -cfg.future_horizon :]
                visual = image_grids(self.backbone, backbone_inputs, encoded.backbone_features)
                predictions = self.geo_motion.read_motion(queries, visual)
                for key in ("motion_2d", "motion_3d", "valid_2d", "valid_3d"):
                    if key in inputs:
                        value = inputs[key].to(device=self.device)
                        if key.startswith("motion_"):
                            if value.dtype != torch.int32:
                                raise TypeError("Motion labels must preserve FP32 bits as int32")
                            value = value.contiguous().view(torch.float32)
                        targets[key] = value
            auxiliary = self.geo_motion.auxiliary_losses(
                taps, inputs["teacher_features"], predictions, targets
            )
            result.update({k: v for k, v in auxiliary.items() if k != "loss"})
            result["loss"] = result["loss"] + auxiliary["loss"]
        return result

    @torch.no_grad()
    def get_action(self, inputs, options=None):
        _, action_inputs, _, context = self._encode_inputs(inputs, training=False)
        return self.action_head.get_action(context, action_inputs, options)


AutoConfig.register(Gr00tFlow2ActConfig.model_type, Gr00tFlow2ActConfig)
AutoModel.register(Gr00tFlow2ActConfig, Gr00tFlow2Act)
