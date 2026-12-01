from .base import ModelQuantConfig


class _GlmSteam320BConfig(ModelQuantConfig):
    """TheDrummer/GLM-Steam-320B-A18B-v2, a GLM-5.3-Flash (glm5_next) fine-tune.

    Target layout is the Local Inference Lab GLM-5.3-Flash ModelOpt
    MIXED_PRECISION checkpoint:

      routed experts L3-44   NVFP4 W4A4 (static input_scale)   <- calibrated here
      MTP L45 routed experts NVFP4 W4A16                       <- data-free, export
      attention/indexer/shared experts  MXFP8 (dynamic acts)   <- data-free, export
      dense L0-2, router, mHC, norms, embed, lm_head, vision   BF16

    So the only thing activation calibration has to measure is the input amax
    of every routed-expert projection. Weight quantizers stay off: the export
    builder computes NVFP4 weight scales from the weights themselves (with an
    MSE block-scale search), and it would also have to cover experts that
    natural top-8 routing never sent a token to.

    Deliberately does not inherit COMMON_QUANT_OVERRIDES (FP8 KV, blanket
    self_attn disable). Everything is disabled first and only the routed-expert
    input quantizers are re-enabled, so no later pattern can widen the scope.
    quantize_layerwise.py additionally validates the enabled set by regex.
    """

    def get_model_cls(self):
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

        return Glm5NextForConditionalGeneration

    def register_moe(self):
        from moe_registry import register_glm5_next_moe_for_quantization

        register_glm5_next_moe_for_quantization()

    def get_all_quant_overrides(self) -> dict:
        return dict(self.extra_quant_overrides)


GlmSteam320BConfig = _GlmSteam320BConfig(
    model_id="TheDrummer/GLM-Steam-320B-A18B-v2-FP8",
    trust_remote_code=False,
    streaming=True,
    base_quant_cfg="NVFP4_DEFAULT_CFG",
    extra_quant_overrides={
        # Off everywhere first. Order matters: later entries win.
        "*weight_quantizer": {"enable": False},
        "*input_quantizer": {"enable": False},
        "*output_quantizer": {"enable": False},
        "*q_bmm_quantizer": {"enable": False},
        "*[kv]_bmm_quantizer": {"enable": False},
        "*softmax_quantizer": {"enable": False},
        # Routed experts only (after unfusing: mlp.experts.{gate,up,down}_proj.{E}).
        # shared_experts is a sibling of experts, so "*mlp.experts.*" cannot
        # match it. expand_enable_overrides fills in NVFP4 input attrs.
        "*mlp.experts.*input_quantizer": {"enable": True},
    },
)
