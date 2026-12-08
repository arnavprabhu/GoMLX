# SPDX-License-Identifier: Apache-2.0
"""
Batched engine for continuous batching with multiple concurrent users.

This engine wraps AsyncEngineCore to provide continuous batching
for better throughput when serving multiple concurrent requests.
"""

import asyncio
import contextlib
import copy
import functools
import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from ..adapter.output_parser import repair_tool_parser
from ..api.tool_calling import convert_tools_for_template
from ..model_settings import (
    a8_prefill_on,
    ane_prefill_backend,
    ane_prefill_fraction,
    specprefill_draft,
    validate_ane_prefill,
)
from ..oqh.format import is_oqh_checkpoint
from ..patches.mlx_lm_mtp import drafter_target
from ..specprefill.draft import attach_specprefill_draft
from ..speculative.dflash import attach_drafter, detach_drafter
from ..utils.prefix_tokens import encode_prompt, prefix_token_cache_for
from ..utils.tokenizer import get_tokenizer_config, is_mimo_tool_template
from .base import (
    GenerationOutput,
    _BatchedEngineBase,
    _clear_teardown_references,
    _close_engine_core,
    _warn_scheduler_unreachable_once,
)

logger = logging.getLogger(__name__)


# Optional Harmony adapter import
try:
    from ..adapter.harmony import preprocess_harmony_messages

    HAS_HARMONY_ADAPTER = True
except ImportError:
    HAS_HARMONY_ADAPTER = False
    preprocess_harmony_messages = None  # type: ignore


def _mtp_sidecar_load_kwargs(model_name: str) -> dict[str, Any]:
    """Loader kwargs for a MiMo MTP sidecar next to the checkpoint.

    MLX conversions of MiMo V2 drop the next-token-prediction layers; the
    upstream ``model_mtp.safetensors`` under ``<model>/mtp/`` restores
    Lightning MTP decoding (same rule as ``load_text_model``).
    """
    from ..utils.model_loading import mimo_mtp_sidecar_config

    sidecar_config = mimo_mtp_sidecar_config(model_name)
    return {"model_config": sidecar_config} if sidecar_config else {}


class BatchedEngine(_BatchedEngineBase):
    """
    Batched engine for continuous batching.

    This engine provides better throughput when serving multiple
    concurrent users by batching requests together.
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        scheduler_config: Any | None = None,
        stream_interval: int = 1,
        enable_thinking: bool | None = None,
        model_settings: Any | None = None,
        prefill_eviction_callback: Any | None = None,
    ):
        """
        Initialize the batched engine.

        Args:
            model_name: HuggingFace model name or local path
            trust_remote_code: Whether to trust remote code
            scheduler_config: Optional scheduler configuration
            stream_interval: Tokens to batch before streaming (1=every token)
            enable_thinking: Enable thinking mode for reasoning models (passed to chat_template_kwargs)
            model_settings: Optional per-model settings for post-load transforms
        """
        self._init_batched_state(
            model_name=model_name,
            trust_remote_code=trust_remote_code,
            scheduler_config=scheduler_config,
            stream_interval=stream_interval,
            enable_thinking=enable_thinking,
            model_settings=model_settings,
            prefill_eviction_callback=prefill_eviction_callback,
        )
        self._model = None
        self._grammar_compiler_lock = threading.Lock()

    def _grammar_cache_limit_bytes(self) -> int | None:
        if self.model_type == "k2_horizon":
            return 64 * 1024**2
        from ..api.grammar import GRAMMAR_CACHE_LIMIT_BYTES

        return GRAMMAR_CACHE_LIMIT_BYTES

    @property
    def supports_logprobs(self) -> bool:
        return True

    @property
    def model_type(self) -> str | None:
        """Get the model type from config (e.g., 'gpt_oss', 'llama', 'qwen2')."""
        if getattr(self, "_model", None) is None:
            return None
        try:
            if hasattr(self._model, "config"):
                config = self._model.config
                if hasattr(config, "model_type"):
                    model_type = config.model_type
                    return model_type if isinstance(model_type, str) else None
                elif isinstance(config, dict):
                    model_type = config.get("model_type")
                    return model_type if isinstance(model_type, str) else None
            if hasattr(self._model, "args"):
                args = self._model.args
                if hasattr(args, "model_type"):
                    model_type = args.model_type
                    return model_type if isinstance(model_type, str) else None
        except Exception as e:
            logger.debug(f"Error getting model_type: {e}")
        return None

    def _preprocess_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Preprocess messages for model-specific formats.

        Handles Harmony formatting and required K2 assistant reasoning fields.

        Args:
            messages: List of chat messages

        Returns:
            Preprocessed messages
        """
        if self.model_type == "gpt_oss" and HAS_HARMONY_ADAPTER:
            return preprocess_harmony_messages(messages)
        if self.model_type == "k2_horizon":
            from ..api.utils import extract_k2_horizon_messages

            return extract_k2_horizon_messages(messages)
        return messages

    async def start(self) -> None:
        """Start the engine (load model if not loaded)."""
        if self._loaded:
            return

        import asyncio

        from ..engine_core import AsyncEngineCore, EngineConfig
        from ..scheduler import SchedulerConfig
        from ..utils.model_loading import (
            lm_load_compat,
            maybe_apply_pre_load_patches,
            maybe_load_custom_quantization,
        )

        # Build tokenizer config with model-specific fixes
        tokenizer_config = get_tokenizer_config(
            self._model_name,
            trust_remote_code=self._trust_remote_code,
        )

        # Apply pre-load patches that need to register modules into
        # sys.modules before mlx_lm.load() runs (e.g. DeepSeek V4 PR 1192,
        # native MTP PR 990 / PR 15). Gated on model_type and per-model
        # settings, so other models pay zero cost.
        maybe_apply_pre_load_patches(
            self._model_name, model_settings=self._model_settings
        )

        # Load model on the global MLX executor to avoid blocking the event loop
        # while ensuring no concurrent Metal operations. See issue #85.
        from ..engine_core import get_mlx_executor

        def _load_model_sync():
            custom_loaded = maybe_load_custom_quantization(
                self._model_name,
                is_vlm=False,
            )
            if custom_loaded is not None:
                model, processor = custom_loaded
                return model, getattr(processor, "tokenizer", processor)

            return lm_load_compat(
                self._model_name,
                tokenizer_config=tokenizer_config,
                trust_remote_code=self._trust_remote_code,
                **_mtp_sidecar_load_kwargs(self._model_name),
                # With expert offload the load stays lazy so the wrap below
                # can drop non-resident expert tensors BEFORE anything
                # materializes them; materialize_lazy_state then evaluates
                # what remains. Without offload, load eagerly as before.
                lazy=bool(
                    getattr(self._model_settings, "moe_expert_offload_enabled", False)
                ),
            )

        loop = asyncio.get_running_loop()
        self._model, self._tokenizer = await loop.run_in_executor(
            get_mlx_executor(), _load_model_sync
        )
        # The scheduler repairs only its deep copy, and API tool parsing reads
        # this tokenizer. Repair it here only for MiMo-format templates (#4933).
        if is_mimo_tool_template(getattr(self._tokenizer, "chat_template", None)):
            repair_tool_parser(self._tokenizer)
        self._prefix_tokens = prefix_token_cache_for(self._tokenizer)

        # Apply post-load transforms (e.g., IndexCache for DSA models)
        from ..utils.model_loading import apply_post_load_transforms

        self._model = apply_post_load_transforms(self._model, self._model_settings)

        offload_hooks = await self._apply_moe_expert_offload(self._model, loop)
        moe_offload_wrapped = offload_hooks[0]
        offload_rest = offload_hooks[1:]

        await self._apply_post_offload_weight_transforms(
            self._model,
            loop,
            moe_offload_wrapped,
        )

        # Install after TurboQuant so only non-quantized, long SDPA256 prefills
        # take the bounded route used by the prefill memory estimator.
        self._apply_common_attention_and_moe_patches()

        # Qwen3.5/3.6 q4 prefill linears -> native qmm tile tuned for long
        # batches. Strictly gated in the patch; decode and unsupported linears
        # fall through.
        if (
            getattr(self._model_settings, "qwen35_q4_mlp_prefill_enabled", True)
            is not False
        ):
            try:
                from ..patches.qwen35_q4_mlp import (
                    apply_qwen35_q4_lm_prefill_linear_patch,
                    apply_qwen35_q4_mlp_patch,
                )

                apply_qwen35_q4_mlp_patch()
                apply_qwen35_q4_lm_prefill_linear_patch()
            except Exception:
                logger.debug("Qwen q4 MLP prefill patch not applied", exc_info=True)

        # oQ mixed-bit QxA8 prefill kernels.
        oqh = is_oqh_checkpoint(self._model_name)
        if oqh and a8_prefill_on(self._model_settings):
            logger.warning("A8 prefill does not read oQh weights; it stays off")
        elif a8_prefill_on(self._model_settings):
            try:
                from ..patches.qwen35_oq_a8 import apply_qwen35_oq_a8_patch

                apply_qwen35_oq_a8_patch(
                    self._model,
                    min_tokens=int(
                        getattr(self._model_settings, "a8_prefill_min_tokens", 128)
                    ),
                )
            except Exception:
                logger.debug("oQ A8 prefill patch not applied", exc_info=True)

        ane_backend = ane_prefill_backend(self.model_type)
        ane_enabled = getattr(self._model_settings, "qwen35_ane_prefill_enabled", False)
        if ane_enabled and oqh:
            logger.warning("ANE prefill does not read oQh weights; it stays off")
            ane_enabled = False
        if ane_enabled:
            validate_ane_prefill(self._model_settings.to_dict(), self.model_type)
            ane_fraction = ane_prefill_fraction(
                self._model_settings.qwen35_ane_prefill_fraction, self.model_type
            )
        if ane_enabled and ane_backend == "k2":
            from ..patches.k2_horizon.ane_prefill import enable_ane_prefill

            await loop.run_in_executor(
                get_mlx_executor(),
                lambda: enable_ane_prefill(
                    self._model,
                    fraction=ane_fraction,
                    shared_fraction=self._model_settings.qwen35_ane_prefill_shared_fraction,
                    width=self._model_settings.qwen35_ane_prefill_sequence_length,
                ),
            )

        ane_prefill_sequence_length = 0
        if ane_enabled and ane_backend == "qwen":
            try:
                from ..patches.qwen35_ane_prefill import enable_qwen35_ane_prefill

                requested_ane_sequence_length = int(
                    getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_sequence_length",
                        2048,
                    )
                )
                ane_kwargs = self._qwen_ane_prefill_kwargs(
                    ane_fraction,
                    requested_ane_sequence_length,
                    install_dispatch=True,
                    packed_projections=False,
                )
                ane_count = await loop.run_in_executor(
                    get_mlx_executor(),
                    lambda: enable_qwen35_ane_prefill(self._model, **ane_kwargs),
                )
                if ane_count or getattr(
                    self._model, "_omlx_ane_gdn_prefill_count", 0
                ):
                    ane_prefill_sequence_length = requested_ane_sequence_length
            except Exception:
                logger.warning("Qwen ANE prefill not enabled", exc_info=True)

        # Create engine config (copy to avoid mutating the shared instance)
        scheduler_config = (
            copy.copy(self._scheduler_config)
            if self._scheduler_config
            else SchedulerConfig()
        )
        scheduler_config.moe_offload_active = bool(moe_offload_wrapped)
        signature = getattr(self._model, "_omlx_k2_ane_signature", None)
        if signature:
            scheduler_config.model_name = (
                (scheduler_config.model_name or self._model_name) + ":" + signature
            )
        engine_config = EngineConfig(
            model_name=self._model_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
            prefill_eviction_callback=self._prefill_eviction_callback,
        )

        # Create async engine
        self._engine = AsyncEngineCore(
            model=self._model,
            tokenizer=self._tokenizer,
            config=engine_config,
        )

        await self._engine.engine.start()

        scheduler = self._engine.engine.scheduler
        if ane_prefill_sequence_length:
            from ..patches.qwen35_ane_prefill import (
                configure_qwen35_ane_prefill_scheduler,
            )

            configure_qwen35_ane_prefill_scheduler(
                scheduler,
                ane_prefill_sequence_length,
            )
        self._wire_scheduler_offload_and_tq(scheduler, offload_rest)
        scheduler.refresh_ssd_layer_signature()

        draft_path = specprefill_draft(self._model_settings)
        if draft_path:
            await loop.run_in_executor(
                get_mlx_executor(), attach_specprefill_draft, self, draft_path
            )

        self._loaded = True
        logger.info(f"BatchedEngine loaded: {self._model_name}")

    def _dflash_host(self) -> Any:
        return getattr(self._model, "language_model", self._model)

    def prepare_dflash_target(self) -> Any:
        """Return the model a DFlash drafter binds to, ready for captures.

        Plain-attention models without speculative rollback (Qwen3, Laguna)
        gain layer captures and rollback here, before the drafter binds.
        """
        if not hasattr(self._dflash_host(), "rollback_speculative_cache"):
            drafter_target.apply(self._dflash_host())
        return self._model

    def set_dflash_drafter(self, drafter: Any) -> None:
        """Attach a DFlash block drafter to the Lightning MTP decode path."""
        attach_drafter(self._dflash_host(), drafter)
        self._dflash_drafter = drafter
        logger.info(
            "DFlash drafter attached to engine: %s (kind=%s, block=%d, layers=%s)",
            self._model_name,
            drafter.kind,
            drafter.block_size,
            drafter.target_layer_ids,
        )

    @property
    def dflash_drafter(self) -> Any | None:
        return self._dflash_drafter

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        cancelled = False
        if self._engine:
            await self._engine.stop()
            if hasattr(self._engine, "engine") and self._engine.engine is not None:
                try:
                    cancelled = await _close_engine_core(self._engine.engine)
                except Exception as e:
                    logger.warning(f"Error closing engine: {e}")

        # ANE procedure banks retain native mapped weights and IOSurfaces on
        # the model modules. Release them after the engine has stopped, but
        # before dropping the wrapper's model reference, so unload does not
        # depend on a later GC pass to reclaim the ANE allocation.
        self._release_ane_on_stop(self._model)
        if self._dflash_drafter is not None and self._model is not None:
            detach_drafter(self._dflash_host())
        _clear_teardown_references(
            self,
            none_attrs=(
                "_engine",
                "_model",
                "_tokenizer",
                "_prefix_tokens",
                "_grammar_compiler",
                "_dflash_drafter",
                "specprefill_draft_path",
                "specprefill_failed_draft",
            ),
            false_attrs=("_grammar_compiler_init_attempted",),
        )
        self._loaded = False
        logger.info("BatchedEngine stopped")
        if cancelled:
            raise asyncio.CancelledError

    def _prepare_template_kwargs_hook(
        self,
        template_kwargs: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict] | None,
        is_partial: bool,
    ) -> None:
        if self.model_type == "k2_horizon":
            from ..patches.k2_horizon import validate_chat_template_kwargs
            from ..patches.k2_horizon.tool_grammar import validate_tool_prefix

            validate_chat_template_kwargs(template_kwargs)
            if tools and self.grammar_compiler is not None:
                validate_tool_prefix(messages, tools, is_partial)

    def count_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> int:
        """Count prompt tokens for chat messages after applying chat template."""
        _, token_ids = self.prepare_chat_prompt(
            messages, tools, chat_template_kwargs, is_partial
        )
        return len(token_ids)

    async def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        if not self._loaded:
            await self.start()
        _, token_ids = self.prepare_chat_prompt(
            messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
            add_special_tokens=add_special_tokens,
        )
        return token_ids

    def prepare_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> tuple[str, list[int]]:
        """Render and tokenize a chat prompt for reuse within one request."""
        messages = self._preprocess_messages(messages)
        template_tools = convert_tools_for_template(tools) if tools else None
        prompt = self._apply_chat_template(
            messages,
            template_tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
        )
        if add_special_tokens is None:
            return prompt, encode_prompt(
                self._tokenizer, getattr(self, "_prefix_tokens", None), prompt
            )
        return prompt, list(
            self._tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        )

    def _inject_specprefill_system_end(
        self,
        messages: list[dict[str, Any]],
        prompt: str,
        template_tools: Any,
        ct_kwargs: dict[str, Any] | None,
        kwargs: dict[str, Any],
        full_prompt_token_count: int | None = None,
    ) -> None:
        """Compute the system-prompt token boundary and add it to ``kwargs``."""
        enabled = kwargs.get("specprefill")
        if enabled is None:
            enabled = getattr(self._model_settings, "specprefill_enabled", False)
        if not enabled:
            return
        non_system = [
            m for m in messages if m.get("role") not in ("system", "developer")
        ]
        if len(non_system) < len(messages) and non_system:
            try:
                non_system_prompt = self._apply_chat_template(
                    non_system, template_tools, chat_template_kwargs=ct_kwargs
                )
                full_tokens = (
                    full_prompt_token_count
                    if full_prompt_token_count is not None
                    else len(self._tokenizer.encode(prompt))
                )
                non_system_tokens = len(self._tokenizer.encode(non_system_prompt))
                system_end = full_tokens - non_system_tokens
                if system_end > 0:
                    kwargs["specprefill_system_end"] = system_end
            except Exception as e:
                logger.debug(f"SpecPrefill: system_end calc failed: {e}")

    async def generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """Generate a complete response (non-streaming)."""
        if not self._loaded:
            await self.start()

        self._prepare_k2_tool_grammar(kwargs.get("tools"), kwargs)
        sampling_params = self._build_sampling_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            kwargs=kwargs,
        )

        specprefill_kwargs = self._pop_specprefill_kwargs(kwargs)
        tools = kwargs.pop("tools", None)

        output = await self._engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=kwargs.pop("_request_id", None),
            tools=tools,
            skip_cache_store=bool(kwargs.get("skip_cache_store", False)),
            preserve_reasoning=bool(kwargs.get("preserve_reasoning", False)),
            **specprefill_kwargs,
        )
        return self._to_generation_output(output, streaming=False)

    async def stream_generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """Stream generation token by token."""
        if not self._loaded:
            await self.start()

        self._prepare_k2_tool_grammar(kwargs.get("tools"), kwargs)
        sampling_params = self._build_sampling_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            kwargs=kwargs,
        )

        specprefill_kwargs = self._pop_specprefill_kwargs(kwargs)
        tools = kwargs.pop("tools", None)

        async with contextlib.aclosing(
            self._stream_core_outputs(
                prompt=prompt,
                sampling_params=sampling_params,
                tools=tools,
                specprefill_kwargs=specprefill_kwargs,
                kwargs=kwargs,
                log_tag="stream_generate",
            )
        ) as core_outputs:
            async for out in core_outputs:
                yield out

    def _prepare_chat_inputs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None,
        kwargs: dict[str, Any],
    ) -> str | list[int]:
        messages = self._preprocess_messages(messages)
        template_tools = convert_tools_for_template(tools) if tools else None
        ct_kwargs = kwargs.pop("chat_template_kwargs", None)
        partial = kwargs.pop("is_partial", None)
        prepared = kwargs.pop("_prepared_prompt", None)
        prompt = (
            prepared[0]
            if prepared is not None
            else self._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=ct_kwargs,
                is_partial=partial,
            )
        )
        self._inject_specprefill_system_end(
            messages,
            prompt,
            template_tools,
            ct_kwargs,
            kwargs,
            full_prompt_token_count=len(prepared[1]) if prepared is not None else None,
        )
        self._populate_chat_prompt_metadata(
            messages, template_tools, ct_kwargs, partial, kwargs
        )
        return prepared[1] if prepared is not None else prompt

    async def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """Chat completion (non-streaming)."""
        if not self._loaded:
            await self.start()

        prompt_or_ids = self._prepare_chat_inputs(messages, tools, kwargs)
        return await self.generate(
            prompt=prompt_or_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            **kwargs,
        )

    async def preflight_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> None:
        """Early prefill memory check for chat completions."""
        if not self._loaded:
            await self.start()
        self._prepare_k2_tool_grammar(tools, kwargs)
        prepared = kwargs.get("_prepared_prompt")
        if prepared is not None:
            num_tokens = len(prepared[1])
        else:
            messages = self._preprocess_messages(messages)
            template_tools = convert_tools_for_template(tools) if tools else None
            prompt = self._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=kwargs.get("chat_template_kwargs"),
                is_partial=kwargs.get("is_partial"),
            )
            try:
                num_tokens = len(self._tokenizer.encode(prompt))
            except Exception as e:
                logger.warning(
                    "BatchedEngine.preflight_chat: tokenizer.encode raised %s; "
                    "skipping prefill memory check, real chat path will surface "
                    "the error",
                    type(e).__name__,
                )
                return
        scheduler = getattr(getattr(self._engine, "engine", None), "scheduler", None)
        if scheduler is None:
            _warn_scheduler_unreachable_once(self, "preflight_chat")
            return
        await self._preflight_or_raise_with_eviction(
            scheduler, num_prompt_tokens=num_tokens, request_id=request_id
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """Stream chat completion token by token."""
        if not self._loaded:
            await self.start()

        prompt_or_ids = self._prepare_chat_inputs(messages, tools, kwargs)
        async for output in self.stream_generate(
            prompt=prompt_or_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            **kwargs,
        ):
            yield output

    def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        stats = {
            "engine_type": "batched",
            "model_name": self._model_name,
            "loaded": self._loaded,
            "stream_interval": self._stream_interval,
        }
        if self._engine:
            stats.update(self._engine.get_stats())
        return stats
