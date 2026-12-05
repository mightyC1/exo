import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import mlx.core as mx
from mlx_lm.generate import GenerationBatch, PromptProcessingBatch, generation_stream

_PRECOMPUTE_TOP_K = 20


_CACHE_DRAIN_DEFAULT_AUTO = "auto"


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _is_glm52_indexshare_model(model) -> bool:
    inner = getattr(model, "model", model)
    return bool(getattr(inner, "_exo_glm52_indexshare_enabled", False))


_GRAPH_CHAIN_CACHE_MODELS = ("deepseekv4",)


def _is_graph_chain_cache_model(model) -> bool:
    """Models whose caches chain un-detached per-step graphs (mlx-lm #1332).

    DeepSeek-V4 pooling/indexer caches rebuild state via ``mx.concatenate``
    every decode step; the cache holds the graph head, so each prior step's
    intermediate array stays resident. Without periodically materializing the
    cache state the Metal live-buffer cap (499000) is exhausted after a few
    thousand tokens (~1 buffer per cache per step) and the runner dies inside
    a jaccl collective, wedging RDMA on the peers.
    """
    inner = getattr(model, "model", model)
    return type(inner).__name__.lower().startswith(_GRAPH_CHAIN_CACHE_MODELS)


def _auto_drain_every(model) -> int:
    if _is_glm52_indexshare_model(model):
        return 1
    if _is_graph_chain_cache_model(model):
        raw = os.environ.get("EXO_CACHE_DRAIN_AUTO_EVERY", "1")
        try:
            return max(1, int(raw.strip()))
        except (ValueError, AttributeError):
            return 1
    return 0


def _cache_drain_every(batch: GenerationBatch) -> int:
    """How often to force-materialize prompt cache state during decode.

    ``EXO_CACHE_DRAIN_EVERY=auto`` drains every step only for GLM-5.2
    IndexShare, where the sparse/shared-indexer path can otherwise leave a
    large lazy graph alive across decode iterations. Other models default to 0
    to avoid a silent global throughput regression.
    """

    raw = os.environ.get("EXO_CACHE_DRAIN_EVERY", _CACHE_DRAIN_DEFAULT_AUTO)
    raw = raw.strip().lower()
    if raw in {"", "auto"}:
        return _auto_drain_every(getattr(batch, "model", None))
    if raw in {"off", "false", "no", "n"}:
        return 0
    if raw in {"on", "true", "yes", "y"}:
        return 1
    try:
        return max(0, int(raw))
    except ValueError:
        return _auto_drain_every(getattr(batch, "model", None))


def _drain_prompt_cache_if_needed(batch: GenerationBatch) -> None:
    drain_every = _cache_drain_every(batch)
    if drain_every <= 0:
        return

    count = int(getattr(batch, "_exo_cache_drain_count", 0)) + 1
    batch._exo_cache_drain_count = count  # pyright: ignore[reportAttributeAccessIssue]
    if count % drain_every != 0:
        return

    try:
        states = [cache.state for cache in batch.prompt_cache]
        if _bool_env("EXO_CACHE_DRAIN_ASYNC", False):
            mx.async_eval(states)
        else:
            mx.eval(states)
    except Exception as exc:  # noqa: BLE001 - cache drain is a stability aid only
        if _bool_env("EXO_CACHE_DRAIN_WARN", False):
            try:
                from exo.worker.runner.bootstrap import logger

                logger.warning(f"[EXO][MLX] prompt cache drain failed: {exc!r}")
            except Exception:
                pass




@dataclass
class BatchTopKLogprobs:
    uids: list[int] = field(default_factory=list)
    indices: mx.array | None = None
    values: mx.array | None = None
    selected: mx.array | None = None
    _uid_to_row: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._uid_to_row = {uid: i for i, uid in enumerate(self.uids)}

    def for_uid(self, uid: int) -> tuple[list[int], list[float], float] | None:
        if self.indices is None or self.values is None or self.selected is None:
            return None
        row = self._uid_to_row.get(uid)
        if row is None:
            return None
        return (
            cast(list[int], self.indices[row].tolist()),
            cast(list[float], self.values[row].tolist()),
            float(self.selected[row].item()),
        )


@dataclass
class _TopKBuffer:
    needs_topk: bool = False
    pending: BatchTopKLogprobs = field(default_factory=BatchTopKLogprobs)
    ready: BatchTopKLogprobs = field(default_factory=BatchTopKLogprobs)


def _get_buffer(batch: GenerationBatch) -> _TopKBuffer:
    buf = getattr(batch, "_topk_buffer", None)
    if buf is None:
        buf = _TopKBuffer()
        batch._topk_buffer = buf  # pyright: ignore[reportAttributeAccessIssue]
    return buf


def set_needs_topk(batch: GenerationBatch, needed: bool) -> None:
    _get_buffer(batch).needs_topk = needed


def take_ready_topk(batch: GenerationBatch) -> BatchTopKLogprobs:
    return _get_buffer(batch).ready


def _advance_chain_arrays(prompt_cache) -> list:
    """Lazy per-step chains that nothing else evaluates.

    In batch mode the generator sets ``lengths``/``left_padding`` mx-arrays on
    every ArraysCache, and linear-attention models call ``cache.advance(N)``
    per layer per token. ``advance`` rebuilds both arrays lazily
    (``self.lengths -= N``), the chains are excluded from ``cache.state`` (so
    the periodic drain never touches them) and, on some models, from the token
    graph as well — retaining ~1 live Metal buffer per linear layer per token
    until the generation's cache dies. Evaluating them with the step keeps
    every chain at length <= 1. Standalone mlx_lm has both set to None, which
    is why the leak never reproduces outside the batch path.
    """
    out = []
    stack = list(prompt_cache or ())
    while stack:
        c = stack.pop()
        for attr in ("lengths", "left_padding"):
            v = getattr(c, attr, None)
            if v is not None:
                out.append(v)
        sub = getattr(c, "caches", None)
        if sub:
            stack.extend(sub)
    return out


def _patched_step(self: GenerationBatch) -> tuple[list[int], list[mx.array]]:
    self._current_tokens = self._next_tokens
    self._current_logprobs = self._next_logprobs
    inputs = self._current_tokens
    assert inputs is not None, "_step requires initialized _next_tokens"

    buf = _get_buffer(self)
    buf.ready = buf.pending
    buf.pending = BatchTopKLogprobs()

    logits = self.model(inputs[:, None], cache=self.prompt_cache)
    logits = logits[:, -1, :]

    if self.logits_processors is not None and any(self.logits_processors):
        processed_logits: list[mx.array] = []
        for e in range(len(self.uids)):
            sample_logits = logits[e : e + 1]
            for processor in self.logits_processors[e]:
                sample_logits = processor(mx.array(self.tokens[e]), sample_logits)
            processed_logits.append(sample_logits)
        logits = mx.concatenate(processed_logits, axis=0)

    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    if self.samplers is not None and any(self.samplers):
        all_samples: list[mx.array] = []
        for e in range(len(self.uids)):
            sample_sampler = self.samplers[e] or self.fallback_sampler
            all_samples.append(sample_sampler(logprobs[e : e + 1]))
        sampled = mx.concatenate(all_samples, axis=0)
    else:
        sampled = self.fallback_sampler(logprobs)

    self._next_tokens = sampled
    self._next_logprobs = logprobs

    if buf.needs_topk:
        batch_size = len(self.uids)
        k = min(_PRECOMPUTE_TOP_K, logprobs.shape[1])
        pending_indices = mx.argpartition(-logprobs, k, axis=1)[:, :k]
        pending_values = mx.take_along_axis(logprobs, pending_indices, axis=1)
        sort_order = mx.argsort(-pending_values, axis=1)
        pending_indices = mx.take_along_axis(pending_indices, sort_order, axis=1)
        pending_values = mx.take_along_axis(pending_values, sort_order, axis=1)
        pending_selected = logprobs[mx.arange(batch_size), sampled]
        buf.pending = BatchTopKLogprobs(
            uids=list(self.uids),
            indices=pending_indices,
            values=pending_values,
            selected=pending_selected,
        )
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            pending_indices,
            pending_values,
            pending_selected,
            *_advance_chain_arrays(self.prompt_cache),
        )
    else:
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            *_advance_chain_arrays(self.prompt_cache),
        )

    current_lp = self._current_logprobs
    if isinstance(current_lp, mx.array):
        mx.eval(inputs, current_lp)
    elif current_lp:
        mx.eval(inputs, *current_lp)
    else:
        mx.eval(inputs)

    # [EXO graph-bound fix] force-materialize the whole KV cache periodically so
    # the lazy compute graph cannot accumulate across decode steps. By default
    # this is enabled every step only for GLM-5.2 IndexShare, and disabled for
    # other models to avoid an implicit global throughput regression.
    _drain_prompt_cache_if_needed(self)

    token_list = cast(list[int], inputs.tolist())
    for sti, ti in zip(self.tokens, token_list, strict=True):
        sti.append(ti)

    if isinstance(current_lp, mx.array):
        current_lp = list(current_lp)
    return token_list, current_lp


_original_prompt = cast(
    Callable[[PromptProcessingBatch, list[list[int]]], None],
    PromptProcessingBatch.prompt,
)


def _prompt_after_decode_step(
    self: PromptProcessingBatch, tokens: list[list[int]]
) -> None:
    """BatchGenerator._next async-evaluates the batch's next decode step and then
    processes new prompts. Wait for that step first. With MLX_METAL_FAST_SYNCH, a
    tensor-parallel prompt eval started while the step's collectives are still
    running can deadlock: its GPU work spins waiting for the communication stream,
    which is still waiting for the step's GPU work. Port of exo-explore/exo#2393."""
    if tokens:
        mx.synchronize(generation_stream)
    _original_prompt(self, tokens)


def apply_batch_gen_patch() -> None:
    GenerationBatch._step = _patched_step
    PromptProcessingBatch.prompt = _prompt_after_decode_step
