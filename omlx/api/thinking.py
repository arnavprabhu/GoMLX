# SPDX-License-Identifier: Apache-2.0
"""
Thinking/reasoning content parser for separating <think>...</think> blocks.

Provides both streaming (ThinkingParser) and non-streaming (extract_thinking)
interfaces for separating reasoning content from regular response content.

Used by reasoning models like DeepSeek R1, Qwen3/3.5, MiniMax that wrap
their chain-of-thought reasoning in <think>...</think> tags.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..model_settings import (
    ModelSettings,
    forced_ct_keys,
    merge_chat_template_request_kwargs,
)
from ..utils.tokenizer import is_gemma4_model, is_qwen3_model

# Tags used for thinking blocks
_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_OPEN_LEN = len(_OPEN_TAG)  # 7
_CLOSE_LEN = len(_CLOSE_TAG)  # 8
_MINIMAX_OPEN_TAG = "<mm:think>"
_MINIMAX_CLOSE_TAG = "</mm:think>"
_HY3_OPEN_TAG = "<think:opensource>"
_HY3_CLOSE_TAG = "</think:opensource>"
_OPEN_TAGS = (_OPEN_TAG, _MINIMAX_OPEN_TAG, _HY3_OPEN_TAG)
_CLOSE_TAGS = (_CLOSE_TAG, _MINIMAX_CLOSE_TAG, _HY3_CLOSE_TAG)
_ALL_TAGS = _OPEN_TAGS + _CLOSE_TAGS
_MAX_TAG_LEN = max(len(tag) for tag in _ALL_TAGS)


def normalize_think_tags(text: str) -> str:
    return (
        text.replace(_MINIMAX_OPEN_TAG, _OPEN_TAG)
        .replace(_MINIMAX_CLOSE_TAG, _CLOSE_TAG)
        .replace(_HY3_OPEN_TAG, _OPEN_TAG)
        .replace(_HY3_CLOSE_TAG, _CLOSE_TAG)
    )


# Regex for non-streaming extraction (complete text)
_THINKING_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)
# Handle case where <think> is missing but </think> is present
_THINKING_TAIL_PATTERN = re.compile(r"^(.*?)</think>", re.DOTALL)


def _safe_tokenizer_attr(tokenizer, attr: str, default=None):
    if tokenizer is None:
        return default
    try:
        return getattr(tokenizer, attr, default)
    except (AttributeError, TypeError, ValueError):
        return default


def _single_token_id(value) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _convert_token_to_id(tokenizer, token: str) -> int | None:
    convert = _safe_tokenizer_attr(tokenizer, "convert_tokens_to_ids")
    if not callable(convert):
        return None
    try:
        token_id = convert(token)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if token_id == _safe_tokenizer_attr(tokenizer, "unk_token_id"):
        return None
    return _single_token_id(token_id)


def _encode_prompt_ids(tokenizer, prompt: str) -> list[int] | None:
    encode = _safe_tokenizer_attr(tokenizer, "encode")
    if not callable(encode):
        return None
    try:
        return list(encode(prompt, add_special_tokens=False))
    except TypeError:
        try:
            return list(encode(prompt))
        except Exception:
            return None
    except Exception:
        return None


def _think_end_token_ids(tokenizer) -> list[int] | None:
    think_end_id = _single_token_id(_safe_tokenizer_attr(tokenizer, "think_end_id"))
    if think_end_id is not None:
        return [think_end_id]

    think_end_tag = _safe_tokenizer_attr(tokenizer, "think_end", _CLOSE_TAG)
    encoded = _encode_prompt_ids(tokenizer, think_end_tag or _CLOSE_TAG)
    if encoded:
        return encoded

    token_id = _convert_token_to_id(tokenizer, _CLOSE_TAG)
    if token_id is not None:
        return [token_id]
    return None


_TURN_START_TAGS = (
    "<|im_start|>",
    "<|start_header_id|>",
    "<start_of_turn>",
    "<｜Assistant｜>",
    "[/INST]",
    "[/TOOL_RESULTS]",
    "[/SYSTEM_PROMPT]",
)


def final_turn_start(tokenizer, prompt_token_ids: Sequence[int]) -> int | None:
    """Return the index of the last chat turn marker, or None."""
    markers = {
        token_id
        for token_id in (
            _convert_token_to_id(tokenizer, tag) for tag in _TURN_START_TAGS
        )
        if token_id is not None
    }
    if not markers:
        return None
    for index in range(len(prompt_token_ids) - 1, -1, -1):
        if prompt_token_ids[index] in markers:
            return index
    return None


def leading_thinking_only(tokenizer) -> bool:
    """Whether the model only thinks in one block at the start of its output.

    MiniMax M3 wraps the reasoning of a turn in one ``<mm:think>`` block
    before the response and starts a new turn to think again, so a think tag
    later in the output is text the model wrote (code that handles such tags,
    for example), not a reasoning boundary. Qwen3, Qwen4, and Gemma 4 chat
    templates put the reasoning of a turn in one leading block the same way.
    """
    if _safe_tokenizer_attr(tokenizer, "think_start") == _MINIMAX_OPEN_TAG:
        return True
    name = _safe_tokenizer_attr(tokenizer, "name_or_path")
    return isinstance(name, str) and (
        is_qwen3_model(name) or "qwen4" in name.lower() or is_gemma4_model(name)
    )


def prompt_opens_thinking(
    tokenizer,
    prompt: str,
    prompt_token_ids: Sequence[int] | None = None,
) -> tuple[bool, str]:
    """Return whether a raw prompt would make the engine prepend ``<think>``.

    Presentation-layer stripping must mirror the engine/scheduler decision, not
    just the raw text suffix. Some prompts can contain a literal ``<think>``
    without tokenizing to the model's think-start id, and templates can leave
    the think-start token in the final token tail without the raw string ending
    in the visible tag. When the caller already has prompt ids from the same
    tokenizer path as the scheduler, those ids are authoritative.
    """
    think_tag = _safe_tokenizer_attr(tokenizer, "think_start", _OPEN_TAG) or _OPEN_TAG
    if tokenizer is None:
        return prompt.rstrip().endswith(think_tag), think_tag

    think_start_id = _single_token_id(_safe_tokenizer_attr(tokenizer, "think_start_id"))
    if think_start_id is None:
        think_start_id = _convert_token_to_id(tokenizer, think_tag)
    if think_start_id is None:
        return False, think_tag

    prompt_ids: Sequence[int] | None = (
        _encode_prompt_ids(tokenizer, prompt)
        if prompt_token_ids is None
        else prompt_token_ids
    )
    if not prompt_ids or not think_start_id:
        return False, think_tag

    turn_start = final_turn_start(tokenizer, prompt_ids)
    last_tokens = list(
        prompt_ids[turn_start:] if turn_start is not None else prompt_ids[-3:]
    )
    if think_start_id not in last_tokens:
        return False, think_tag

    last_idx = len(last_tokens) - 1 - last_tokens[::-1].index(think_start_id)
    after_start = last_tokens[last_idx + 1 :]

    if after_start:
        think_end_ids = _think_end_token_ids(tokenizer)
        if think_end_ids and think_end_ids[0] in after_start:
            return False, think_tag

    return True, think_tag


def extract_thinking(
    text: str,
    *,
    truncated: bool = False,
    start_in_thinking: bool = False,
    leading_only: bool = False,
) -> Tuple[str, str]:
    """Extract thinking and content from complete text.

    Handles:
    - Normal: ``<think>reasoning</think>answer`` → ``("reasoning", "answer")``
    - No thinking: ``just answer`` → ``("", "just answer")``
    - Partial (no open tag): ``reasoning</think>answer`` → ``("reasoning", "answer")``
    - Empty think: ``<think></think>answer`` → ``("", "answer")``
    - Think only: ``<think>reasoning</think>`` → ``("reasoning", "")``
    - Malformed (open with no close): ``<think>everything…`` →
      ``("", "everything…")`` — recovery for V4-style models that
      occasionally skip the ``</think>`` boundary token. Without this
      fallback the entire body would be classified as thinking and the
      visible answer would be empty.

    With ``truncated=True``, unfinished thinking stays in the thinking channel,
    including a block the prompt opened (``start_in_thinking``).

    With ``start_in_thinking=True`` the prompt already opened the thinking
    block, so text before the first tag is thinking, exactly as
    ``ThinkingParser(start_in_thinking=True)`` treats a stream. Decoded
    engine text normally carries no opener in that case, because the
    scheduler prepends its synthetic ``<think>`` to the first streamed chunk
    rather than to the completion text; an opener that is present is kept
    and not duplicated.

    Other tag-free text is always classified as content. Mirrors
    ``ThinkingParser.finish()`` recovery semantics (`_content_emitted`
    fallback): when the model emits no thinking markers, surface the body
    as the answer so the response is never empty.

    With ``leading_only=True`` (see ``leading_thinking_only``) only a block at
    the start of ``text`` is thinking, up to its first close tag; every later
    tag is content.

    Args:
        text: Complete model output text.
        truncated: Keep unfinished thinking in its channel on length termination.
        start_in_thinking: The prompt opened a think block before ``text``.
        leading_only: Only a block at the start of ``text`` is thinking.

    Returns:
        Tuple of (thinking_content, regular_content).
    """
    if not text:
        return ("", "")

    text = normalize_think_tags(text)

    if start_in_thinking and not text.lstrip().startswith(_OPEN_TAG):
        text = _OPEN_TAG + text

    if leading_only:
        return _extract_leading_thinking(text, truncated, start_in_thinking)

    thinking_parts = []
    remaining = text

    # Extract all <think>...</think> blocks
    while True:
        match = _THINKING_PATTERN.search(remaining)
        if not match:
            break
        thinking_parts.append(match.group(1))
        remaining = remaining[: match.start()] + remaining[match.end() :]

    if (truncated or thinking_parts) and _OPEN_TAG in remaining:
        before, after = remaining.split(_OPEN_TAG, 1)
        thinking_parts.append(after.replace(_OPEN_TAG, ""))
        remaining = before

    if thinking_parts:
        thinking = "\n".join(thinking_parts).strip()
        return (thinking, remaining.strip())

    # Handle partial: content before </think> without <think> tag
    if "</think>" in text and "<think>" not in text:
        match = _THINKING_TAIL_PATTERN.match(text)
        if match:
            thinking = match.group(1).strip()
            remaining = text[match.end() :].strip()
            return (thinking, remaining)

    # Malformed: <think> opened but never closed. Drop the open tag and
    # treat the remainder as content so the answer body is not empty.
    if "<think>" in text and "</think>" not in text:
        idx = text.index("<think>")
        before = text[:idx]
        after = text[idx + _OPEN_LEN :]
        return ("", (before + after).strip())

    return ("", text)


def _extract_leading_thinking(
    text: str, truncated: bool, start_in_thinking: bool
) -> Tuple[str, str]:
    body = text.lstrip()
    if body.startswith(_OPEN_TAG):
        body = body[_OPEN_LEN:]
    elif body.startswith(_CLOSE_TAG):
        # The model skipped thinking and wrote only the close tag, which
        # ThinkingParser drops before the answer too.
        return ("", body[_CLOSE_LEN:].strip())
    elif not start_in_thinking:
        return ("", text)
    end = body.find(_CLOSE_TAG)
    if end < 0:
        # Unclosed: thinking when cut off by the length limit, otherwise the
        # same recovery as extract_thinking (the body is the answer).
        return (body.strip(), "") if truncated else ("", body.strip())
    return (body[:end].strip(), body[end + _CLOSE_LEN :].strip())


class ThinkingParser:
    """Stateful streaming parser for separating <think>...</think> from content.

    Handles streaming chunks where tags may span multiple chunks.
    Returns (thinking_delta, content_delta) tuples for each feed() call.

    Example::

        parser = ThinkingParser()

        # Chunk 1: "<think>Let me"
        t, c = parser.feed("<think>Let me")
        # t = "Let me", c = ""

        # Chunk 2: " think</think>Answer"
        t, c = parser.feed(" think</think>Answer")
        # t = " think", c = "Answer"

        # Flush remaining
        t, c = parser.finish()
    """

    def __init__(self, start_in_thinking: bool = False, leading_only: bool = False):
        self._in_thinking: bool = start_in_thinking
        self._buffer: str = ""  # Buffer for potential partial tags
        # Leading-only (see ``leading_thinking_only``): tags count until the
        # leading block closes or the answer starts, then all text is content.
        self._leading_only = leading_only
        self._tags_done = False
        self._text_seen = False
        # Recovery state for malformed thinking: when the prompt prepends
        # ``<think>`` and the model never emits ``</think>`` before EOS,
        # everything we streamed went out as thinking. The streamed events
        # cannot be retracted, so finish() emits the accumulated thinking
        # text once more as content — the client will show both panels but
        # the answer body is no longer empty.
        self._close_seen: bool = False
        self._thinking_accumulated: List[str] = []
        self._content_emitted: bool = False

    def feed(self, text: str) -> Tuple[str, str]:
        """Feed a text chunk, return (thinking_delta, content_delta).

        Args:
            text: New text chunk from model output.

        Returns:
            Tuple of (thinking_text, content_text) extracted from this chunk.
        """
        if not text:
            return ("", "")

        if self._tags_done:
            if not self._content_emitted and not text.isspace():
                self._content_emitted = True
            return ("", text)

        if not self._buffer and "<" not in text:
            if not self._text_seen and not text.isspace():
                self._text_seen = True
            if self._in_thinking:
                self._thinking_accumulated.append(text)
                return (text, "")
            if self._leading_only and self._text_seen:
                self._tags_done = True
            if not self._content_emitted and not text.isspace():
                self._content_emitted = True
            return ("", text)

        # Prepend any buffered partial tag content
        text = self._buffer + text
        self._buffer = ""

        thinking_out = []
        content_out = []

        i = 0
        while i < len(text):
            if self._tags_done:
                content_out.append(text[i:])
                break
            if text[i] == "<":
                # Check if this could be a tag start
                remaining = text[i:]

                # Leading-only output opens its block only before any text,
                # which also takes the scheduler's prefix of a prompt-opened block.
                can_open = not self._leading_only or not self._text_seen
                matched_open = next(
                    (
                        tag
                        for tag in _OPEN_TAGS
                        if can_open and remaining.startswith(tag)
                    ),
                    None,
                )
                if matched_open is not None:
                    self._in_thinking = True
                    i += len(matched_open)
                    continue

                matched_close = next(
                    (tag for tag in _CLOSE_TAGS if remaining.startswith(tag)),
                    None,
                )
                if matched_close is not None:
                    self._close_thinking()
                    i += len(matched_close)
                    continue

                # Check if it could be a partial tag (not enough chars yet)
                if self._could_be_tag(remaining):
                    # Buffer the rest and wait for more data
                    self._buffer = remaining
                    break

                # Not a tag, emit the '<' as regular content
                self._text_seen = True
                if self._in_thinking:
                    thinking_out.append("<")
                else:
                    content_out.append("<")
                    if self._leading_only:
                        self._tags_done = True
                i += 1
            else:
                next_lt = text.find("<", i)
                if next_lt == -1:
                    segment = text[i:]
                    i = len(text)
                else:
                    segment = text[i:next_lt]
                    i = next_lt
                if not self._text_seen and not segment.isspace():
                    self._text_seen = True
                if self._in_thinking:
                    thinking_out.append(segment)
                else:
                    content_out.append(segment)
                    if self._leading_only and self._text_seen:
                        self._tags_done = True

        thinking_delta = "".join(thinking_out)
        content_delta = "".join(content_out)
        if thinking_delta:
            self._thinking_accumulated.append(thinking_delta)
        if content_delta and not self._content_emitted and not content_delta.isspace():
            self._content_emitted = True
        return (thinking_delta, content_delta)

    def _close_thinking(self) -> None:
        self._in_thinking = False
        self._close_seen = True
        if self._leading_only:
            self._tags_done = True

    def finish(
        self, *, truncated: bool = False, has_tool_calls: bool = False
    ) -> Tuple[str, str]:
        """Flush any remaining buffered content.

        Should be called when the stream is complete to emit any
        buffered characters that were waiting for potential tag completion.
        Unless truncated or ended by tool calls, recover an unclosed thinking block as content when no answer was emitted.

        Returns:
            Tuple of (thinking_text, content_text) from remaining buffer
            (plus recovered content if applicable).
        """
        partial = self._buffer
        self._buffer = ""

        # Recovery: prompt opened a thinking block (or model echoed
        # ``<think>`` itself), the close tag never arrived, and nothing
        # ever streamed as content. Re-emit the accumulated thinking text
        # as content so the answer body is not empty. The thinking events
        # already streamed live cannot be retracted, so the client sees
        # the same text twice — once in the thinking panel, once as the
        # answer. UX trade-off documented in the chat template plan.
        # A tool-call turn is not empty, so its reasoning stays in thinking.
        if (
            not truncated
            and not has_tool_calls
            and self._in_thinking
            and not self._close_seen
            and not self._content_emitted
            and (self._thinking_accumulated or partial)
        ):
            recovered = "".join(self._thinking_accumulated) + partial
            self._content_emitted = True
            return ("", recovered)

        if not partial:
            return ("", "")

        # Partial tag never completed — emit it as-is in the current mode.
        if self._in_thinking:
            self._thinking_accumulated.append(partial)
            return (partial, "")
        else:
            self._content_emitted = True
            return ("", partial)

    @staticmethod
    def _could_be_tag(text: str) -> bool:
        """Check if text could be the start of a <think> or </think> tag.

        Returns True if text is a proper prefix of either tag but not
        yet a complete match.
        """
        length = len(text)
        if length >= _MAX_TAG_LEN:
            # Long enough to determine - not a partial tag
            return False

        # Check against all recognised tags
        for tag in _ALL_TAGS:
            if length < len(tag) and tag[:length] == text:
                return True

        return False


_BYTE_FALLBACK_PIECE = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+")
_BYTE_FALLBACK_BYTE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def _decoder_is_byte_level(state: dict) -> bool:
    return state["type"] == "ByteLevel" or any(
        _decoder_is_byte_level(item) for item in state.get("decoders", ())
    )


def _tokenizer_byte_decoder(tokenizer) -> dict[str, int] | None:
    from mlx_lm.tokenizer_utils import _byte_decoder

    byte_decoder = _safe_tokenizer_attr(tokenizer, "byte_decoder")
    if isinstance(byte_decoder, dict) and byte_decoder:
        return byte_decoder
    backend = _safe_tokenizer_attr(tokenizer, "backend_tokenizer")
    decoder = _safe_tokenizer_attr(backend, "decoder")
    getstate = _safe_tokenizer_attr(decoder, "__getstate__")
    try:
        state = json.loads(getstate())
    except Exception:
        return None
    return _byte_decoder() if _decoder_is_byte_level(state) else None


class BudgetTokenPieces:
    """Token id -> piece lookup for the thinking budget's UTF-8 wait.

    Returns raw ``bytes`` for SentencePiece ``<0xNN>`` pieces and byte-level
    BPE pieces, and text for everything else, added tokens included.
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._byte_decoder = _tokenizer_byte_decoder(tokenizer)
        added = _safe_tokenizer_attr(tokenizer, "added_tokens_decoder")
        self._added_ids = frozenset(added) if isinstance(added, dict) else frozenset()

    def _piece_to_bytes(self, token: str, token_id: int) -> bytes | None:
        if _BYTE_FALLBACK_PIECE.fullmatch(token) is not None:
            return bytes(
                int(match.group(1), 16) for match in _BYTE_FALLBACK_BYTE.finditer(token)
            )
        if self._byte_decoder and token and token_id not in self._added_ids:
            try:
                return bytes(self._byte_decoder[char] for char in token)
            except (KeyError, TypeError, ValueError):
                pass
        return None

    def __call__(self, token_id: int) -> str | bytes | None:
        try:
            token = self._tokenizer.convert_ids_to_tokens(token_id)
            if isinstance(token, bytes):
                return token
            if isinstance(token, str):
                byte_piece = self._piece_to_bytes(token, token_id)
                return byte_piece if byte_piece is not None else token
        except (AttributeError, KeyError, TypeError, ValueError):
            pass

        try:
            decoded = self._tokenizer.decode([token_id], skip_special_tokens=False)
            return decoded if isinstance(decoded, (str, bytes)) else None
        except TypeError:
            try:
                decoded = self._tokenizer.decode([token_id])
                return decoded if isinstance(decoded, (str, bytes)) else None
            except Exception:
                return None
        except Exception:
            return None


class ThinkingBudgetProcessor:
    """Logits processor that enforces a thinking token budget.

    Counts tokens generated while in thinking mode.  When the budget is
    exceeded, forces the close-think token(s) one at a time, then becomes
    a no-op for the rest of generation.

    Handles both single-token and multi-token close-think sequences, and
    supports alternative think markers (e.g. ``<longcat_think>``).

    Args:
        think_end_token_ids: Token ID(s) for the close-think tag.
        budget: Maximum number of thinking tokens before forcing close.
        think_start_token_id: Token ID for the open-think tag (re-entry detection).
        start_in_thinking: False when the model, not the prompt, opens
            thinking. Counting then starts at ``think_start_token_id``.
        leading_only: True for models with a single leading thinking block
            (see :func:`leading_thinking_only`), disarming re-entry once the
            initial block closes.
    """

    def __init__(
        self,
        think_end_token_ids: List[int],
        budget: int,
        think_start_token_id: Optional[int] = None,
        leading_token_ids: Optional[List[int]] = None,
        trailing_token_ids: Optional[List[int]] = None,
        token_to_piece: Optional[Callable[[int], str | bytes | None]] = None,
        start_in_thinking: bool = True,
        think_start_token_ids: Optional[List[int]] = None,
        leading_only: bool = False,
    ):
        self._think_end_ids = list(think_end_token_ids)
        self._leading_len = len(leading_token_ids) if leading_token_ids else 0
        # Full force sequence: \n + </think> + \n\n (matches training pattern)
        self._force_sequence = (
            (leading_token_ids or [])
            + list(think_end_token_ids)
            + (trailing_token_ids or [])
        )
        self._budget = budget
        if think_start_token_ids:
            self._think_start_ids: List[int] = list(think_start_token_ids)
        elif think_start_token_id is not None:
            self._think_start_ids = [think_start_token_id]
        else:
            self._think_start_ids = []
        self._think_start_id = (
            self._think_start_ids[0]
            if len(self._think_start_ids) == 1
            else think_start_token_id
        )
        self._token_to_piece = token_to_piece
        self._leading_only: bool = leading_only

        # State
        self._thinking_tokens: int = 0
        self._in_thinking: bool = start_in_thinking
        self._forcing: bool = False
        self._waiting_utf8: bool = False
        self._force_idx: int = 0
        self._done: bool = False
        self._first_call: bool = True
        # Sliding window for multi-token end detection
        self._recent_tokens: List[int] = []
        # Sliding window for multi-token start detection
        self._recent_start_tokens: List[int] = []
        self._last_token_utf8_complete: bool = True
        self._pending_utf8: bytes = b""

    def __call__(self, tokens, logits):
        """mlx-lm logits processor: (tokens, logits) -> logits."""
        if (self._done or not self._in_thinking) and not self._think_start_ids:
            self._accepted_up_to = len(tokens)
            return logits

        import mlx.core as mx

        # In new mlx-lm API, tokens is the full history list.
        # Accept each genuinely generated token exactly once (see grammar.py).
        n = len(tokens)
        is_new_position = n > getattr(self, "_accepted_up_to", -1)
        if not hasattr(self, "_accepted_up_to"):
            self._accepted_up_to = n  # skip prompt tokens
        elif n > self._accepted_up_to:
            if self._done and not self._can_reenter_after_done():
                self._accepted_up_to = n
                return logits
            for i in range(self._accepted_up_to, n):
                self._update_state(int(tokens[i]))
            self._accepted_up_to = n

        # If state changed by _update_state, handle immediately
        if self._done:
            return logits

        if self._forcing:
            return self._force_next_token(logits, mx)

        if self._waiting_utf8:
            return logits

        # Resuming a dropped decode step repeats the same sampling position.
        if self._in_thinking and is_new_position:
            self._thinking_tokens += 1
            if self._thinking_tokens >= self._budget:
                if self._last_token_utf8_complete:
                    self._forcing = True
                    self._force_idx = self._start_forcing_idx()
                    self._recent_tokens = []
                    return self._force_next_token(logits, mx)
                self._waiting_utf8 = True

        return logits

    def _matched_end_prefix_len(self) -> int:
        """Longest suffix of _recent_tokens matching a proper prefix of _think_end_ids."""
        end_len = len(self._think_end_ids)
        if end_len <= 1 or not self._recent_tokens:
            return 0
        max_k = min(len(self._recent_tokens), end_len - 1)
        for k in range(max_k, 0, -1):
            if self._recent_tokens[-k:] == self._think_end_ids[:k]:
                return k
        return 0

    def _start_forcing_idx(self) -> int:
        """Initial _force_idx, skipping any already-emitted close-tag prefix."""
        matched = self._matched_end_prefix_len()
        if matched > 0:
            return self._leading_len + matched
        return 0

    def _matches_think_start(self, token_id: int) -> bool:
        if not self._think_start_ids:
            return False
        if len(self._think_start_ids) == 1:
            return token_id == self._think_start_ids[0]
        self._recent_start_tokens.append(token_id)
        if len(self._recent_start_tokens) > len(self._think_start_ids):
            self._recent_start_tokens.pop(0)
        return self._recent_start_tokens == self._think_start_ids

    def _can_reenter_after_done(self) -> bool:
        return not self._leading_only and self._budget > 0

    def _update_state(self, token_id: int) -> None:
        """Update thinking state based on the last generated token."""
        if self._done and not self._can_reenter_after_done():
            return

        self._last_token_utf8_complete = self._is_utf8_complete(token_id)

        if self._forcing:
            self._force_idx += 1
            if self._force_idx >= len(self._force_sequence):
                self._in_thinking = False
                self._forcing = False
                self._done = True
                self._recent_start_tokens = []
            return

        if not self._in_thinking:
            if self._matches_think_start(token_id):
                self._in_thinking = True
                self._done = False
                self._thinking_tokens = 0
                self._recent_tokens = []
                self._recent_start_tokens = []
            return

        # Detect natural close-think via sliding window
        if len(self._think_end_ids) == 1:
            if token_id == self._think_end_ids[0]:
                self._in_thinking = False
                self._waiting_utf8 = False
                self._done = True
                self._recent_start_tokens = []
                return
        else:
            self._recent_tokens.append(token_id)
            if len(self._recent_tokens) > len(self._think_end_ids):
                self._recent_tokens.pop(0)
            if self._recent_tokens == self._think_end_ids:
                self._in_thinking = False
                self._waiting_utf8 = False
                self._done = True
                self._recent_tokens = []
                self._recent_start_tokens = []
                return

        if self._waiting_utf8:
            if self._last_token_utf8_complete:
                self._waiting_utf8 = False
                self._forcing = True
                self._force_idx = self._start_forcing_idx()
                self._recent_tokens = []
            return

    def _is_utf8_complete(self, token_id: int) -> bool:
        """Best-effort UTF-8 boundary check for accepted token bytes."""
        if self._token_to_piece is None:
            return True
        try:
            piece = self._token_to_piece(token_id)
        except Exception:
            return True
        if piece is None:
            return True
        if isinstance(piece, str):
            self._pending_utf8 = b""
            return True
        self._pending_utf8 += piece
        try:
            self._pending_utf8.decode("utf-8")
            self._pending_utf8 = b""
            return True
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data" or exc.end == len(
                self._pending_utf8
            ):
                return False
            self._pending_utf8 = b""
            return True

    def _force_next_token(self, logits, mx):
        """Force the next token in the close-think + trailing sequence."""
        target_id = self._force_sequence[self._force_idx]
        forced = mx.full(logits.shape, float("-inf"))
        forced[..., target_id] = 0.0
        return forced

    # -- Speculative-decoding (vlm_mtp) support -----------------------------
    #
    # The vlm_mtp decode path applies this processor inside mlx-vlm's
    # speculative verify walk, where positions past the first draft
    # rejection are discarded and re-sampled on the next round.
    # ``snapshot_state()`` / ``restore_state()`` let the caller checkpoint
    # the processor after each position and rewind it when a draft suffix
    # is rejected, keeping the one-call-per-emitted-token contract intact.
    # See ``omlx/speculative/processing_sampler.py``.

    _SNAPSHOT_ATTRS = (
        "_thinking_tokens",
        "_in_thinking",
        "_forcing",
        "_waiting_utf8",
        "_force_idx",
        "_done",
        "_first_call",
        "_recent_tokens",
        "_recent_start_tokens",
        "_last_token_utf8_complete",
        "_pending_utf8",
        "_accepted_up_to",
    )

    def snapshot_state(self) -> dict:
        """Checkpoint mutable state for position-keyed rewind (vlm_mtp)."""
        state: dict = {}
        for name in self._SNAPSHOT_ATTRS:
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            if isinstance(value, list):
                value = list(value)
            state[name] = value
        return state

    def restore_state(self, state: dict) -> None:
        """Restore a checkpoint produced by :meth:`snapshot_state`."""
        for name in self._SNAPSHOT_ATTRS:
            if name in state:
                value = state[name]
                if isinstance(value, list):
                    value = list(value)
                setattr(self, name, value)
            elif name == "_accepted_up_to" and hasattr(self, name):
                # Lazily-created attr absent from the snapshot: drop it so
                # the next __call__ re-baselines from the history it sees.
                delattr(self, name)

    def inert_for(self, positions: int) -> bool:
        """Whether the next ``positions`` calls leave every logit unchanged."""
        if self._forcing or self._waiting_utf8:
            return False
        if (self._done or not self._in_thinking) and not self._think_start_ids:
            return True
        if self._done and not self._can_reenter_after_done():
            return True
        if self._done or not self._in_thinking:
            # Entering or re-entering thinking restarts the count at zero.
            return positions < self._budget
        return self._thinking_tokens + positions < self._budget


_THINKING_OFF_EFFORTS = frozenset({"none", "off", "no_think"})


def is_thinking_off_effort(value: object) -> bool:
    """Return whether a reasoning effort value explicitly disables thinking."""
    return isinstance(value, str) and value.strip().lower() in _THINKING_OFF_EFFORTS


def merge_reasoning_effort_chat_template_kwargs(
    chat_template_kwargs: dict[str, object] | None,
    reasoning_effort: object | None,
) -> dict[str, object] | None:
    """Forward an API reasoning effort without overriding explicit template kwargs.

    An explicit ``reasoning_effort`` in the template kwargs still wins.
    """
    merged = dict(chat_template_kwargs or {})
    if reasoning_effort is not None:
        merged.setdefault("reasoning_effort", reasoning_effort)
    return merged or None


@dataclass(frozen=True)
class ThinkingResolution:
    """Resolved chat-template kwargs and thinking budget for a request."""

    chat_template_kwargs: dict[str, object]
    thinking_budget: int | None


def _extract_request_effort(request: object, effort: object | None) -> object | None:
    if effort is not None:
        return effort
    req_effort: object = getattr(request, "reasoning_effort", None)
    if req_effort is not None:
        return req_effort
    reasoning: object = getattr(request, "reasoning", None)
    if isinstance(reasoning, dict):
        resp_effort: object = reasoning.get("effort")
        if resp_effort is not None:
            return resp_effort
    output_config: object = getattr(request, "output_config", None)
    out_effort: object = getattr(output_config, "effort", None)
    return out_effort


def resolve_thinking_intent_and_budget(
    request: object,
    settings: ModelSettings | None,
    *,
    effort: object | None = None,
) -> ThinkingResolution:
    """Resolve effective chat-template kwargs and thinking budget for any protocol.

    Precedence, highest to lowest:
      1. Operator locks in ``forced_ct_keys(settings)``
      2. Explicit request thinking opt-out / opt-in flags and budgets
      3. Non-forced ``ModelSettings`` defaults
    """
    forced_keys = forced_ct_keys(settings)
    raw_ct_kwargs = getattr(request, "chat_template_kwargs", None)
    req_ct_kwargs: dict[str, object] = dict(raw_ct_kwargs) if raw_ct_kwargs else {}
    explicit_req_enable = "enable_thinking" in req_ct_kwargs

    req_enable_thinking = getattr(request, "enable_thinking", None)
    if req_enable_thinking is not None and not explicit_req_enable:
        req_ct_kwargs["enable_thinking"] = req_enable_thinking
        explicit_req_enable = True

    thinking = getattr(request, "thinking", None)
    thinking_type = getattr(thinking, "type", None)

    effective_effort = _extract_request_effort(request, effort)
    if thinking_type == "disabled":
        effective_effort = None

    req_ct_kwargs = (
        merge_reasoning_effort_chat_template_kwargs(req_ct_kwargs, effective_effort)
        or {}
    )

    merged_ct_kwargs = merge_chat_template_request_kwargs(
        settings, req_ct_kwargs or None
    )

    if thinking is not None and "enable_thinking" not in forced_keys:
        if thinking_type in ("enabled", "adaptive"):
            merged_ct_kwargs["enable_thinking"] = True
            explicit_req_enable = True
        elif thinking_type == "disabled":
            merged_ct_kwargs["enable_thinking"] = False

    thinking_disabled = merged_ct_kwargs.get(
        "enable_thinking"
    ) is False or is_thinking_off_effort(merged_ct_kwargs.get("reasoning_effort"))

    if thinking_type == "disabled":
        thinking_budget = None
    else:
        req_budget = getattr(request, "thinking_budget", None)
        if req_budget is None and thinking is not None:
            req_budget = getattr(thinking, "budget_tokens", None)
        if req_budget is not None:
            thinking_budget = req_budget
        elif thinking_disabled:
            thinking_budget = None
        elif (
            settings is not None
            and settings.thinking_budget_enabled
            and settings.thinking_budget_tokens
        ):
            thinking_budget = settings.thinking_budget_tokens
        else:
            thinking_budget = None

    if thinking_budget is not None and "enable_thinking" not in forced_keys:
        if thinking_budget == 0 and not explicit_req_enable:
            merged_ct_kwargs["enable_thinking"] = False
            thinking_disabled = True
        elif (
            thinking_budget > 0
            and not thinking_disabled
            and "enable_thinking" not in merged_ct_kwargs
        ):
            merged_ct_kwargs["enable_thinking"] = True

    if thinking_disabled:
        thinking_budget = None

    if (
        thinking_disabled
        and "reasoning_effort" not in forced_keys
        and "reasoning_effort" in merged_ct_kwargs
        and not is_thinking_off_effort(merged_ct_kwargs["reasoning_effort"])
    ):
        merged_ct_kwargs.pop("reasoning_effort", None)

    return ThinkingResolution(
        chat_template_kwargs=merged_ct_kwargs,
        thinking_budget=thinking_budget,
    )


def resolve_thinking_budget(
    request: object,
    settings: ModelSettings | None,
    *,
    effort: object | None = None,
) -> int | None:
    """Resolve the effective thinking budget for a request."""
    return resolve_thinking_intent_and_budget(
        request, settings, effort=effort
    ).thinking_budget
