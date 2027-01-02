# SPDX-License-Identifier: Apache-2.0
"""Tests for grammar-constrained decoding integration.

Covers:
- GrammarConstraintProcessor (logits processor)
- _build_format_element (structured_outputs → format element)
- _patch_output_format (structural tag patching)
- _compile_grammar_for_request (end-to-end compilation)
- _compile_with_structural_tag / _compile_bare_grammar
- Scheduler grammar path (_build_sampler_and_processors)
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
import pytest

from omlx.api.grammar import (
    GRAMMAR_CACHE_LIMIT_BYTES,
    GrammarConstraintProcessor,
    create_grammar_compiler,
)
from omlx.api.openai_models import StructuredOutputOptions
from omlx.api.thinking import ThinkingBudgetProcessor
from omlx.api.utils import merge_reasoning_effort_chat_template_kwargs
from omlx.patches.k2_horizon.tool_grammar import compile_tool_grammar
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler
from omlx.server import (
    _compile_bare_grammar,
    _compile_grammar_for_request,
    _compile_with_structural_tag,
    _grammar_reasoning_parser,
    _patch_output_format,
)

try:
    import xgrammar as xgr

    HAS_XGRAMMAR = True
except ImportError:
    xgr = None
    HAS_XGRAMMAR = False

requires_xgrammar = pytest.mark.skipif(
    not HAS_XGRAMMAR, reason="xgrammar not installed"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Index of "</s>" in the mock vocabularies below; xgrammar's TokenizerInfo
# recognises it as the stop token, and a grammar only terminates once the
# stop token itself has been accepted.
_STOP_TOKEN_ID = 2


def _make_engine(*, grammar_compiler=None, tokenizer=None):
    """Create a lightweight mock engine."""
    engine = MagicMock()
    engine.grammar_compiler = grammar_compiler
    engine.tokenizer = tokenizer
    return engine


def _make_tokenizer(
    *,
    think_start_id=None,
    think_end_id=None,
    think_start="<think>",
    think_end="</think>",
    unk_token_id=0,
    convert_map=None,
):
    """Create a mock tokenizer with optional thinking attributes."""
    tok = MagicMock()
    tok.think_start_id = think_start_id
    tok.think_end_id = think_end_id
    tok.think_start = think_start
    tok.think_end = think_end
    tok.unk_token_id = unk_token_id
    if convert_map is not None:
        tok.convert_tokens_to_ids = lambda t: convert_map.get(t, unk_token_id)
    else:
        tok.convert_tokens_to_ids = MagicMock(side_effect=KeyError)
    return tok


# =========================================================================
# _build_format_element
# =========================================================================


class TestBuildFormatElement:
    """Tests for _build_format_element."""

    @staticmethod
    def _call(**kwargs):
        from omlx.server import _build_format_element

        return _build_format_element(**kwargs)

    def test_none_when_no_args(self):
        assert self._call() is None

    def test_json_schema_from_dict(self):
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
        result = self._call(structured_outputs={"json": schema})
        assert result["type"] == "json_schema"
        assert result["json_schema"] == schema

    def test_json_schema_from_string(self):
        schema = {"type": "object"}
        result = self._call(structured_outputs={"json": json.dumps(schema)})
        assert result["type"] == "json_schema"
        assert result["json_schema"] == schema

    def test_json_schema_from_pydantic_model(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        so = StructuredOutputOptions(json_schema=schema)
        result = self._call(structured_outputs=so)
        assert result["type"] == "json_schema"
        assert result["json_schema"] == schema

    def test_regex(self):
        result = self._call(structured_outputs={"regex": r"\d+"})
        assert result == {"type": "regex", "pattern": r"\d+"}

    def test_choice(self):
        result = self._call(structured_outputs={"choice": ["yes", "no"]})
        assert result["type"] == "grammar"
        assert '"yes"' in result["grammar"]
        assert '"no"' in result["grammar"]

    def test_grammar_ebnf(self):
        ebnf = 'root ::= "a" | "b"'
        result = self._call(structured_outputs={"grammar": ebnf})
        assert result == {"type": "grammar", "grammar": ebnf}

    def test_response_format_json_schema(self):
        result = self._call(
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "test",
                    "schema": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                    },
                },
            }
        )
        assert result["type"] == "json_schema"
        assert result["json_schema"]["type"] == "object"

    def test_response_format_json_object(self):
        result = self._call(response_format={"type": "json_object"})
        assert result == {"type": "json_schema", "json_schema": {}}

    def test_response_format_text_returns_none(self):
        assert self._call(response_format={"type": "text"}) is None

    def test_structured_outputs_takes_priority(self):
        """structured_outputs should be used even when response_format is set."""
        result = self._call(
            structured_outputs={"regex": r"\d+"},
            response_format={"type": "json_object"},
        )
        assert result["type"] == "regex"

    def test_none_structured_outputs_all_none(self):
        """StructuredOutputOptions with all fields None → None."""
        so = StructuredOutputOptions()
        assert self._call(structured_outputs=so) is None

    def test_chat_completion_request_accepts_valid_structured_outputs(self):
        from omlx.api.openai_models import ChatCompletionRequest

        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        req_alias = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            structured_outputs={"json": json.dumps(schema)},
        )
        assert isinstance(req_alias.structured_outputs, StructuredOutputOptions)
        assert req_alias.structured_outputs.json_schema == schema

        req_name = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            structured_outputs={"json_schema": schema},
        )
        assert isinstance(req_name.structured_outputs, StructuredOutputOptions)
        assert req_name.structured_outputs.json_schema == schema

    @pytest.mark.parametrize(
        "payload",
        [
            {"choice": "not-a-list"},
            {"regex": 123},
            {"json": "{not valid json"},
            {"json": "[1, 2, 3]"},
            {"json": '"scalar"'},
            {"json_schema": "123"},
        ],
    )
    def test_chat_completion_request_rejects_malformed_structured_outputs(
        self, payload
    ):
        from pydantic import ValidationError

        from omlx.api.openai_models import ChatCompletionRequest

        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                structured_outputs=payload,
            )


# =========================================================================
# _normalize_structured_outputs / _settings_guided_grammar
# =========================================================================


class TestNormalizeStructuredOutputs:
    """Tests for guided_grammar compatibility normalization."""

    def test_guided_grammar_becomes_structured_outputs_grammar(self):
        from omlx.server import _normalize_structured_outputs

        assert _normalize_structured_outputs(None, 'root ::= "YES"') == {
            "grammar": 'root ::= "YES"',
        }

    def test_structured_outputs_takes_precedence_over_guided_grammar(self):
        from omlx.server import _normalize_structured_outputs

        assert _normalize_structured_outputs(
            {"regex": r"\d+"},
            'root ::= "YES"',
        ) == {"regex": r"\d+"}

    def test_empty_guided_grammar_returns_none(self):
        from omlx.server import _normalize_structured_outputs

        assert _normalize_structured_outputs(None, "") is None


class TestSettingsGuidedGrammar:
    """Tests for model-level guided grammar defaults."""

    def test_disabled_setting_returns_none(self):
        from omlx.server import _settings_guided_grammar

        settings = SimpleNamespace(
            guided_grammar_enabled=False,
            guided_grammar='root ::= "YES"',
        )
        assert _settings_guided_grammar(settings) is None

    def test_enabled_empty_setting_returns_none(self):
        from omlx.server import _settings_guided_grammar

        settings = SimpleNamespace(
            guided_grammar_enabled=True,
            guided_grammar="   ",
        )
        assert _settings_guided_grammar(settings) is None

    def test_enabled_setting_returns_trimmed_grammar(self):
        from omlx.server import _settings_guided_grammar

        settings = SimpleNamespace(
            guided_grammar_enabled=True,
            guided_grammar='  root ::= "YES"  ',
        )
        assert _settings_guided_grammar(settings) == 'root ::= "YES"'


class TestEffectiveGuidedGrammar:
    """Tests for request-vs-settings guided grammar precedence."""

    def test_request_guided_grammar_wins(self):
        from omlx.server import _effective_guided_grammar

        assert (
            _effective_guided_grammar(
                request_guided_grammar='root ::= "REQ"',
                settings_guided_grammar='root ::= "SETTINGS"',
            )
            == 'root ::= "REQ"'
        )

    def test_settings_guided_grammar_used_when_request_unstructured(self):
        from omlx.server import _effective_guided_grammar

        assert (
            _effective_guided_grammar(
                settings_guided_grammar='root ::= "SETTINGS"',
            )
            == 'root ::= "SETTINGS"'
        )

    def test_settings_guided_grammar_skipped_for_response_format(self):
        from omlx.server import _effective_guided_grammar

        assert (
            _effective_guided_grammar(
                response_format={"type": "json_object"},
                settings_guided_grammar='root ::= "SETTINGS"',
            )
            is None
        )

    def test_settings_guided_grammar_skipped_for_structured_outputs(self):
        from omlx.server import _effective_guided_grammar

        assert (
            _effective_guided_grammar(
                structured_outputs={"regex": r"\d+"},
                settings_guided_grammar='root ::= "SETTINGS"',
            )
            is None
        )


# =========================================================================
# _patch_output_format
# =========================================================================


class TestPatchOutputFormat:
    """Tests for _patch_output_format."""

    @staticmethod
    def _call(tag_dict, user_grammar):
        from omlx.server import _patch_output_format

        return _patch_output_format(tag_dict, user_grammar)

    def test_replaces_top_level_any_text(self):
        """Qwen reasoning=False style: top-level any_text replaced."""
        tag_dict = {
            "type": "structural_tag",
            "format": {"type": "any_text", "excludes": ["<think>"]},
        }
        user_grammar = {"type": "json_schema", "json_schema": {"type": "object"}}
        assert self._call(tag_dict, user_grammar) is True
        assert tag_dict["format"] == user_grammar

    def test_replaces_last_any_text_in_sequence(self):
        """Qwen reasoning=True style: sequence with think tag + any_text."""
        tag_dict = {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {
                        "type": "tag",
                        "begin": "<think>",
                        "content": {"type": "any_text"},
                        "end": "</think>",
                    },
                    {"type": "any_text", "excludes": ["<think>"]},
                ],
            },
        }
        user_grammar = {"type": "regex", "pattern": r"\d+"}
        assert self._call(tag_dict, user_grammar) is True
        assert tag_dict["format"]["elements"][1] == user_grammar
        assert tag_dict["format"]["elements"][0]["type"] == "tag"

    def test_replaces_final_channel_in_tags_with_separator(self):
        """Harmony style: tags_with_separator with 'final' channel."""
        tag_dict = {
            "type": "structural_tag",
            "format": {
                "type": "tags_with_separator",
                "tags": [
                    {
                        "type": "tag",
                        "begin": "<|channel|>analysis<|message|>",
                        "content": {"type": "any_text"},
                        "end": "<|end|>",
                    },
                    {
                        "type": "tag",
                        "begin": "<|channel|>final<|message|>",
                        "content": {"type": "any_text"},
                        "end": "<|end|>",
                    },
                ],
                "separator": "<|start|>assistant",
            },
        }
        user_grammar = {"type": "json_schema", "json_schema": {"type": "object"}}
        assert self._call(tag_dict, user_grammar) is True
        assert tag_dict["format"]["tags"][1]["content"] == user_grammar
        assert tag_dict["format"]["tags"][0]["content"] == {"type": "any_text"}

    def test_fallback_to_last_tag_when_no_final(self):
        """tags_with_separator without 'final' in begin → falls back to last tag."""
        tag_dict = {
            "type": "structural_tag",
            "format": {
                "type": "tags_with_separator",
                "tags": [
                    {
                        "type": "tag",
                        "begin": "<output>",
                        "content": {"type": "any_text"},
                        "end": "</output>",
                    },
                ],
                "separator": "",
            },
        }
        user_grammar = {"type": "grammar", "grammar": 'root ::= "x"'}
        assert self._call(tag_dict, user_grammar) is True
        assert tag_dict["format"]["tags"][0]["content"] == user_grammar

    def test_returns_false_for_unrecognised_format(self):
        """Unknown format type returns False without modification."""
        tag_dict = {"type": "structural_tag", "format": {"type": "unknown_thing"}}
        assert self._call(tag_dict, {"type": "regex", "pattern": "x"}) is False


# =========================================================================
# _compile_with_structural_tag / _compile_bare_grammar
# =========================================================================


class TestCompileWithStructuralTag:
    """Tests for _compile_with_structural_tag."""

    @staticmethod
    def _call(compiler, fmt, reasoning_parser, chat_template_kwargs=None):
        from omlx.server import _compile_with_structural_tag

        return _compile_with_structural_tag(
            compiler, fmt, reasoning_parser, chat_template_kwargs
        )

    @requires_xgrammar
    @patch("xgrammar.get_builtin_structural_tag")
    def test_calls_get_builtin_structural_tag(self, mock_get_tag):
        """Verifies xgrammar.get_builtin_structural_tag is called with correct args."""
        xgr = pytest.importorskip("xgrammar")

        mock_tag = MagicMock()
        mock_tag.model_dump.return_value = {
            "type": "structural_tag",
            "format": {"type": "any_text", "excludes": []},
        }
        mock_get_tag.return_value = mock_tag

        compiler = MagicMock()
        compiler.compile_structural_tag.return_value = "compiled"

        fmt = {"type": "json_schema", "json_schema": {"type": "object"}}
        result = self._call(compiler, fmt, "qwen", None)

        mock_get_tag.assert_called_once_with("qwen", reasoning=True)
        compiler.compile_structural_tag.assert_called_once()
        assert result == "compiled"

    @requires_xgrammar
    @patch("xgrammar.get_builtin_structural_tag")
    def test_reasoning_false_when_thinking_disabled(self, mock_get_tag):
        xgr = pytest.importorskip("xgrammar")

        mock_tag = MagicMock()
        mock_tag.model_dump.return_value = {
            "type": "structural_tag",
            "format": {"type": "any_text", "excludes": []},
        }
        mock_get_tag.return_value = mock_tag

        compiler = MagicMock()
        compiler.compile_structural_tag.return_value = "compiled"

        fmt = {"type": "json_schema", "json_schema": {"type": "object"}}
        self._call(compiler, fmt, "qwen", {"enable_thinking": False})

        mock_get_tag.assert_called_once_with("qwen", reasoning=False)

    @requires_xgrammar
    @patch("xgrammar.get_builtin_structural_tag")
    def test_patches_user_grammar_into_tag(self, mock_get_tag):
        """The user's grammar should replace the any_text in the tag."""
        xgr = pytest.importorskip("xgrammar")

        mock_tag = MagicMock()
        mock_tag.model_dump.return_value = {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {
                        "type": "tag",
                        "begin": "<think>",
                        "content": {"type": "any_text"},
                        "end": "</think>",
                    },
                    {"type": "any_text", "excludes": []},
                ],
            },
        }
        mock_get_tag.return_value = mock_tag

        compiler = MagicMock()
        compiler.compile_structural_tag.return_value = "compiled"

        user_fmt = {"type": "regex", "pattern": r"\d+"}
        self._call(compiler, user_fmt, "qwen", None)

        tag_arg = compiler.compile_structural_tag.call_args[0][0]
        assert tag_arg["format"]["elements"][1] == user_fmt

    @requires_xgrammar
    def test_harmony_final_ends_on_return_stop_token(self):
        """gpt-oss uses <|return|> as EOS, so the final message must end on it."""
        xgr = pytest.importorskip("xgrammar")

        vocab = [
            "<|start|>",
            "<|channel|>",
            "<|message|>",
            "<|end|>",
            "<|return|>",
            "assistant",
            "analysis",
            "final",
            "Ok",
            '{"',
            "name",
            '":"',
            "A",
            '"}',
        ]
        ret = vocab.index("<|return|>")
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, stop_token_ids=[ret]))
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        }
        matcher = xgr.GrammarMatcher(self._call(compiler, fmt, "harmony"))
        output = [
            "<|channel|>",
            "analysis",
            "<|message|>",
            "Ok",
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            '{"',
            "name",
            '":"',
            "A",
            '"}',
        ]
        for token in output:
            assert matcher.accept_token(vocab.index(token)), token

        bitmask = np.full((1, 1), -1, dtype=np.int32)
        matcher.fill_next_token_bitmask(bitmask)
        assert not (bitmask[0, 0] >> vocab.index("<|end|>")) & 1
        assert matcher.accept_token(ret)
        assert matcher.is_terminated()

    @requires_xgrammar
    @pytest.mark.parametrize(
        "parser,before_json",
        [
            ("qwen_3_5", "a" + " " * 40 + "b</think>\n\n"),
            (
                "harmony",
                "<|channel|>analysis<|message|>a" + " " * 40 + "b<|end|>"
                "<|start|>assistant<|channel|>final<|message|>",
            ),
        ],
        ids=["qwen_3_5", "harmony"],
    )
    def test_json_whitespace_is_bounded_after_reasoning(self, parser, before_json):
        vocab = [chr(i) for i in range(256)] + ["<|end_of_text|>"]
        tool_compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(vocab, stop_token_ids=[256]), max_threads=1
        )
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        fmt = {"type": "json_schema", "json_schema": schema}
        compiled = self._call(tool_compiler, fmt, parser)

        accepted = [
            xgr.GrammarMatcher(compiled).accept_string(
                before_json + "{" + " " * count + '"answer"'
            )
            for count in (32, 33)
        ]
        assert accepted == [True, False]


class TestInkling2StructuralTag:
    _VOCAB = [
        "<|message_model|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "Ok",
        '{"',
        "name",
        '":"',
        "A",
        '"}',
    ]
    _SCHEMA = {
        "type": "json_schema",
        "json_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    }
    _JSON = ['{"', "name", '":"', "A", '"}']
    _END = ["<|end_message|>", "<|content_model_end_sampling|>"]

    def _compile(self, chat_template_kwargs=None):
        stop = self._VOCAB.index("<|content_model_end_sampling|>")
        compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(self._VOCAB, stop_token_ids=[stop])
        )
        parser = _grammar_reasoning_parser(
            SimpleNamespace(model_type="inkling2_loop"), None
        )
        return _compile_with_structural_tag(
            compiler, self._SCHEMA, parser, chat_template_kwargs
        )

    def _allowed(self, matcher, token):
        bitmask = np.full((1, 1), -1, dtype=np.int32)
        matcher.fill_next_token_bitmask(bitmask)
        return bool((bitmask[0, 0] >> self._VOCAB.index(token)) & 1)

    def _accept(self, matcher, tokens):
        for token in tokens:
            assert matcher.accept_token(self._VOCAB.index(token)), token

    @requires_xgrammar
    def test_answer_opens_its_own_text_block(self):
        matcher = xgr.GrammarMatcher(self._compile({"enable_thinking": False}))

        assert self._allowed(matcher, "<|message_model|>")
        self._accept(matcher, ["<|message_model|>"])
        assert not self._allowed(matcher, "<|content_thinking|>")
        self._accept(matcher, ["<|content_text|>", *self._JSON])
        assert not self._allowed(matcher, "<|content_model_end_sampling|>")
        self._accept(matcher, self._END)
        assert matcher.is_terminated()

    @requires_xgrammar
    def test_header_rendered_by_the_template_is_accepted(self):
        matcher = xgr.GrammarMatcher(self._compile({"enable_thinking": False}))

        self._accept(matcher, [*self._JSON, *self._END])
        assert matcher.is_terminated()

    @requires_xgrammar
    def test_thinking_block_stays_one_block(self):
        matcher = xgr.GrammarMatcher(self._compile())

        self._accept(matcher, ["<|message_model|>", "<|content_thinking|>", "Ok"])
        assert not self._allowed(matcher, "<|content_text|>")
        assert not self._allowed(matcher, "<|message_model|>")

    @requires_xgrammar
    @pytest.mark.parametrize(
        "chat_template_kwargs,thinks",
        [
            ({"enable_thinking": False}, False),
            ({"reasoning_effort": "0.0"}, False),
            ({"reasoning_effort": "low", "enable_thinking": False}, True),
        ],
    )
    def test_thinking_follows_the_template_effort(self, chat_template_kwargs, thinks):
        compiled = self._compile(chat_template_kwargs)
        matcher = xgr.GrammarMatcher(compiled)

        self._accept(matcher, ["<|message_model|>"])
        assert self._allowed(matcher, "<|content_thinking|>") is thinks
        assert compiled._omlx_has_thinking_phase is thinks

    @requires_xgrammar
    def test_json_schema_keeps_the_whitespace_bound(self):
        compiler = MagicMock()
        fmt = {"type": "json_schema", "json_schema": {"type": "object"}}

        _compile_with_structural_tag(
            compiler, fmt, "inkling2", {"enable_thinking": False}
        )

        tag = compiler.compile_structural_tag.call_args[0][0]
        answers = [block["content"] for block in tag["format"]["elements"]]
        assert [answer["max_whitespace_cnt"] for answer in answers] == [32, 32]
        assert "max_whitespace_cnt" not in fmt


class TestCompileBareGrammar:
    """Tests for _compile_bare_grammar."""

    @staticmethod
    def _call(compiler, fmt):
        from omlx.server import _compile_bare_grammar

        return _compile_bare_grammar(compiler, fmt)

    def test_json_schema(self):
        compiler = MagicMock()
        compiler.compile_json_schema.return_value = "compiled_json"
        schema = {"type": "object"}
        result = self._call(compiler, {"type": "json_schema", "json_schema": schema})
        assert result == "compiled_json"
        compiler.compile_json_schema.assert_called_once_with(
            json.dumps(schema), max_whitespace_cnt=32
        )

    def test_empty_json_schema(self):
        compiler = MagicMock()
        compiler.compile_builtin_json_grammar.return_value = "compiled_builtin"
        result = self._call(compiler, {"type": "json_schema", "json_schema": {}})
        assert result == "compiled_builtin"

    def test_regex(self):
        compiler = MagicMock()
        compiler.compile_regex.return_value = "compiled_regex"
        result = self._call(compiler, {"type": "regex", "pattern": r"\d+"})
        assert result == "compiled_regex"
        compiler.compile_regex.assert_called_once_with(r"\d+")

    def test_grammar(self):
        compiler = MagicMock()
        compiler.compile_grammar.return_value = "compiled_ebnf"
        ebnf = 'root ::= "a"'
        result = self._call(compiler, {"type": "grammar", "grammar": ebnf})
        assert result == "compiled_ebnf"
        compiler.compile_grammar.assert_called_once_with(ebnf)

    @requires_xgrammar
    def test_json_schema_pattern_repeat_over_128(self):
        vocab = [chr(i) for i in range(32, 127)] + ["</s>"]
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab))
        schema = {
            "type": "object",
            "properties": {"z": {"type": "string", "pattern": "^[^#]{0,240}$"}},
            "required": ["z"],
        }
        compiled = self._call(compiler, {"type": "json_schema", "json_schema": schema})

        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string('{"z":"' + "a" * 240)
        assert not matcher.accept_string("a")
        assert matcher.accept_string('"}')
        assert matcher.is_completed()


# =========================================================================
# _compile_grammar_for_request
# =========================================================================


class TestCompileGrammarForRequest:
    """Tests for _compile_grammar_for_request."""

    @staticmethod
    def _call(engine, **kwargs):
        from omlx.server import _compile_grammar_for_request

        return _compile_grammar_for_request(engine, **kwargs)

    def test_returns_none_when_no_grammar_requested(self):
        engine = _make_engine()
        assert self._call(engine) is None

    def test_plain_text_does_not_build_the_grammar_compiler(self):
        """No format requested: the lazy xgrammar build must not run."""
        from omlx.server import _compile_grammar_for_request

        touched = []

        class Engine:
            @property
            def grammar_compiler(self):
                touched.append(True)
                return None

        assert _compile_grammar_for_request(Engine()) is None
        assert touched == []

    def test_raises_when_no_compiler_and_structured_outputs(self):
        from fastapi import HTTPException

        engine = _make_engine(grammar_compiler=None)
        with pytest.raises(HTTPException) as exc_info:
            self._call(engine, structured_outputs={"regex": r"\d+"})
        assert exc_info.value.status_code == 400
        assert "xgrammar" in exc_info.value.detail

    def test_returns_none_when_no_compiler_and_response_format(self):
        """response_format gracefully falls back to None when no compiler."""
        engine = _make_engine(grammar_compiler=None)
        result = self._call(engine, response_format={"type": "json_object"})
        assert result is None

    def test_bare_json_schema(self):
        """No reasoning_parser: compile_json_schema called directly."""
        compiler = MagicMock()
        compiler.compile_json_schema.return_value = "compiled_json"
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(
            engine,
            structured_outputs={
                "json": {"type": "object", "properties": {"x": {"type": "integer"}}},
            },
        )
        assert result == "compiled_json"
        compiler.compile_json_schema.assert_called_once_with(
            json.dumps({"type": "object", "properties": {"x": {"type": "integer"}}}),
            max_whitespace_cnt=32,
        )

    def test_bare_regex(self):
        compiler = MagicMock()
        compiler.compile_regex.return_value = "compiled_regex"
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(engine, structured_outputs={"regex": r"\d{3}"})
        assert result == "compiled_regex"
        compiler.compile_regex.assert_called_once_with(r"\d{3}")

    def test_bare_grammar(self):
        compiler = MagicMock()
        compiler.compile_grammar.return_value = "compiled_ebnf"
        engine = _make_engine(grammar_compiler=compiler)

        ebnf = 'root ::= "a" | "b"'
        result = self._call(engine, structured_outputs={"grammar": ebnf})
        assert result == "compiled_ebnf"
        compiler.compile_grammar.assert_called_once_with(ebnf)

    def test_bare_json_object(self):
        compiler = MagicMock()
        compiler.compile_builtin_json_grammar.return_value = "compiled_builtin"
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(engine, response_format={"type": "json_object"})
        assert result == "compiled_builtin"
        compiler.compile_builtin_json_grammar.assert_called_once()

    @requires_xgrammar
    @patch("xgrammar.get_builtin_structural_tag")
    def test_reasoning_parser_uses_structural_tag(self, mock_get_tag):
        """When reasoning_parser is set, compile_structural_tag is used."""
        pytest.importorskip("xgrammar")
        mock_tag = MagicMock()
        mock_tag.model_dump.return_value = {
            "type": "structural_tag",
            "format": {"type": "any_text", "excludes": []},
        }
        mock_get_tag.return_value = mock_tag

        compiler = MagicMock()
        compiler.compile_structural_tag.return_value = "compiled_structural"
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(
            engine,
            structured_outputs={"json": {"type": "object"}},
            reasoning_parser="qwen",
        )
        assert result == "compiled_structural"
        compiler.compile_structural_tag.assert_called_once()
        mock_get_tag.assert_called_once_with("qwen", reasoning=True)

    @requires_xgrammar
    @patch("xgrammar.get_builtin_structural_tag")
    def test_reasoning_parser_with_thinking_disabled(self, mock_get_tag):
        """enable_thinking=False → reasoning=False passed to get_builtin_structural_tag."""
        pytest.importorskip("xgrammar")
        mock_tag = MagicMock()
        mock_tag.model_dump.return_value = {
            "type": "structural_tag",
            "format": {"type": "any_text", "excludes": []},
        }
        mock_get_tag.return_value = mock_tag

        compiler = MagicMock()
        compiler.compile_structural_tag.return_value = "compiled"
        engine = _make_engine(grammar_compiler=compiler)

        self._call(
            engine,
            structured_outputs={"json": {"type": "object"}},
            chat_template_kwargs={"enable_thinking": False},
            reasoning_parser="qwen",
        )
        mock_get_tag.assert_called_once_with("qwen", reasoning=False)

    @requires_xgrammar
    @patch("xgrammar.get_builtin_structural_tag")
    def test_tag_without_output_slot_degrades_response_format(self, mock_get_tag):
        """A tag with no output slot must not compile an unconstrained answer."""
        mock_tag = MagicMock()
        mock_tag.model_dump.return_value = {
            "type": "structural_tag",
            "format": {"type": "const_string", "value": "x"},
        }
        mock_get_tag.return_value = mock_tag
        compiler = MagicMock()
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(
            engine,
            response_format={"type": "json_object"},
            reasoning_parser="kimi_k3",
        )
        assert result is None
        compiler.compile_structural_tag.assert_not_called()

    def test_no_reasoning_parser_uses_bare_grammar(self):
        """Without reasoning_parser, bare grammar compilation is used."""
        compiler = MagicMock()
        compiler.compile_json_schema.return_value = "compiled_bare"
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(
            engine,
            structured_outputs={"json": {"type": "object"}},
            reasoning_parser=None,
        )
        assert result == "compiled_bare"
        compiler.compile_json_schema.assert_called_once_with(
            json.dumps({"type": "object"}), max_whitespace_cnt=32
        )
        compiler.compile_structural_tag.assert_not_called()

    def test_compilation_error_raises_for_structured_outputs(self):
        from fastapi import HTTPException

        compiler = MagicMock()
        compiler.compile_json_schema.side_effect = RuntimeError("bad schema")
        engine = _make_engine(grammar_compiler=compiler)

        with pytest.raises(HTTPException) as exc_info:
            self._call(engine, structured_outputs={"json": {"type": "invalid"}})
        assert exc_info.value.status_code == 400
        assert "bad schema" in exc_info.value.detail

    def test_compilation_error_returns_none_for_response_format(self):
        """response_format compilation errors → graceful fallback to None."""
        compiler = MagicMock()
        compiler.compile_json_schema.side_effect = RuntimeError("bad")
        engine = _make_engine(grammar_compiler=compiler)

        result = self._call(
            engine,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "t", "schema": {"type": "object"}},
            },
        )
        assert result is None

    # ---- #1241: strict json_schema response_format is a hard constraint ----

    @staticmethod
    def _strict_rf(strict):
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "t",
                "strict": strict,
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
        }

    def test_strict_response_format_no_compiler_degrades_not_raises(self):
        """strict:true response_format degrades to None (warn) rather than 400.

        Reporter on #1241 listed explicit rejection as acceptable, but to avoid
        a breaking behavior change we warn-and-fall-back instead of rejecting.
        """
        engine = _make_engine(grammar_compiler=None)
        assert self._call(engine, response_format=self._strict_rf(True)) is None

    def test_returns_none_when_no_compiler_and_nonstrict_response_format(self):
        """strict:false response_format also degrades gracefully to None."""
        engine = _make_engine(grammar_compiler=None)
        assert self._call(engine, response_format=self._strict_rf(False)) is None

    def test_returns_none_when_no_compiler_and_response_format_strict_absent(self):
        """response_format without a strict flag defaults to best-effort (None)."""
        engine = _make_engine(grammar_compiler=None)
        result = self._call(
            engine,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "t", "schema": {"type": "object"}},
            },
        )
        assert result is None

    def test_compilation_error_strict_response_format_degrades_not_raises(self):
        """A compile failure under strict:true degrades to None, not 400.

        Mirrors the no-compiler path: response_format never hard-fails, even
        when strict was requested (structured_outputs is the one that 400s).
        """
        compiler = MagicMock()
        compiler.compile_json_schema.side_effect = RuntimeError("bad schema")
        engine = _make_engine(grammar_compiler=compiler)
        assert self._call(engine, response_format=self._strict_rf(True)) is None


@requires_xgrammar
class TestInkling2ToolCallGrammar:
    """Inkling2 grammar allows declared tool calls in place of the answer."""

    @staticmethod
    def _accepts(grammar, text):
        matcher = xgr.GrammarMatcher(grammar)
        return matcher.accept_string(text) and matcher.accept_token(256)

    @pytest.mark.parametrize("thinking", [False, True])
    def test_inkling2_declared_calls_replace_the_answer(self, thinking):
        vocab = [chr(i) for i in range(256)] + ["<|end_of_text|>"]
        tokenizer_info = xgr.TokenizerInfo(vocab, stop_token_ids=[256])
        tool_compiler = xgr.GrammarCompiler(tokenizer_info)
        tool_schema = {
            "type": "object",
            "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        tool_final = '{"answer":"yes"}'
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "check",
                    "parameters": {"type": "object"},
                },
            }
        ]

        read_tool = {"type": "function", "function": {"name": "read"}}
        default_tools = object()

        def accepts(text, req_tools=default_tools):
            if req_tools is default_tools:
                req_tools = [*tools, read_tool]
            grammar = _compile_grammar_for_request(
                _make_engine(grammar_compiler=tool_compiler),
                structured_outputs={"json": tool_schema},
                tools=req_tools,
                reasoning_parser="inkling2",
                chat_template_kwargs={"enable_thinking": thinking},
            )
            thought = "<|message_model|><|content_thinking|>Ok<|end_message|>"
            return self._accepts(grammar, thought * thinking + text)

        def call(name, payload):
            return (
                f"<|message_model|>{name}<|content_invoke_tool_json|>"
                f"{payload}<|end_message|>"
            )

        valid = call("check", '{"name":"check","args":{"text":"<|message_model|>"}}')
        answer = f"<|message_model|><|content_text|>{tool_final}<|end_message|>"
        free_text = "<|message_model|><|content_text|>Checking.<|end_message|>"
        assert accepts(answer) and accepts(valid) and accepts(valid * 2)
        assert accepts(valid + free_text)
        assert accepts(call("read", "{}"))
        assert not accepts(free_text)
        assert not accepts(valid, req_tools=None)
        assert not accepts(call("other", '{"name":"other","args":{}}'))


class TestResponseFormatRequestsStrict:
    """Tests for _response_format_requests_strict."""

    @staticmethod
    def _call(response_format):
        from omlx.server import _response_format_requests_strict

        return _response_format_requests_strict(response_format)

    def test_none(self):
        assert self._call(None) is False

    def test_json_object_not_strict(self):
        assert self._call({"type": "json_object"}) is False

    def test_text_not_strict(self):
        assert self._call({"type": "text"}) is False

    def test_json_schema_strict_true(self):
        assert (
            self._call(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "t", "strict": True, "schema": {}},
                }
            )
            is True
        )

    def test_json_schema_strict_false(self):
        assert (
            self._call(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "t", "strict": False, "schema": {}},
                }
            )
            is False
        )

    def test_json_schema_strict_absent(self):
        assert (
            self._call(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "t", "schema": {}},
                }
            )
            is False
        )

    def test_pydantic_model_strict_true(self):
        from omlx.api.openai_models import ResponseFormat, ResponseFormatJsonSchema

        rf = ResponseFormat(
            type="json_schema",
            json_schema=ResponseFormatJsonSchema(name="t", strict=True, schema={}),
        )
        assert self._call(rf) is True


class TestResponseFormatRequestsGrammar:
    """Tests for _response_format_requests_grammar — the gate that decides
    whether an unenforced response_format earns a Warning header / fallback.
    Only json_object and json_schema request grammar-constrained output; a
    plain text format never asked for enforcement, so it must not warn
    (#1241 review)."""

    @staticmethod
    def _call(response_format):
        from omlx.server import _response_format_requests_grammar

        return _response_format_requests_grammar(response_format)

    def test_none(self):
        assert self._call(None) is False

    def test_text_does_not_request_grammar(self):
        # The reviewer's case: type "text" must NOT emit a Warning header.
        assert self._call({"type": "text"}) is False

    def test_json_object(self):
        assert self._call({"type": "json_object"}) is True

    def test_json_schema(self):
        assert (
            self._call(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "t", "schema": {}},
                }
            )
            is True
        )

    def test_json_schema_without_schema_maps_to_nothing(self):
        # A json_schema that carries no schema compiles to no grammar, so it
        # must not earn a Warning header claiming decoding was unavailable.
        # Keeps the header in sync with what _build_format_element builds.
        assert (
            self._call({"type": "json_schema", "json_schema": {"name": "t"}}) is False
        )
        assert self._call({"type": "json_schema"}) is False

    def test_unknown_type_does_not_request_grammar(self):
        assert self._call({"type": "json"}) is False

    def test_pydantic_text_model(self):
        from omlx.api.openai_models import ResponseFormat

        assert self._call(ResponseFormat(type="text")) is False

    def test_pydantic_json_schema_model(self):
        from omlx.api.openai_models import ResponseFormat, ResponseFormatJsonSchema

        rf = ResponseFormat(
            type="json_schema",
            json_schema=ResponseFormatJsonSchema(name="t", schema={}),
        )
        assert self._call(rf) is True


class TestResponseFormatWarningHeader:
    """The unenforced-response_format degrade is surfaced to the caller as an
    RFC 7234 Warning response header, not just a server-side log (#1241)."""

    @staticmethod
    def _call(response_format):
        from omlx.server import _response_format_warning_header

        return _response_format_warning_header(response_format)

    @staticmethod
    def _strict_rf(strict):
        return {
            "type": "json_schema",
            "json_schema": {"name": "t", "strict": strict, "schema": {}},
        }

    def test_strict_header_names_strict_intent(self):
        header = self._call(self._strict_rf(True))
        assert header.startswith('199 omlx "')
        assert header.endswith('"')
        assert "strict" in header
        assert "NOT schema-enforced" in header

    def test_non_strict_header_is_generic(self):
        header = self._call(self._strict_rf(False))
        assert header.startswith('199 omlx "')
        assert "not enforced" in header
        assert "strict" not in header

    def test_json_object_header_is_generic(self):
        header = self._call({"type": "json_object"})
        assert header.startswith('199 omlx "')
        assert "strict" not in header

    def test_header_value_is_single_line_ascii(self):
        # HTTP header values cannot contain CR/LF or non-ASCII bytes.
        for rf in (self._strict_rf(True), {"type": "json_object"}):
            header = self._call(rf)
            header.encode("ascii")  # raises if non-ASCII
            assert "\n" not in header and "\r" not in header


class TestCreateGrammarCompiler:
    def test_cache_limit_defaults_to_bound(self):
        """The VLM engine passes no limit, so the default must be bounded."""
        xgr = pytest.importorskip("xgrammar")
        info = xgr.TokenizerInfo([f"<tok_{i}>" for i in range(8)])
        with patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=info):
            compiler = create_grammar_compiler(
                object(), SimpleNamespace(), stop_token_ids={_STOP_TOKEN_ID}
            )

        assert compiler.cache_limit_bytes == GRAMMAR_CACHE_LIMIT_BYTES

    def test_completed_grammar_allows_every_stop_token(self):
        xgr = pytest.importorskip("xgrammar")
        vocab = [f"<tok_{i}>" for i in range(8)]
        vocab[5] = "ok"

        def from_huggingface(tokenizer, **kwargs):
            return xgr.TokenizerInfo(vocab, stop_token_ids=kwargs["stop_token_ids"])

        with patch.object(xgr.TokenizerInfo, "from_huggingface", from_huggingface):
            compiler = create_grammar_compiler(
                object(), SimpleNamespace(), stop_token_ids={2, 3}
            )
        proc = GrammarConstraintProcessor(
            compiler.compile_grammar('root ::= "ok"'), len(vocab)
        )

        proc.accept_token(5)
        logits = proc(mx.array([]), mx.zeros((1, len(vocab))))
        assert logits[0, 2:4].tolist() == [0, 0]


# =========================================================================
# GrammarConstraintProcessor
# =========================================================================


class TestGrammarConstraintProcessor:
    """Tests for GrammarConstraintProcessor using real xgrammar."""

    @pytest.fixture()
    def compiler(self):
        """Create a real xgrammar compiler with a small mock vocabulary."""
        xgr = pytest.importorskip("xgrammar")
        vocab = [f"<tok_{i}>" for i in range(256)]
        vocab[0] = "<unk>"
        vocab[1] = "<s>"
        vocab[2] = "</s>"
        vocab[ord("{")] = "{"
        vocab[ord("}")] = "}"
        vocab[ord('"')] = '"'
        vocab[ord(":")] = ":"
        vocab[ord(",")] = ","
        ti = xgr.TokenizerInfo(vocab)
        return xgr.GrammarCompiler(ti), len(vocab)

    def test_masks_invalid_tokens(self, compiler):
        """Bitmask should suppress some tokens for a constrained grammar."""
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler
        ebnf = 'root ::= "hello"'
        cg = comp.compile_grammar(ebnf)
        proc = GrammarConstraintProcessor(cg, vocab_size)

        logits = mx.zeros((vocab_size,))
        result = proc(mx.array([]), logits)
        result_np = np.array(result).flatten()
        assert result_np.shape[0] >= vocab_size
        assert np.any(result_np[:vocab_size] == -np.inf), "Should mask some tokens"

    def test_verify_rows_follow_the_prefix_they_are_called_with(self, compiler):
        comp, vocab_size = compiler
        proc = GrammarConstraintProcessor(
            comp.compile_grammar('root ::= "{" (":" "}" | "," "\\"")'), vocab_size
        )
        logits = mx.zeros((vocab_size,))

        def allowed(prefix):
            row = np.array(proc(mx.array(prefix), logits)).reshape(-1)[:vocab_size]
            return {chr(i) for i in range(vocab_size) if row[i] != -np.inf}

        assert allowed([7]) == {"{"}
        assert allowed([7, ord("{")]) == {":", ","}
        assert allowed([7, ord("{"), ord(":")]) == {"}"}
        assert allowed([7, ord("{"), ord(",")]) == {'"'}

    def test_speculative_stop_token_is_rolled_back(self):
        xgr = pytest.importorskip("xgrammar")
        vocab = [f"<tok_{i}>" for i in range(256)]
        vocab[2] = "</s>"
        vocab[ord("{")] = "{"
        vocab[ord("}")] = "}"
        vocab[ord(",")] = ","
        comp = xgr.GrammarCompiler(
            xgr.TokenizerInfo(vocab, xgr.VocabType.RAW, stop_token_ids=[2])
        )
        proc = GrammarConstraintProcessor(
            comp.compile_grammar('root ::= "{" ("}" | "," "}")'), len(vocab)
        )
        logits = mx.zeros((len(vocab),))

        def allowed(prefix):
            row = np.array(proc(mx.array(prefix), logits)).reshape(-1)[: len(vocab)]
            return {i for i in range(len(vocab)) if row[i] != -np.inf}

        allowed([7])
        assert allowed([7, ord("{")]) == {ord("}"), ord(",")}
        assert allowed([7, ord("{"), ord("}")]) == {2}
        allowed([7, ord("{"), ord("}"), 2])
        assert proc._terminated
        assert allowed([7, ord("{"), ord(",")]) == {ord("}")}
        assert not proc._terminated

    def test_stop_token_text_does_not_complete_grammar(self, compiler):
        comp, vocab_size = compiler
        proc = GrammarConstraintProcessor(comp.compile_regex(".+"), vocab_size)

        logits = proc(mx.array([]), mx.zeros((1, vocab_size)))
        assert logits[0, _STOP_TOKEN_ID].item() == -mx.inf

        proc.accept_token(ord("{"))
        logits = proc(mx.array([]), mx.zeros((1, vocab_size)))
        assert logits[0, _STOP_TOKEN_ID].item() == 0

    def test_passthrough_after_termination(self, compiler):
        """After grammar terminates, logits should pass through unmodified."""
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler

        ebnf = 'root ::= "a"'
        cg = comp.compile_grammar(ebnf)
        proc = GrammarConstraintProcessor(cg, vocab_size)

        logits = mx.zeros((vocab_size,))
        proc(mx.array([]), logits)

        token_a = ord("a")
        proc(mx.array([token_a]), logits)

        if proc.is_terminated:
            result = proc(mx.array([token_a]), logits)
            np.testing.assert_array_equal(np.array(result), np.array(logits))

    def test_first_call_does_not_accept(self, compiler):
        """First call should apply bitmask without accepting any token."""
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler
        cg = comp.compile_grammar('root ::= "x"')
        proc = GrammarConstraintProcessor(cg, vocab_size)

        logits = mx.ones((vocab_size,))
        result = proc(mx.array([]), logits)
        result_np = np.array(result)
        assert np.any(result_np == -np.inf), "Should constrain on first call"
        assert not proc.is_terminated

    def test_is_terminated_property(self, compiler):
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler
        cg = comp.compile_grammar('root ::= ""')
        proc = GrammarConstraintProcessor(cg, vocab_size)
        assert proc.is_terminated is False

    def test_call_marks_the_row_pending(self, compiler):
        """The scheduler accepts at the top of the *next* step, so the
        processor must remember that a token is in flight for its row."""
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler
        cg = comp.compile_grammar('root ::= "{}"')
        proc = GrammarConstraintProcessor(cg, vocab_size)
        assert proc.pending is False

        proc(mx.array([]), mx.zeros((1, vocab_size)))
        assert proc.pending is True

    def test_accept_token_clears_pending(self, compiler):
        """One accept per sampled token: the flag must not survive it, or a
        later step would feed the matcher the same id twice."""
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler
        cg = comp.compile_grammar('root ::= "{}"')
        proc = GrammarConstraintProcessor(cg, vocab_size)

        proc(mx.array([]), mx.zeros((1, vocab_size)))
        proc.accept_token(ord("{"))
        assert proc.pending is False

    def test_terminated_row_is_never_pending(self, compiler):
        """A terminated matcher stops masking; it must also stop asking to
        be advanced, because fill_next_token_bitmask would then raise."""
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vocab_size = compiler
        cg = comp.compile_grammar('root ::= "{"')
        proc = GrammarConstraintProcessor(cg, vocab_size)

        proc(mx.array([]), mx.zeros((1, vocab_size)))
        proc.accept_token(ord("{"))
        proc(mx.array([]), mx.zeros((1, vocab_size)))
        proc.accept_token(_STOP_TOKEN_ID)
        assert proc.is_terminated is True

        proc(mx.array([]), mx.zeros((1, vocab_size)))
        assert proc.pending is False


# =========================================================================
# Scheduler grammar path
# =========================================================================


class TestSchedulerGrammarPath:
    """Tests for grammar processor construction in _build_sampler_and_processors."""

    def _make_scheduler(self, *, vocab_size=256, compiled_grammar=None):
        from omlx.request import Request, SamplingParams

        scheduler = MagicMock()
        scheduler.model = MagicMock()
        scheduler.model.config = SimpleNamespace(vocab_size=vocab_size)
        scheduler.tokenizer = MagicMock()
        scheduler.tokenizer.eos_token_id = 2

        sampling_params = SamplingParams(
            max_tokens=100,
            compiled_grammar=compiled_grammar,
        )
        request = Request(
            request_id="test-001",
            prompt="test",
            sampling_params=sampling_params,
        )
        return scheduler, sampling_params, request

    def test_no_grammar_no_processor(self):
        """When compiled_grammar is None, no grammar processor is added."""
        from omlx.scheduler import Scheduler

        sched, sp, req = self._make_scheduler()
        sched._get_model_vocab_size = Scheduler._get_model_vocab_size.__get__(sched)
        sched._build_sampler_and_processors = (
            Scheduler._build_sampler_and_processors.__get__(sched)
        )

        _, processors = sched._build_sampler_and_processors(sp, req)
        from omlx.api.grammar import GrammarConstraintProcessor

        grammar_procs = [
            p for p in processors if isinstance(p, GrammarConstraintProcessor)
        ]
        assert len(grammar_procs) == 0

    def test_grammar_processor_added_when_compiled_grammar(self):
        """When compiled_grammar is set, a GrammarConstraintProcessor is created."""
        xgr = pytest.importorskip("xgrammar")
        from omlx.scheduler import Scheduler

        vocab = [f"<tok_{i}>" for i in range(256)]
        ti = xgr.TokenizerInfo(vocab)
        comp = xgr.GrammarCompiler(ti)
        cg = comp.compile_grammar('root ::= "x"')

        sched, sp, req = self._make_scheduler(vocab_size=256, compiled_grammar=cg)
        sched._get_model_vocab_size = Scheduler._get_model_vocab_size.__get__(sched)
        sched._build_sampler_and_processors = (
            Scheduler._build_sampler_and_processors.__get__(sched)
        )

        _, processors = sched._build_sampler_and_processors(sp, req)
        from omlx.api.grammar import GrammarConstraintProcessor

        grammar_procs = [
            p for p in processors if isinstance(p, GrammarConstraintProcessor)
        ]
        assert len(grammar_procs) == 1

    def test_skipped_when_vocab_size_unavailable(self):
        """Grammar processor is skipped when vocab_size cannot be determined."""
        xgr = pytest.importorskip("xgrammar")
        from omlx.scheduler import Scheduler

        vocab = [f"<tok_{i}>" for i in range(256)]
        ti = xgr.TokenizerInfo(vocab)
        comp = xgr.GrammarCompiler(ti)
        cg = comp.compile_grammar('root ::= "x"')

        sched, sp, req = self._make_scheduler(compiled_grammar=cg)
        sched.model = MagicMock(spec=[])
        sched._get_model_vocab_size = Scheduler._get_model_vocab_size.__get__(sched)
        sched._build_sampler_and_processors = (
            Scheduler._build_sampler_and_processors.__get__(sched)
        )

        _, processors = sched._build_sampler_and_processors(sp, req)
        from omlx.api.grammar import GrammarConstraintProcessor

        grammar_procs = [
            p for p in processors if isinstance(p, GrammarConstraintProcessor)
        ]
        assert len(grammar_procs) == 0


# =========================================================================
# Thinking budget with grammar constraints
# =========================================================================

_BUDGET_VOCAB = [bytes([i]) for i in range(256)] + [
    b"</think>",
    b"<think>",
    b"</s>",
    b"<|im_end|>",
    b"<ifm|tool_calls>",
    b"</ifm|tool_calls>",
    b"<ifm|tool_call>",
    b"</ifm|tool_call>",
    b"<ifm|arg_key>",
    b"<mm:think>",
    b"</mm:think>",
    b"<|message_model|>",
    b"<|content_thinking|>",
    b"<|content_text|>",
    b"<|end_message|>",
    b"[THINK]",
    b"[/THINK]",
]
_THINK_END, _THINK_START, _BUDGET_STOP = 256, 257, 258
_M5_THINK_START, _M5_THINK_END = 271, 272
_MM_THINK_START, _MM_THINK_END = 265, 266
_INK_MODEL, _INK_THINKING, _INK_TEXT, _INK_END = 267, 268, 269, 270


def _budget_processors(
    compiled,
    think_end=_THINK_END,
    think_start=_THINK_START,
    trailing=None,
    template_close_pattern=(None, None),
):
    scheduler = MagicMock(spec=Scheduler)
    scheduler._xtc_special_tokens = set()
    scheduler._model_suppress_tokens = set()
    scheduler._get_model_vocab_size.return_value = len(_BUDGET_VOCAB)
    scheduler._get_think_token_id.return_value = _THINK_START
    scheduler._resolve_think_end_token_ids.return_value = [think_end]
    scheduler._resolve_think_close_pattern.return_value = template_close_pattern
    scheduler._resolve_output_parser_thinking_trailing_ids.return_value = trailing
    scheduler._get_output_parser_thinking_end_text.return_value = _BUDGET_VOCAB[
        think_end
    ].decode()
    scheduler._get_output_parser_thinking_start_text.return_value = _BUDGET_VOCAB[
        think_start
    ].decode()
    scheduler._encode_thinking_marker.side_effect = lambda text: [
        _BUDGET_VOCAB.index(text.encode())
    ]
    scheduler.tokenizer = MagicMock()
    scheduler.tokenizer.convert_ids_to_tokens.side_effect = _BUDGET_VOCAB.__getitem__
    params = SamplingParams(temperature=0, thinking_budget=1, compiled_grammar=compiled)
    request = Request(
        request_id="grammar-budget", prompt="test", sampling_params=params
    )
    request.needs_think_prefix = True
    request.think_end_token_id = think_end
    return Scheduler._build_sampler_and_processors(scheduler, params, request)[1]


def _has_budget(processors):
    return any(isinstance(p, ThinkingBudgetProcessor) for p in processors)


def _sample_through(processors, expected, preferred=lambda token: token):
    grammar = next(p for p in processors if isinstance(p, GrammarConstraintProcessor))
    history = []
    for token in expected:
        logits = mx.full((len(_BUDGET_VOCAB),), -10.0)
        logits[preferred(token)] = 10.0
        for processor in processors:
            logits = processor(mx.array(history, dtype=mx.int32), logits)
        assert bool(mx.any(mx.isfinite(logits)).item())
        sampled = int(mx.argmax(logits).item())
        assert sampled == token
        grammar.accept_token(sampled)
        history.append(sampled)
    assert grammar.is_terminated


@requires_xgrammar
class TestGrammarThinkingBudget:
    """Thinking budgets must not inject tokens into whole-output grammars."""

    @pytest.fixture(scope="class")
    def compiler(self):
        return xgr.GrammarCompiler(
            xgr.TokenizerInfo(
                _BUDGET_VOCAB, xgr.VocabType.RAW, stop_token_ids=[_BUDGET_STOP]
            )
        )

    @pytest.mark.parametrize(
        "schema",
        [
            {},
            {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
                "additionalProperties": False,
            },
        ],
    )
    @pytest.mark.parametrize(
        "kwargs, reasoning",
        [
            ({}, "Check."),
            ({"reasoning_effort": "high"}, ""),
            ({"enable_thinking": False}, None),
            ({"reasoning_effort": "off"}, None),
            ({"enable_thinking": False, "reasoning_effort": "high"}, None),
            ({"reasoning_effort": "none"}, None),
        ],
    )
    def test_qwen4_answer_starts_without_padding(
        self, compiler, schema, kwargs, reasoning
    ):
        engine = SimpleNamespace(model_type="qwen4_moe", grammar_compiler=compiler)
        response_format = (
            {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
            if schema
            else {"type": "json_object"}
        )
        compiled = _compile_grammar_for_request(
            engine,
            response_format=response_format,
            chat_template_kwargs=kwargs,
            reasoning_parser=_grammar_reasoning_parser(engine, None),
        )
        matcher = xgr.GrammarMatcher(compiled)
        if reasoning is not None:
            assert matcher.accept_string(reasoning)
            assert matcher.accept_token(_THINK_END)
        assert matcher.accept_string('{"n":')
        assert not matcher.accept_string("not JSON")
        if schema:
            assert not matcher.accept_string('"wrong type"')
        assert matcher.accept_string("791}")
        assert matcher.accept_token(_BUDGET_STOP)
        assert matcher.is_terminated()
        assert getattr(compiled, "_omlx_has_thinking_phase", False) is (
            reasoning is not None
        )
        assert not getattr(compiled, "_omlx_thinking_phase_optional", False)

        matcher = xgr.GrammarMatcher(compiled)
        assert not matcher.accept_token(_THINK_START)
        if reasoning is not None:
            assert matcher.accept_token(_THINK_END)
        assert matcher.accept_string('\n\n{"n":791}')
        assert matcher.accept_token(_BUDGET_STOP)
        assert matcher.is_terminated()

    @pytest.mark.parametrize("effort", [None, "none"])
    def test_mistral5_reasoning_precedes_the_answer(self, compiler, effort):
        engine = SimpleNamespace(model_type="mistral_large5", grammar_compiler=compiler)
        compiled = _compile_grammar_for_request(
            engine,
            response_format={"type": "json_object"},
            chat_template_kwargs=merge_reasoning_effort_chat_template_kwargs(
                None, effort
            ),
            reasoning_parser=_grammar_reasoning_parser(engine, None),
        )

        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_token(_M5_THINK_START)
        assert not matcher.accept_token(_M5_THINK_START)
        assert matcher.accept_string("Check.")
        assert matcher.accept_token(_M5_THINK_END)
        assert matcher.accept_string('{"n":791}')
        assert matcher.accept_token(_BUDGET_STOP)
        assert matcher.is_terminated()

        matcher = xgr.GrammarMatcher(compiled)
        assert matcher.accept_string('{"n":791}')
        assert matcher.accept_token(_BUDGET_STOP)
        assert matcher.is_terminated()

    @pytest.mark.parametrize(
        "expected",
        [[*b"abc"], [_M5_THINK_START, _M5_THINK_END, *b"abc"]],
    )
    def test_mistral5_budget_waits_for_the_opener(self, compiler, expected):
        compiled = _compile_with_structural_tag(
            compiler, {"type": "regex", "pattern": "abc"}, "mistral_large5", {}
        )
        _sample_through(
            _budget_processors(
                compiled, think_end=_M5_THINK_END, think_start=_M5_THINK_START
            ),
            [*expected, _BUDGET_STOP],
            preferred=lambda token: ord("x") if token == _M5_THINK_END else token,
        )

    @pytest.mark.parametrize("thinking", [False, True])
    def test_qwen4_budget_close_needs_no_padding(self, compiler, thinking):
        engine = SimpleNamespace(model_type="qwen4_moe", grammar_compiler=compiler)
        compiled = _compile_grammar_for_request(
            engine,
            structured_outputs={"regex": "abc"},
            chat_template_kwargs={"enable_thinking": thinking},
            reasoning_parser=_grammar_reasoning_parser(engine, None),
        )
        prefix = [_THINK_END] if thinking else []
        _sample_through(
            _budget_processors(compiled),
            [*prefix, *b"abc", _BUDGET_STOP],
            preferred=lambda token: ord("x") if token == _THINK_END else token,
        )

    @pytest.mark.parametrize(
        "fmt, expected",
        [
            ({"type": "grammar", "grammar": 'root ::= "abc"'}, "abc"),
            ({"type": "regex", "pattern": "abc"}, "abc"),
            (
                {
                    "type": "json_schema",
                    "json_schema": {
                        "type": "object",
                        "properties": {"answer": {"const": "yes"}},
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                },
                '{"answer":"yes"}',
            ),
        ],
    )
    def test_bare_grammar_skips_budget(self, compiler, fmt, expected):
        processors = _budget_processors(_compile_bare_grammar(compiler, fmt))
        assert not _has_budget(processors)
        _sample_through(processors, [*expected.encode(), _BUDGET_STOP])

    @pytest.mark.parametrize("reasoning", [False, True])
    def test_structural_grammar_accepts_budget_close(self, compiler, reasoning):
        compiled = _compile_with_structural_tag(
            compiler,
            {"type": "regex", "pattern": "abc"},
            "qwen_3_5",
            {"enable_thinking": reasoning},
        )
        expected = [_THINK_END, ord("\n"), ord("\n")] if reasoning else []
        # The model prefers to keep reasoning; the budget must force the close.
        _sample_through(
            _budget_processors(compiled),
            [*expected, *b"abc", _BUDGET_STOP],
            preferred=lambda token: ord("x") if token == _THINK_END else token,
        )

    # Qwen3 leaves <think> to the model; Qwen3.5 puts it at the end of the prompt.
    @pytest.mark.parametrize("opener", [[_THINK_START], []])
    def test_open_reasoning_accepts_model_opener(self, compiler, opener):
        compiled = _compile_with_structural_tag(
            compiler, {"type": "regex", "pattern": "abc"}, "qwen_3", None
        )
        matcher = xgr.GrammarMatcher(compiled)
        for token in [*opener, *b"x", _THINK_END, *b"\n\nabc", _BUDGET_STOP]:
            assert matcher.accept_token(token), _BUDGET_VOCAB[token]
        assert matcher.is_terminated()

    def test_minimax_m3_budget_close_starts_output(self, compiler):
        compiled = _compile_with_structural_tag(
            compiler,
            {"type": "regex", "pattern": "abc"},
            "minimax_m3",
            {"enable_thinking": True},
        )
        _sample_through(
            _budget_processors(compiled, think_end=_MM_THINK_END),
            [_MM_THINK_END, *b"abc", _BUDGET_STOP],
            preferred=lambda token: ord("x") if token == _MM_THINK_END else token,
        )

    # The adaptive prompt leaves <mm:think> to the model, so the budget must not
    # count, or force a close into, an answer that skips reasoning.
    @pytest.mark.parametrize(
        "expected",
        [[*b"abc"], [_MM_THINK_START, _MM_THINK_END, *b"abc"]],
    )
    def test_minimax_m3_adaptive_budget_waits_for_opener(self, compiler, expected):
        compiled = _compile_with_structural_tag(
            compiler, {"type": "regex", "pattern": "abc"}, "minimax_m3", {}
        )
        _sample_through(
            _budget_processors(
                compiled, think_end=_MM_THINK_END, think_start=_MM_THINK_START
            ),
            [*expected, _BUDGET_STOP],
            preferred=lambda token: ord("x") if token == _MM_THINK_END else token,
        )

    @pytest.mark.parametrize(
        "expected",
        [
            [_INK_MODEL, _INK_TEXT, *b"abc", _INK_END],
            [
                _INK_MODEL,
                _INK_THINKING,
                _INK_END,
                _INK_MODEL,
                _INK_TEXT,
                *b"abc",
                _INK_END,
            ],
        ],
    )
    def test_inkling2_budget_close_opens_the_text_block(self, compiler, expected):
        compiled = _compile_with_structural_tag(
            compiler, {"type": "regex", "pattern": "abc"}, "inkling2", {}
        )
        first_end = iter([True] if _INK_THINKING in expected else [])
        _sample_through(
            _budget_processors(
                compiled,
                think_end=_INK_END,
                think_start=_INK_THINKING,
                trailing=[_INK_MODEL, _INK_TEXT],
            ),
            [*expected, _BUDGET_STOP],
            preferred=lambda token: (
                ord("x") if token == _INK_END and next(first_end, False) else token
            ),
        )

    @pytest.mark.parametrize(
        "ct_kwargs, output",
        [
            # The default adaptive prompt has no opener; the model may think or not.
            ({}, [_MM_THINK_START, *b"x", _MM_THINK_END, *b"abc"]),
            ({}, [*b"abc"]),
            (
                {"thinking_mode": "adaptive", "enable_thinking": True},
                [_MM_THINK_END, *b"abc"],
            ),
            # The enabled prompt ends with <mm:think>; disabled ends with </mm:think>.
            ({"enable_thinking": True}, [*b"x", _MM_THINK_END, *b"abc"]),
            ({"thinking_mode": "disabled", "enable_thinking": True}, [*b"abc"]),
        ],
    )
    def test_minimax_m3_grammar_follows_template_thinking_mode(
        self, compiler, ct_kwargs, output
    ):
        compiled = _compile_with_structural_tag(
            compiler, {"type": "regex", "pattern": "abc"}, "minimax_m3", ct_kwargs
        )
        matcher = xgr.GrammarMatcher(compiled)
        for token in [*output, _BUDGET_STOP]:
            assert matcher.accept_token(token), _BUDGET_VOCAB[token]
        assert matcher.is_terminated()

    def test_unconstrained_output_keeps_budget(self):
        assert _has_budget(_budget_processors(None))

    def test_unconstrained_output_keeps_template_trailing_tokens(self):
        processors = _budget_processors(
            None,
            template_close_pattern=([ord("\n")], [ord("\n"), ord("\n")]),
        )
        budget = next(p for p in processors if isinstance(p, ThinkingBudgetProcessor))
        assert budget._force_sequence == [ord("\n"), _THINK_END, ord("\n"), ord("\n")]

    @pytest.mark.parametrize(
        "structured_outputs",
        [
            {"regex": "abc"},
            {"choice": ["abc", "def"]},
            {"grammar": 'root ::= "abc"'},
        ],
    )
    def test_qwen4_template_trailing_newlines_omitted_under_grammar(
        self, compiler, structured_outputs
    ):
        engine = SimpleNamespace(model_type="qwen4_moe", grammar_compiler=compiler)
        compiled = _compile_grammar_for_request(
            engine,
            structured_outputs=structured_outputs,
            chat_template_kwargs={"enable_thinking": True},
            reasoning_parser=_grammar_reasoning_parser(engine, None),
        )
        processors = _budget_processors(
            compiled,
            template_close_pattern=([ord("\n")], [ord("\n"), ord("\n")]),
        )
        _sample_through(
            processors,
            [ord("\n"), _THINK_END, *b"abc", _BUDGET_STOP],
            preferred=lambda token: (
                ord("x") if token in (ord("\n"), _THINK_END) else token
            ),
        )

    def test_minimax_m3_template_trailing_newlines_omitted_under_grammar(
        self, compiler
    ):
        compiled = _compile_with_structural_tag(
            compiler,
            {"type": "regex", "pattern": "abc"},
            "minimax_m3",
            {"enable_thinking": True},
        )
        processors = _budget_processors(
            compiled,
            think_end=_MM_THINK_END,
            template_close_pattern=([ord("\n")], [ord("\n"), ord("\n")]),
        )
        _sample_through(
            processors,
            [ord("\n"), _MM_THINK_END, *b"abc", _BUDGET_STOP],
            preferred=lambda token: (
                ord("x") if token in (ord("\n"), _MM_THINK_END) else token
            ),
        )

    @pytest.mark.parametrize(
        "template_close_pattern, prefix",
        [
            ((None, [ord("\n")]), [_THINK_END]),
            (([ord("\n")], [ord("\n")]), [ord("\n"), _THINK_END]),
        ],
    )
    def test_single_newline_template_trailing_omitted_under_grammar(
        self, compiler, template_close_pattern, prefix
    ):
        compiled = _compile_with_structural_tag(
            compiler,
            {"type": "regex", "pattern": "abc"},
            "glm_4_7",
            {"enable_thinking": True},
        )
        processors = _budget_processors(
            compiled,
            template_close_pattern=template_close_pattern,
        )
        _sample_through(
            processors,
            [*prefix, *b"abc", _BUDGET_STOP],
            preferred=lambda token: (
                ord("x") if token in (ord("\n"), _THINK_END) else token
            ),
        )

    @pytest.mark.parametrize("parser", ["qwen_3", "qwen_3_5"])
    def test_qwen3_and_35_builtin_newlines_emitted_with_template_pattern(
        self, compiler, parser
    ):
        compiled = _compile_with_structural_tag(
            compiler,
            {"type": "regex", "pattern": "abc"},
            parser,
            {"enable_thinking": True},
        )
        processors = _budget_processors(
            compiled,
            template_close_pattern=([ord("\n")], [ord("\n"), ord("\n")]),
        )
        budget = next(p for p in processors if isinstance(p, ThinkingBudgetProcessor))
        assert budget._force_sequence == [ord("\n"), _THINK_END]
        # Leading \n is forced before </think>; \n\n after </think> comes from the
        # builtin structural tag rather than ThinkingBudgetProcessor.
        steps = iter(range(100))
        _sample_through(
            processors,
            [ord("\n"), _THINK_END, ord("\n"), ord("\n"), *b"abc", _BUDGET_STOP],
            preferred=lambda token: ord("x") if next(steps) < 2 else token,
        )

    def test_inkling2_parser_trailing_preserved_over_template_pattern(self, compiler):
        compiled = _compile_with_structural_tag(
            compiler, {"type": "regex", "pattern": "abc"}, "inkling2", {}
        )
        expected = [
            _INK_MODEL,
            _INK_THINKING,
            ord("\n"),
            _INK_END,
            _INK_MODEL,
            _INK_TEXT,
            *b"abc",
            _INK_END,
        ]
        processors = _budget_processors(
            compiled,
            think_end=_INK_END,
            think_start=_INK_THINKING,
            trailing=[_INK_MODEL, _INK_TEXT],
            template_close_pattern=([ord("\n")], [ord("\n"), ord("\n")]),
        )
        budget = next(p for p in processors if isinstance(p, ThinkingBudgetProcessor))
        assert budget._force_sequence == [ord("\n"), _INK_END, _INK_MODEL, _INK_TEXT]
        forced_steps = {2, 3, 4, 5}
        steps = iter(range(len(expected) + 1))
        _sample_through(
            processors,
            [*expected, _BUDGET_STOP],
            preferred=lambda token: ord("x") if next(steps) in forced_steps else token,
        )

    def test_k2_tool_grammar_keeps_budget(self, compiler):
        compiled = compile_tool_grammar(compiler, [{"function": {"name": "read_file"}}])
        assert _has_budget(_budget_processors(compiled))

    def test_reasoning_marker_does_not_leak_through_compiler_cache(self, compiler):
        fmt = {"type": "regex", "pattern": "abc"}
        for reasoning in (True, False, True):
            compiled = _compile_with_structural_tag(
                compiler, fmt, "qwen_3_5", {"enable_thinking": reasoning}
            )
            assert _has_budget(_budget_processors(compiled)) == reasoning
        tag = xgr.get_builtin_structural_tag("qwen_3_5", reasoning=True).model_dump()
        assert _patch_output_format(tag, fmt)
        raw = compiler.compile_structural_tag(tag)
        assert not _has_budget(_budget_processors(raw))


# =========================================================================
# GrammarConstraintProcessor.advance (batched mode)
# =========================================================================


class TestGrammarProcessorAdvance:
    """Tests for the advance() method used in batched bitmask filling."""

    @pytest.fixture()
    def compiler(self):
        xgr = pytest.importorskip("xgrammar")
        vocab = [f"<tok_{i}>" for i in range(256)]
        vocab[0] = "<unk>"
        vocab[ord("a")] = "a"
        vocab[ord("b")] = "b"
        ti = xgr.TokenizerInfo(vocab)
        return xgr.GrammarCompiler(ti), len(vocab)

    def test_advance_returns_true_on_first_call(self, compiler):
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vs = compiler
        proc = GrammarConstraintProcessor(comp.compile_grammar('root ::= "ab"'), vs)
        assert proc.advance(mx.array([])) is True

    def test_advance_accepts_token(self, compiler):
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vs = compiler
        proc = GrammarConstraintProcessor(comp.compile_grammar('root ::= "ab"'), vs)
        proc.advance(mx.array([]))
        assert proc.advance(mx.array([ord("a")])) is True

    def test_advance_returns_false_when_terminated(self, compiler):
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vs = compiler
        proc = GrammarConstraintProcessor(comp.compile_grammar('root ::= "a"'), vs)
        proc.advance(mx.array([]))
        proc.advance(mx.array([ord("a")]))
        assert proc.is_terminated or proc.advance(mx.array([ord("a")])) is True

    def test_advance_then_batch_fill(self, compiler):
        """advance + batch_fill_next_token_bitmask produces correct mask."""
        xgr = pytest.importorskip("xgrammar")
        from omlx.api.grammar import GrammarConstraintProcessor

        comp, vs = compiler

        proc1 = GrammarConstraintProcessor(comp.compile_grammar('root ::= "a"'), vs)
        proc2 = GrammarConstraintProcessor(comp.compile_grammar('root ::= "b"'), vs)

        proc1.advance(mx.array([]))
        proc2.advance(mx.array([]))

        bitmask_width = (vs + 31) // 32
        bitmask = np.full((2, bitmask_width), -1, dtype=np.int32)
        batch_matcher = xgr.BatchGrammarMatcher()
        batch_matcher.batch_fill_next_token_bitmask(
            [proc1.matcher, proc2.matcher],
            bitmask,
        )

        def is_allowed(bm_row, token_id):
            word = bm_row[token_id // 32]
            return bool(word & (1 << (token_id % 32)))

        assert is_allowed(bitmask[0], ord("a")), "proc1 should allow 'a'"
        assert not is_allowed(bitmask[0], ord("b")), "proc1 should not allow 'b'"
        assert is_allowed(bitmask[1], ord("b")), "proc2 should allow 'b'"
        assert not is_allowed(bitmask[1], ord("a")), "proc2 should not allow 'a'"

    def test_matcher_property(self, compiler):
        from omlx.api.grammar import GrammarConstraintProcessor

        xgr = pytest.importorskip("xgrammar")
        comp, vs = compiler
        proc = GrammarConstraintProcessor(comp.compile_grammar('root ::= "x"'), vs)
        assert isinstance(proc.matcher, xgr.GrammarMatcher)


# =========================================================================
# _get_model_vocab_size
# =========================================================================


class TestGetModelVocabSize:
    """Tests for Scheduler._get_model_vocab_size."""

    @staticmethod
    def _call(model):
        from omlx.scheduler import Scheduler

        sched = MagicMock()
        sched.model = model
        return Scheduler._get_model_vocab_size(sched)

    def test_from_config_attr(self):
        model = SimpleNamespace(config=SimpleNamespace(vocab_size=32000))
        assert self._call(model) == 32000

    def test_from_args_attr(self):
        model = SimpleNamespace(args=SimpleNamespace(vocab_size=128256))
        assert self._call(model) == 128256

    def test_from_nested_text_config_dict(self):
        model = SimpleNamespace(
            args=SimpleNamespace(text_config={"vocab_size": 151936}),
        )
        assert self._call(model) == 151936

    def test_returns_none_when_unavailable(self):
        model = MagicMock(spec=[])
        assert self._call(model) is None


class TestListGrammarParsers:
    """Tests for GET /admin/api/grammar/parsers endpoint."""

    @pytest.fixture()
    def client(self):
        from fastapi import FastAPI
        from starlette.testclient import TestClient
        from omlx.admin.auth import require_admin
        from omlx.admin.routes import router

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[require_admin] = lambda: True
        yield TestClient(app)
        app.dependency_overrides.clear()

    def test_returns_list_from_xgrammar(self, client):
        pytest.importorskip("xgrammar")
        resp = client.get("/admin/api/grammar/parsers")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) > 0
        for item in data:
            assert "value" in item
            assert "label" in item
            assert "models" in item
            assert isinstance(item["models"], list)

    def test_returns_empty_when_xgrammar_unavailable(self, client):
        with patch.dict(
            "sys.modules",
            {"xgrammar": None, "xgrammar.builtin_structural_tag": None},
        ):
            resp = client.get("/admin/api/grammar/parsers")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_returns_empty_when_xgrammar_native_binding_fails(self, client):
        # Reproduces the symptom in jundot/omlx#1005: the macOS arm64 wheel's
        # libxgrammar_bindings.dylib fails to load, so calling into xgrammar
        # raises RuntimeError rather than ImportError. The route must still
        # return [] cleanly rather than 500.
        def boom():
            raise RuntimeError(
                "Cannot find library: "
                "libxgrammar_bindings.dylib, libxgrammar_bindings.so"
            )

        fake_registry_module = SimpleNamespace(_structural_tag_registry=boom)
        fake_xgrammar = SimpleNamespace(
            get_builtin_structural_tag_supported_models=boom,
            builtin_structural_tag=fake_registry_module,
        )
        # When tvm_ffi can't find the binding, even importing the registry
        # submodule blows up; simulate that by removing it from sys.modules
        # and forcing the helper call itself to fail.
        with patch.dict(
            "sys.modules",
            {
                "xgrammar": fake_xgrammar,
                "xgrammar.builtin_structural_tag": None,
            },
        ):
            resp = client.get("/admin/api/grammar/parsers")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_uses_registry_api_when_available(self, client):
        # xgrammar 0.1.34+ dropped get_builtin_structural_tag_supported_models
        # in favor of a per-model registry. The route must enumerate the
        # registry and parse "Supported models:" from each function's
        # docstring. Without this path, qwen3_6 / gemma4 / deepseek_v4 are
        # invisible to the admin UI.
        def fake_qwen3_6_fn():
            """Get Qwen 3.6 style structural tag format.

            Supported models:

            - Qwen3.6
            """

        def fake_harmony_fn():
            """Get Harmony format.

            Supported models:

            - gpt-oss
            """

        def fake_undocumented_fn():
            """No supported-models block here."""

        fake_registry = {
            "qwen3_6": fake_qwen3_6_fn,
            "harmony": fake_harmony_fn,
            "mystery": fake_undocumented_fn,
        }
        fake_submodule = SimpleNamespace(_structural_tag_registry=fake_registry)
        fake_xgrammar = SimpleNamespace(builtin_structural_tag=fake_submodule)

        with patch.dict(
            "sys.modules",
            {
                "xgrammar": fake_xgrammar,
                "xgrammar.builtin_structural_tag": fake_submodule,
            },
        ):
            resp = client.get("/admin/api/grammar/parsers")
        assert resp.status_code == 200
        data = resp.json()
        assert {p["value"] for p in data} == {"qwen3_6", "harmony", "mystery"}
        by_value = {p["value"]: p for p in data}
        assert by_value["qwen3_6"]["models"] == ["Qwen3.6"]
        assert by_value["harmony"]["models"] == ["gpt-oss"]
        assert by_value["mystery"]["models"] == []

    def test_falls_back_to_legacy_helper_when_registry_missing(self, client):
        # xgrammar 0.1.32–0.1.33 path: registry submodule doesn't exist,
        # but the old helper does.
        def fake_supported():
            return {
                "qwen": ["Qwen3"],
                "harmony": ["gpt-oss"],
            }

        fake_xgrammar = SimpleNamespace(
            get_builtin_structural_tag_supported_models=fake_supported,
        )
        with patch.dict(
            "sys.modules",
            {
                "xgrammar": fake_xgrammar,
                "xgrammar.builtin_structural_tag": None,
            },
        ):
            resp = client.get("/admin/api/grammar/parsers")
        assert resp.status_code == 200
        data = resp.json()
        by_value = {p["value"]: p for p in data}
        assert by_value["qwen"]["models"] == ["Qwen3"]
        assert by_value["harmony"]["models"] == ["gpt-oss"]


class TestToolCallGrammarAlternative:
    """Tests for combining tools with structured_outputs / response_format."""

    def test_with_tool_call_alternative_shape(self):
        from omlx.api.grammar import with_tool_call_alternative

        fmt = {"type": "json_schema", "json_schema": {"type": "object"}}
        wrapped = with_tool_call_alternative(fmt, "<tool_call>", "</tool_call>")
        assert wrapped["type"] == "or"
        assert wrapped["elements"][0] is fmt
        assert wrapped["elements"][1]["type"] == "sequence"

    @requires_xgrammar
    def test_bare_or_grammar_accepts_json_and_tool_call_rejects_plain_text(self):
        from omlx.api.grammar import with_tool_call_alternative

        vocab = [
            "<unk>",
            "<s>",
            "</s>",
            "{",
            "}",
            '"',
            ":",
            "a",
            "1",
            " ",
            "\n",
            "<tool_call>",
            "</tool_call>",
            "x",
            "hello",
        ]
        tinfo = xgr.TokenizerInfo(vocab, vocab_size=len(vocab), stop_token_ids=[2])
        compiler = xgr.GrammarCompiler(tinfo)
        schema_fmt = {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
            },
        }
        or_fmt = with_tool_call_alternative(schema_fmt, "<tool_call>", "</tool_call>")
        compiled = _compile_bare_grammar(compiler, or_fmt)
        assert compiled is not None

        def accepts(text: str) -> bool:
            matcher = xgr.GrammarMatcher(compiled)
            return matcher.accept_string(text) and matcher.accept_token(2)

        assert accepts('{"a":1}') is True
        assert accepts("<tool_call>x</tool_call>") is True
        assert accepts("\n<tool_call>x</tool_call>") is True
        assert accepts("hello") is False

    def test_grammar_tool_markers_skips_separate_tool_message_parsers(self):
        from omlx.server import _SEPARATE_TOOL_MESSAGE_PARSERS, _grammar_tool_markers

        tok = SimpleNamespace(
            tool_call_start="<tool_call>", tool_call_end="</tool_call>"
        )
        engine = _make_engine(tokenizer=tok)
        assert _grammar_tool_markers(engine, None) == ("<tool_call>", "</tool_call>")
        assert _grammar_tool_markers(engine, "qwen_3") == (
            "<tool_call>",
            "</tool_call>",
        )
        for parser in _SEPARATE_TOOL_MESSAGE_PARSERS:
            assert _grammar_tool_markers(engine, parser) is None

    def test_compile_grammar_for_request_wraps_when_tools_and_markers_exist(self):
        tok = SimpleNamespace(
            tool_call_start="<tool_call>", tool_call_end="</tool_call>"
        )
        compiler = MagicMock()
        compiler.compile_structural_tag.return_value = "compiled-or"
        engine = _make_engine(grammar_compiler=compiler, tokenizer=tok)

        result = _compile_grammar_for_request(
            engine,
            response_format={"type": "json_object"},
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
        assert result == "compiled-or"
        tag_arg = compiler.compile_structural_tag.call_args.args[0]
        assert tag_arg["format"]["type"] == "or"

    def test_compile_grammar_for_request_degrades_response_format_when_no_markers(self):
        tok = SimpleNamespace(tool_call_start=None, tool_call_end=None)
        compiler = MagicMock()
        engine = _make_engine(grammar_compiler=compiler, tokenizer=tok)

        result = _compile_grammar_for_request(
            engine,
            response_format={"type": "json_object"},
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        )
        assert result is None
        compiler.compile_builtin_json_grammar.assert_not_called()

    def test_json_instruction_for_request_allows_tools_when_present(self):
        from omlx.api.tool_calling import build_json_system_prompt
        from omlx.server import _json_instruction_for_request

        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "weather_report",
                "description": "Structured weather summary",
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
        with_tools = _json_instruction_for_request(rf, tools=[{"type": "function"}])
        without_tools = build_json_system_prompt(rf, tools_available=False)
        assert with_tools is not None
        assert "tools" in with_tools.lower()
        assert "Structured weather summary" in with_tools
        assert without_tools is not None
        assert "tools" not in without_tools.lower()


async def _run_with_heartbeat(coro):
    import asyncio

    ticks = 0
    done = asyncio.Event()

    async def heartbeat():
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.005)
            ticks += 1

    hb = asyncio.create_task(heartbeat())
    try:
        result = await coro
    finally:
        done.set()
        await hb
    return result, ticks


class TestGrammarOffload:
    """Event-loop responsiveness and behavioral equivalence for offloaded grammar compilation."""

    @pytest.mark.asyncio
    async def test_prepare_structured_output_offloads_slow_json_schema(self):
        import threading
        import time
        from unittest.mock import AsyncMock

        from omlx.server import _prepare_structured_output

        loop_thread = threading.get_ident()
        worker_threads: list[int] = []
        sentinel = object()

        def slow_compile(_schema_str, **_kwargs):
            worker_threads.append(threading.get_ident())
            time.sleep(0.1)
            return sentinel

        compiler = SimpleNamespace(compile_json_schema=slow_compile)
        engine = SimpleNamespace(
            start=AsyncMock(),
            is_diffusion_model=False,
            grammar_compiler=compiler,
            tokenizer=SimpleNamespace(think_start=None, think_end=None),
            model_type="qwen3",
        )

        result, ticks = await _run_with_heartbeat(
            _prepare_structured_output(
                engine,
                [{"role": "user", "content": "hi"}],
                structured_outputs={
                    "json": {"type": "object", "properties": {"a": {"type": "string"}}}
                },
            )
        )
        _messages, compiled, _native_rf, _warning, _rp = result
        assert compiled is sentinel
        assert ticks >= 10
        assert worker_threads and worker_threads[0] != loop_thread

    @pytest.mark.asyncio
    async def test_completions_endpoint_offloads_slow_grammar(self, monkeypatch):
        import time
        from unittest.mock import AsyncMock

        import httpx

        from omlx import server as srv
        from omlx.engine.base import GenerationOutput
        from omlx.server import ServerState

        compiled = object()

        def slow_compile_grammar(_gbnf):
            time.sleep(0.1)
            return compiled

        engine = MagicMock()
        engine.is_diffusion_model = False
        engine.grammar_compiler = SimpleNamespace(compile_grammar=slow_compile_grammar)
        engine.count_completion_tokens = MagicMock(return_value=4)
        engine.preflight_completion = AsyncMock()
        engine.generate = AsyncMock(
            return_value=GenerationOutput(
                text="yes", finished=True, finish_reason="stop"
            )
        )
        pool = MagicMock()
        pool.preload_pinned_models = AsyncMock()
        pool.check_ttl_expirations = AsyncMock()
        pool.shutdown = AsyncMock()
        pool.get_entry.return_value = None
        state = ServerState()
        state.engine_pool = pool
        monkeypatch.setattr(srv, "_server_state", state)
        monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
        monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
        monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
        monkeypatch.setattr(srv, "validate_context_window", MagicMock())
        monkeypatch.setitem(
            srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
        )

        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response, ticks = await _run_with_heartbeat(
                client.post(
                    "/v1/completions",
                    json={
                        "model": "test-model",
                        "prompt": "Answer:",
                        "grammar": 'root ::= "yes" | "no"',
                    },
                )
            )

        assert response.status_code == 200, response.text
        assert ticks >= 10
        assert engine.generate.call_args.kwargs["compiled_grammar"] is compiled

    @pytest.mark.asyncio
    async def test_plain_text_skips_to_thread_and_grammar_compiler(self):
        from unittest.mock import AsyncMock

        from omlx.server import _compile_grammar_off_loop, _prepare_structured_output

        class NoGrammarEngine:
            is_diffusion_model = False
            start = AsyncMock()

            @property
            def grammar_compiler(self):
                raise AssertionError("plain text must not access grammar_compiler")

        engine = NoGrammarEngine()
        with patch(
            "omlx.server.asyncio.to_thread", new_callable=AsyncMock
        ) as mock_to_thread:
            assert await _compile_grammar_off_loop(engine) is None
            _msgs, compiled, _native, warning, _rp = await _prepare_structured_output(
                engine, [{"role": "user", "content": "plain text"}]
            )

        assert compiled is None
        assert warning is None
        mock_to_thread.assert_not_called()

    @pytest.mark.asyncio
    async def test_structured_outputs_error_and_unavailable_raise_http_400(self):
        from unittest.mock import AsyncMock

        from fastapi import HTTPException

        from omlx.server import _prepare_structured_output

        unavailable = SimpleNamespace(
            start=AsyncMock(),
            is_diffusion_model=False,
            grammar_compiler=None,
            tokenizer=SimpleNamespace(think_start=None, think_end=None),
            model_type="qwen3",
        )
        with pytest.raises(HTTPException) as exc_unavail:
            await _prepare_structured_output(
                unavailable,
                [{"role": "user", "content": "hi"}],
                structured_outputs={"regex": r"\d+"},
            )
        assert exc_unavail.value.status_code == 400

        failing_compiler = SimpleNamespace(
            compile_json_schema=MagicMock(side_effect=ValueError("invalid schema"))
        )
        failing = SimpleNamespace(
            start=AsyncMock(),
            is_diffusion_model=False,
            grammar_compiler=failing_compiler,
            tokenizer=SimpleNamespace(think_start=None, think_end=None),
            model_type="qwen3",
        )
        with pytest.raises(HTTPException) as exc_invalid:
            await _prepare_structured_output(
                failing,
                [{"role": "user", "content": "hi"}],
                structured_outputs={"json": {"type": "object"}},
            )
        assert exc_invalid.value.status_code == 400
        assert "Grammar compilation error" in exc_invalid.value.detail

    @pytest.mark.asyncio
    async def test_response_format_degrades_to_prompt_injection_when_compiler_none(
        self,
    ):
        from unittest.mock import AsyncMock

        from omlx.server import _prepare_structured_output

        engine = SimpleNamespace(
            start=AsyncMock(),
            is_diffusion_model=False,
            grammar_compiler=None,
            tokenizer=SimpleNamespace(think_start=None, think_end=None),
            model_type="qwen3",
        )
        messages = [{"role": "user", "content": "Give JSON"}]
        updated_messages, compiled, _native, warning, _rp = (
            await _prepare_structured_output(
                engine,
                messages,
                response_format={"type": "json_object"},
            )
        )
        assert compiled is None
        assert warning is not None
        assert updated_messages != messages
        assert any(
            "json" in str(m.get("content", "")).lower() for m in updated_messages
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_partial", [False, True])
    async def test_qwen4_exp_grammar_reasoning_parser_and_partial_thinking(
        self, is_partial
    ):
        from unittest.mock import AsyncMock

        from omlx.server import _grammar_reasoning_parser, _prepare_structured_output

        engine = SimpleNamespace(
            start=AsyncMock(),
            is_diffusion_model=False,
            grammar_compiler=object(),
            tokenizer=SimpleNamespace(think_start=None, think_end=None),
            model_type="qwen4_exp",
        )
        assert _grammar_reasoning_parser(engine, None) == "qwen_3_5"
        assert _grammar_reasoning_parser(engine, "custom") == "custom"

        captured: dict[str, object] = {}

        async def _fake_compile(*args, **kwargs):
            captured.update(kwargs)
            return "compiled"

        with patch("omlx.server._compile_grammar_off_loop", side_effect=_fake_compile):
            _msgs, compiled, _native, _warn, rp = await _prepare_structured_output(
                engine,
                [{"role": "user", "content": "hi"}],
                response_format={"type": "json_object"},
                merged_ct_kwargs={"enable_thinking": True},
                is_partial=is_partial,
            )
        assert compiled == "compiled"
        assert rp == "qwen_3_5"
        if is_partial:
            assert captured["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert captured["chat_template_kwargs"] == {"enable_thinking": True}
