"""Gemma 4 coverage.

Gemma 4 is deliberately absent from the shared barrage in ``conftest.py``:
that matrix asserts byte-exact agreement with ``apply_chat_template``, and
``Gemma4Renderer`` diverges from the canonical template on purpose
(generation-order segments, an empty thought prefill on every model turn,
no rendered thinking — see ``renderers/gemma4.py``). Parity is asserted
here instead, against the training template the renderer ships alongside
itself, which is what goes into a merged checkpoint.

What this file pins: the compact schema / argument serialization against
the *canonical* template's own Jinja macros (the one place the two agree
byte-for-byte), the emit → parse round trip, and the loss-mask boundaries
that decide which tokens an SFT run is supervised on.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pytest
from renderers import Gemma4RendererConfig, create_renderer
from renderers.base import ToolCallParseStatus, build_training_sample, load_tokenizer
from renderers.gemma4 import (
    ESC,
    format_argument,
    format_function_declaration,
    format_tool_call_arguments,
    format_tool_response_body,
    parse_arguments,
)

_MODEL = "google/gemma-4-26B-A4B-it"

_TRAINING_TEMPLATE = Path(__file__).resolve().parents[1] / "renderers" / "gemma4_training_template.jinja"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": "Search the corpus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The query",
                        "minLength": 1,
                    },
                    "filter_by": {
                        "type": "array",
                        "description": "Ids to filter by",
                        "items": {"type": "string"},
                    },
                    "filter_mode": {
                        "type": "string",
                        "description": "How to filter",
                        "enum": ["include", "exclude"],
                        "default": "include",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_ranking",
            "description": "Submit the final ranking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chunks": {
                        "type": "array",
                        "description": "Ranked chunks",
                        "items": {
                            "type": "object",
                            "properties": {
                                "chunk_id": {"type": "string", "description": "id"},
                                "score": {"type": "integer", "description": "rank"},
                            },
                            "required": ["chunk_id"],
                        },
                    },
                    "nullable_note": {
                        "type": "string",
                        "description": "note",
                        "nullable": True,
                    },
                },
                "required": ["chunks"],
            },
        },
    },
]

CONVERSATION = [
    {"role": "system", "content": "  You are a search agent.\n\n  "},
    {"role": "user", "content": "Find papers on sparse attention."},
    {
        "role": "assistant",
        "content": "I'll start with a broad search.",
        "tool_calls": [
            {
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "search_corpus",
                    "arguments": {"query": "sparse attention", "filter_by": ["a", "b"]},
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "chunk-1: sparse attention"},
    {"role": "user", "content": "Now submit."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "type": "function",
                "id": "call_2",
                "function": {
                    "name": "submit_ranking",
                    "arguments": {"chunks": [{"chunk_id": "chunk-1", "score": 1}]},
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
]


@lru_cache(maxsize=1)
def _load():
    tokenizer = load_tokenizer(_MODEL)
    return tokenizer, create_renderer(tokenizer, Gemma4RendererConfig())


@pytest.fixture(scope="module")
def tokenizer():
    return _load()[0]


@pytest.fixture(scope="module")
def renderer():
    return _load()[1]


@pytest.fixture(scope="module")
def training_template():
    return _TRAINING_TEMPLATE.read_text()


def _canonical(tokenizer, messages, tools=None, **kwargs):
    """Render through the model's own (canonical) chat template."""
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, **kwargs)


def _between(text: str, open_marker: str, close_marker: str) -> list[str]:
    out = []
    cursor = 0
    while True:
        start = text.find(open_marker, cursor)
        if start < 0:
            return out
        end = text.find(close_marker, start)
        out.append(text[start + len(open_marker) : end])
        cursor = end + len(close_marker)


# ── Special tokens ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "token,expected_id",
    [
        ("<bos>", 2),
        ("<eos>", 1),
        ("<|turn>", 105),
        ("<turn|>", 106),
        ("<|channel>", 100),
        ("<channel|>", 101),
        ("<|tool>", 46),
        ("<tool|>", 47),
        ("<|tool_call>", 48),
        ("<tool_call|>", 49),
        ("<|tool_response>", 50),
        ("<tool_response|>", 51),
        ('<|"|>', 52),
    ],
)
def test_markers_are_single_tokens(tokenizer, token, expected_id):
    assert tokenizer.encode(token, add_special_tokens=False) == [expected_id]


def test_stop_tokens_match_generation_config(renderer):
    # generation_config.json ships eos_token_id [1, 106, 50].
    assert renderer.get_stop_token_ids() == [1, 106, 50]


# ── Serialization: byte-exact against the canonical Jinja macros ────────


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t["function"]["name"])
def test_tool_declaration_matches_canonical_template(tokenizer, tool):
    """``format_function_declaration`` ports the Jinja macro exactly.

    The declaration block is one of the places the training template and
    the canonical template agree byte-for-byte, so the canonical is a
    usable oracle for the schema serialization.
    """
    rendered = _canonical(tokenizer, [{"role": "user", "content": "hi"}], tools=[tool])
    declarations = _between(rendered, "<|tool>", "<tool|>")
    assert len(declarations) == 1
    assert format_function_declaration(tool) == declarations[0]


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "hello", "k": 5, "flag": True, "nothing": None},
        {"Zebra": 1, "apple": 2, "Banana": 3},
        {"ids": ["a", "b"], "nested": {"z": 1, "A": [True, False]}},
        {"empty_map": {}, "empty_list": [], "ratio": 1.5, "neg": -3},
        {},
    ],
)
def test_tool_call_arguments_match_canonical_template(tokenizer, arguments):
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "text",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {"name": "fn", "arguments": arguments},
                }
            ],
        },
    ]
    rendered = _canonical(tokenizer, messages)
    body = _between(rendered, "<|tool_call>", "<tool_call|>")[0]
    assert f"call:fn{{{format_tool_call_arguments(arguments)}}}" == body


@pytest.mark.parametrize("content", ["plain text", '{"json":"like"}', "", "a\nb\tc"])
def test_tool_response_matches_canonical_template(tokenizer, content):
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "t",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {"name": "fn", "arguments": {"a": 1}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    rendered = _canonical(tokenizer, messages)
    body = _between(rendered, "<|tool_response>", "<tool_response|>")[0]
    assert "response:fn{" + format_tool_response_body(content) + "}" == body


def test_dictsort_is_case_insensitive_and_stable():
    assert format_argument({"b": 1, "A": 2, "a": 3}, escape_keys=False) == "{A:2,a:3,b:1}"


def test_strings_use_the_escape_token_not_quotes():
    assert format_argument("hi") == f"{ESC}hi{ESC}"
    assert format_argument({"k": "v"}, escape_keys=False) == f"k:{ESC}v{ESC}".join("{}")


def test_literals_render_unquoted():
    assert format_argument(None) == "null"
    assert format_argument(True) == "true"
    assert format_argument(False) == "false"
    assert format_argument(7) == "7"


# ── Deserialization / round trip ────────────────────────────────────────


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "sparse attention", "k": 10},
        {"flag": True, "off": False, "missing": None},
        {"ids": ["a", "b"], "deep": {"x": [1, {"y": "z"}]}},
        {"empty_map": {}, "empty_list": [], "blank": ""},
        {"text": "commas, braces } and brackets ]"},
        {},
    ],
)
def test_arguments_round_trip(arguments):
    assert parse_arguments("{" + format_tool_call_arguments(arguments) + "}") == arguments


def test_parse_response_round_trips_content_and_tool_calls(renderer):
    """``parse(build(msg))`` recovers name, arguments and the visible text.

    Text alongside a tool call is legal and expected — 97.7% of the trained
    assistant turns carry both.
    """
    message = {
        "role": "assistant",
        "content": "Let me search for that.",
        "tool_calls": [
            {
                "type": "function",
                "id": "c1",
                "function": {
                    "name": "search_corpus",
                    "arguments": {"query": "hello", "filter_by": ["x"], "k": 3},
                },
            },
            {
                "type": "function",
                "id": "c2",
                "function": {"name": "grep", "arguments": {"pattern": "a,b}c"}},
            },
        ],
    }
    rendered = renderer.render([{"role": "user", "content": "q"}, message], tools=TOOLS)
    completion = [tid for tid, sampled in zip(rendered.token_ids, rendered.sampled_mask) if sampled]
    parsed = renderer.parse_response(completion, tools=TOOLS)

    assert parsed.content == "Let me search for that."
    assert [c.status for c in parsed.tool_calls] == [ToolCallParseStatus.OK] * 2
    assert [c.name for c in parsed.tool_calls] == ["search_corpus", "grep"]
    assert parsed.tool_calls[0].arguments == {
        "query": "hello",
        "filter_by": ["x"],
        "k": 3,
    }
    assert parsed.tool_calls[1].arguments == {"pattern": "a,b}c"}


def test_parse_response_flags_unclosed_tool_call(renderer, tokenizer):
    ids = tokenizer.encode('<|tool_call>call:fn{a:<|"|>b<|"|>', add_special_tokens=False)
    parsed = renderer.parse_response(ids)
    assert [c.status for c in parsed.tool_calls] == [ToolCallParseStatus.UNCLOSED_BLOCK]


def test_parse_response_flags_malformed_block(renderer, tokenizer):
    ids = tokenizer.encode("<|tool_call>garbage<tool_call|>", add_special_tokens=False)
    parsed = renderer.parse_response(ids)
    assert [c.status for c in parsed.tool_calls] == [ToolCallParseStatus.MALFORMED_STRUCTURE]


def test_parse_response_reads_a_thought_channel(renderer, tokenizer):
    ids = tokenizer.encode(
        "<|channel>thought\nweighing options\n<channel|>Here you go.",
        add_special_tokens=False,
    )
    parsed = renderer.parse_response(ids)
    assert parsed.reasoning_content == "weighing options"
    assert parsed.content == "Here you go."


# ── Structure ───────────────────────────────────────────────────────────


def test_every_model_turn_opens_with_an_empty_thought_prefill(renderer, tokenizer):
    text = tokenizer.decode(renderer.render_ids(CONVERSATION, tools=TOOLS), skip_special_tokens=False)
    assert text.count("<|turn>model\n<|channel>thought\n<channel|>") == 2
    assert "<|channel>thought\n<channel|>" in text
    # Thinking is never rendered, so no thought channel ever carries text.
    assert "thought\n" not in text.replace("<|channel>thought\n<channel|>", "")


def test_generation_prompt_after_tool_response_is_empty(renderer):
    """A model turn continues after a tool response: no header, no prefill."""
    history = CONVERSATION[:4]  # ends on a role:tool message
    assert renderer.render_ids(history, tools=TOOLS, add_generation_prompt=True) == renderer.render_ids(
        history, tools=TOOLS
    )


def test_generation_prompt_after_user_opens_a_model_turn(renderer, tokenizer):
    history = CONVERSATION[:2]
    with_prompt = renderer.render_ids(history, tools=TOOLS, add_generation_prompt=True)
    without = renderer.render_ids(history, tools=TOOLS)
    assert with_prompt[: len(without)] == without
    assert tokenizer.decode(with_prompt[len(without) :]) == ("<|turn>model\n<|channel>thought\n<channel|>")


def test_consecutive_assistants_across_tool_responses_share_one_turn(renderer, tokenizer):
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "first",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {"name": "search_corpus", "arguments": {"query": "a"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "assistant", "content": "second"},
    ]
    text = tokenizer.decode(renderer.render_ids(messages, tools=TOOLS), skip_special_tokens=False)
    assert text.count("<|turn>model\n") == 1
    assert text.endswith("second<turn|>\n")


def test_null_content_renders_as_empty_string(renderer, tokenizer):
    """``content: null`` on a pure tool-call turn must not render "None"."""
    text = tokenizer.decode(renderer.render_ids(CONVERSATION, tools=TOOLS), skip_special_tokens=False)
    assert "None" not in text
    assert "<channel|><|tool_call>call:submit_ranking" in text


def test_system_prompt_is_trimmed_and_carries_the_declarations(renderer, tokenizer):
    text = tokenizer.decode(renderer.render_ids(CONVERSATION, tools=TOOLS), skip_special_tokens=False)
    assert text.startswith("<bos><|turn>system\nYou are a search agent.<|tool>")
    assert text.count("<|tool>declaration:") == 2


# ── Template parity ─────────────────────────────────────────────────────


@pytest.mark.parametrize("add_generation_prompt", [False, True])
@pytest.mark.parametrize("cut", [2, 3, 4, 5, 6, 7])
def test_training_template_matches_renderer(renderer, tokenizer, training_template, cut, add_generation_prompt):
    """The shipped Jinja reproduces the renderer's tokens exactly.

    This is what makes a merged checkpoint safe: vLLM re-renders history
    through the template, and it has to land on the bytes the model was
    trained on.
    """
    messages = CONVERSATION[:cut]
    if messages[-1]["role"] == "assistant" and not add_generation_prompt:
        pytest.skip("unfinished assistant turn is not a servable history")
    text = tokenizer.apply_chat_template(
        messages,
        tools=TOOLS,
        chat_template=training_template,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    assert tokenizer.encode(text, add_special_tokens=False) == renderer.render_ids(
        messages, tools=TOOLS, add_generation_prompt=add_generation_prompt
    )


def test_training_template_rejects_string_arguments(tokenizer, training_template):
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "t",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {"name": "fn", "arguments": json.dumps({"a": 1})},
                }
            ],
        },
    ]
    with pytest.raises(Exception, match="must be a"):
        tokenizer.apply_chat_template(messages, chat_template=training_template, tokenize=False)


# ── Loss mask ───────────────────────────────────────────────────────────


def _mask_by_text(renderer, tokenizer, messages, tools=None):
    """``(decoded_token, is_supervised)`` pairs for a rendered conversation."""
    sample = build_training_sample(renderer, messages, tools=tools)
    return [
        (tokenizer.decode([tid], skip_special_tokens=False), flag)
        for tid, flag in zip(sample.token_ids, sample.loss_mask)
    ]


def test_loss_mask_supervises_content_and_whole_tool_call_blocks(renderer, tokenizer):
    pairs = _mask_by_text(renderer, tokenizer, CONVERSATION, TOOLS)
    supervised = {text for text, flag in pairs if flag}
    masked = {text for text, flag in pairs if not flag}

    # The tool-call block is supervised end to end, both markers included.
    assert "<|tool_call>" in supervised
    assert "<tool_call|>" in supervised
    # Scaffolding the harness injects never is.
    assert "<bos>" in masked and "<bos>" not in supervised
    for marker in ("<|turn>", "<|channel>", "<channel|>", "<|tool>", "<tool|>"):
        assert marker in masked and marker not in supervised
    # ...but the handback token that ends a tool-calling turn is the model's
    # own emission, so it is supervised; the block it opens is not.
    assert "<|tool_response>" in supervised
    assert "<tool_response|>" in masked and "<tool_response|>" not in supervised


def test_loss_mask_covers_exactly_the_assistant_bodies(renderer, tokenizer):
    sample = build_training_sample(renderer, CONVERSATION, tools=TOOLS)
    supervised = tokenizer.decode(
        [tid for tid, flag in zip(sample.token_ids, sample.loss_mask) if flag],
        skip_special_tokens=False,
    )
    assert supervised == (
        "I'll start with a broad search."
        '<|tool_call>call:search_corpus{filter_by:[<|"|>a<|"|>,<|"|>b<|"|>],'
        'query:<|"|>sparse attention<|"|>}<tool_call|>'
        "<|tool_response>"
        '<|tool_call>call:submit_ranking{chunks:[{chunk_id:<|"|>chunk-1<|"|>,'
        "score:1}]}<tool_call|>"
        "<|tool_response>"
    )


def test_only_the_first_response_of_a_run_is_a_handback(renderer, tokenizer):
    """Parallel tool calls: the model emits one stop token, not one per
    response, so only the first ``<|tool_response>`` is supervised."""
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "two at once",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {"name": "search_corpus", "arguments": {"query": "a"}},
                },
                {
                    "type": "function",
                    "id": "c2",
                    "function": {"name": "search_corpus", "arguments": {"query": "b"}},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ra"},
        {"role": "tool", "tool_call_id": "c2", "content": "rb"},
    ]
    sample = build_training_sample(renderer, messages, tools=TOOLS)
    handbacks = [flag for tid, flag in zip(sample.token_ids, sample.loss_mask) if tid == renderer._str]
    assert handbacks == [True, False]


def test_loss_mask_excludes_every_tool_response_body(renderer, tokenizer):
    """Search results are the bulk of a row and must never be supervised."""
    pairs = _mask_by_text(renderer, tokenizer, CONVERSATION, TOOLS)
    supervised_text = "".join(text for text, flag in pairs if flag)
    assert "chunk-1: sparse attention" not in supervised_text
    assert "You are a search agent." not in supervised_text
    assert "Find papers on sparse attention." not in supervised_text


def test_final_assistant_without_tool_calls_supervises_its_turn_close(renderer, tokenizer):
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "the answer"},
    ]
    sample = build_training_sample(renderer, messages)
    supervised = tokenizer.decode(
        [tid for tid, flag in zip(sample.token_ids, sample.loss_mask) if flag],
        skip_special_tokens=False,
    )
    assert supervised == "the answer<turn|>"
    # The inter-turn newline is template scaffolding, never sampled.
    assert sample.loss_mask[-1] is False
    assert tokenizer.decode([sample.token_ids[-1]]) == "\n"


def test_turn_close_after_a_tool_cycle_is_not_supervised(renderer, tokenizer):
    """The harness cut the turn short, so its ``<turn|>`` is not the
    model's own stop signal."""
    messages = CONVERSATION[:5]  # ..., tool, user  → the model turn was closed
    pairs = _mask_by_text(renderer, tokenizer, messages, TOOLS)
    assert not any(text == "<turn|>" and flag for text, flag in pairs)


def test_tool_bodies_are_reachable_through_content_sft_roles(renderer, tokenizer):
    """``is_content`` isolates the tool payload from its wrapper."""
    sample = build_training_sample(
        renderer,
        CONVERSATION,
        tools=TOOLS,
        role_to_mask=lambda m: m["role"] == "assistant",
        content_sft_roles={"tool"},
    )
    body = tokenizer.decode(
        [tid for tid, flag in zip(sample.token_ids, sample.loss_mask) if flag],
        skip_special_tokens=False,
    )
    assert "chunk-1: sparse attention" in body
    assert "<|tool_response>" not in body
    assert "response:search_corpus" not in body
