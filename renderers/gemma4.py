"""Gemma 4 renderer — a training-order port of Google's canonical Gemma 4
chat template (published 2026-07-09).

Wire format
-----------
Turns are ``<|turn>{role}\\n ... <turn|>\\n`` with roles ``system`` /
``user`` / ``model``. Every structural marker is a single token id::

    <|turn> 105   <turn|> 106   <|channel> 100   <channel|> 101
    <|tool>  46   <tool|>  47   <|tool_call> 48  <tool_call|> 49
    <|tool_response> 50        <tool_response|> 51        <|"|> 52
    <bos> 2       <eos> 1

Tools are folded into the system turn as
``<|tool>declaration:NAME{...}<tool|>`` using a compact, lossy schema
serialization; tool calls are ``<|tool_call>call:NAME{k:v,...}<tool_call|>``
and tool responses ``<|tool_response>response:NAME{...}<tool_response|>``.
Strings inside those bodies are delimited by the escape token ``<|"|>``
rather than quotes, map keys are emitted in ``dictsort`` (case-insensitive)
order, and declaration keys are ``<|"|>``-quoted while call/response keys
are bare. :func:`format_argument`, :func:`format_parameters` and
:func:`format_function_declaration` are byte-exact ports of the Jinja
macros of the same name.

Because every marker is a special token, each text run in the stream is
delimited by hard tokenizer boundaries; the renderer can therefore emit
specials by id and encode text runs independently without BPE drift.

Deliberate divergences from the canonical template
--------------------------------------------------
The canonical template exists to *re-render* a finished conversation; this
renderer exists to produce training tokens that match what the model
actually samples. Three fixed decisions follow from that.

1. **Segment order is generation order, not re-render order.** The
   canonical template emits ``tool_calls``, then ``tool_responses``, then
   ``content``. At sampling time the model emits visible text *first* and
   then the tool call — and 97.7% of our trained assistant turns carry
   visible reasoning text next to a tool call. Each assistant message
   therefore renders as ``[content][tool_call blocks]``, followed by the
   ``[tool_response blocks]`` of the ``role:tool`` messages that answer it.

2. **A model turn always opens with an empty thought prefill.** With
   ``enable_thinking=false`` the canonical generation prompt is
   ``<|turn>model\\n<|channel>thought\\n<channel|>`` but historical model
   turns carry no such prefix, so training tokens would not match sampled
   tokens. Every model turn here opens with the same
   ``<|turn>model\\n`` + ``<|channel>thought\\n<channel|>`` pair the
   sampler sees. Consecutive assistant messages separated only by
   ``role:tool`` messages continue the *same* model turn: no reopened
   header, no second prefill.

3. **Thinking is never rendered.** ``enable_thinking`` is false
   everywhere and ``reasoning`` / ``reasoning_content`` are ignored by
   :meth:`Gemma4Renderer.render`. Visible reasoning stays inline in
   ``content``, verbatim, and is never relocated into a thought channel.
   (:meth:`Gemma4Renderer.parse_response` still *reads* a thought channel
   back out of sampled text, for robustness.)

Loss mask
---------
``sampled_mask`` is the per-token "the model would have emitted this"
signal, and with prime-rl's default SFT loss config it *is* the loss mask
(``build_training_sample`` with ``role_to_mask=None``). It is True over
assistant ``content`` and over the whole ``<|tool_call>...<tool_call|>``
block including both markers, and over whichever token ends the turn: the
``<turn|>`` closing a turn whose last assistant segment made no tool call,
or the ``<|tool_response>`` handing control back after one. It is False
over ``<bos>``, the system turn and its tool declarations, user turns, turn
headers, thought prefills, tool response *bodies* and every inter-turn
``\\n``.

The turn-handback token deserves its own note. ``<|tool_response>``
(id 50) is both the opening marker of a harness-injected block *and* a
generation stop token (``generation_config.json`` lists eos ids
``[1, 106, 50]``), so at sampling time the model emits it itself to end
its turn — exactly as GLM's ``<|observation|>`` works in
:mod:`renderers.glm45`, which marks it ``is_sampled=True`` for the same
reason. Supervising it matters more here than the "it opens a harness
block" reading suggests: every assistant turn in the target corpus ends in
a tool call, so masking it would train *zero* turn-terminating tokens
anywhere, where the comparable Qwen run supervised ``<|im_end|>`` on every
assistant turn. Only the *first* response after an assistant message
carries the signal (following ``<|tool_response>`` markers in a run of
parallel responses are genuinely harness-injected), so the cost is one
supervised token per assistant tool-call turn.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from transformers.tokenization_utils import PreTrainedTokenizer

from renderers.base import (
    Message,
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    ToolCallParseStatus,
    ToolSpec,
    attribute_text_segments,
    extract_message_tool_names,
    reject_assistant_in_extension,
    resolve_thinking_retention,
    trim_to_turn_close,
)
from renderers.configs import Gemma4RendererConfig

# Structural markers, by literal. Every one resolves to a single token id.
SOT = "<|turn>"
EOT = "<turn|>"
SOC = "<|channel>"
EOC = "<channel|>"
STD = "<|tool>"
ETD = "<tool|>"
STC = "<|tool_call>"
ETC = "<tool_call|>"
STR_ = "<|tool_response>"
ETR = "<tool_response|>"
ESC = '<|"|>'
BOS = "<bos>"
EOS = "<eos>"

#: Keys ``format_parameters`` drops when called with ``filter_keys=true``.
_STANDARD_KEYS = frozenset({"description", "type", "properties", "required", "nullable"})

#: Structure of one ``<|tool_call>`` body, from ``tokenizer_config.json``'s
#: ``response_schema`` (``x-regex`` on the function object).
_CALL_RE = re.compile(r"call:(?P<name>\w+)(?P<arguments>\{.*\})\Z", re.DOTALL)

_THOUGHT_PREFIX = "thought\n"


# ── Jinja macro ports ───────────────────────────────────────────────────


def _dictsort(mapping: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Jinja's ``dictsort`` filter: sort by key, case-insensitively.

    Jinja lower-cases string keys before comparing and leaves other key
    types alone; ``sorted`` is stable, so keys differing only in case keep
    insertion order.
    """
    return sorted(
        mapping.items(),
        key=lambda kv: kv[0].lower() if isinstance(kv[0], str) else kv[0],
    )


def _upper(value: Any) -> str:
    """Jinja ``| upper`` over a possibly-absent schema field.

    A missing key renders as ``Undefined``, which ``| upper`` turns into
    the empty string.
    """
    return str(value or "").upper()


def _quoted(value: Any) -> str:
    return f"{ESC}{value}{ESC}"


def _quoted_list(values: Sequence[Any]) -> str:
    return "[" + ",".join(_quoted(v) for v in values) + "]"


def format_argument(argument: Any, *, escape_keys: bool = True) -> str:
    """Port of the ``format_argument`` Jinja macro.

    Serializes a JSON-ish value into Gemma 4's compact argument syntax:
    ``null`` / ``true`` / ``false`` literals, ``<|"|>``-delimited strings,
    ``{k:v,...}`` maps in ``dictsort`` order and ``[a,b]`` lists. Numbers
    fall through to their ``str()`` form. ``escape_keys=False`` leaves map
    keys bare — the form used by tool calls and tool responses; tool
    *declarations* quote them.
    """
    if argument is None:
        return "null"
    if isinstance(argument, str):
        return _quoted(argument)
    if isinstance(argument, bool):
        return "true" if argument else "false"
    if isinstance(argument, Mapping):
        body = ",".join(
            (_quoted(key) if escape_keys else str(key)) + ":" + format_argument(value, escape_keys=escape_keys)
            for key, value in _dictsort(argument)
        )
        return "{" + body + "}"
    if isinstance(argument, (list, tuple)):
        return "[" + ",".join(format_argument(item, escape_keys=escape_keys) for item in argument) + "]"
    return str(argument)


def format_parameters(properties: Mapping[str, Any], *, filter_keys: bool = False) -> str:
    """Port of the ``format_parameters`` Jinja macro.

    Renders a JSON-Schema ``properties`` map into the declaration syntax.
    The serialization is deliberately lossy: only ``description``,
    ``enum`` (on strings), ``items`` (on arrays), ``nullable``,
    ``properties`` / ``required`` (on objects) and ``type`` survive —
    validation keywords like ``minLength`` or ``additionalProperties`` are
    dropped, as in the canonical template.

    The Jinja macro also takes a ``required`` argument that its body never
    reads; it is omitted here.
    """
    out: list[str] = []
    for key, value in _dictsort(properties):
        if filter_keys and key in _STANDARD_KEYS:
            continue
        if out:
            out.append(",")
        out.append(f"{key}:{{")
        add_comma = False

        if value.get("description"):
            out.append("description:" + _quoted(value["description"]))
            add_comma = True

        value_type = _upper(value.get("type"))
        if value_type == "STRING":
            if value.get("enum"):
                if add_comma:
                    out.append(",")
                add_comma = True
                out.append("enum:" + format_argument(value["enum"]))
        elif value_type == "ARRAY":
            items = value.get("items")
            if isinstance(items, Mapping) and items:
                if add_comma:
                    out.append(",")
                add_comma = True
                out.append("items:{" + _format_items(items) + "}")

        if value.get("nullable"):
            if add_comma:
                out.append(",")
            add_comma = True
            out.append("nullable:true")

        if value_type == "OBJECT":
            nested = value.get("properties")
            if isinstance(nested, Mapping):
                if add_comma:
                    out.append(",")
                add_comma = True
                out.append("properties:{" + format_parameters(nested) + "}")
            else:
                if add_comma:
                    out.append(",")
                add_comma = True
                out.append("properties:{" + format_parameters(value, filter_keys=True) + "}")
            if value.get("required"):
                if add_comma:
                    out.append(",")
                add_comma = True
                out.append("required:" + _quoted_list(value["required"]))

        if add_comma:
            out.append(",")
        out.append("type:" + _quoted(value_type) + "}")
    return "".join(out)


def _format_items(items: Mapping[str, Any]) -> str:
    """Body of the ``items:{...}`` block for an ARRAY property."""
    out: list[str] = []
    for item_key, item_value in _dictsort(items):
        if item_value is None:
            continue
        if out:
            out.append(",")
        if item_key == "properties":
            nested = format_parameters(item_value) if isinstance(item_value, Mapping) else ""
            out.append("properties:{" + nested + "}")
        elif item_key == "required":
            out.append("required:" + _quoted_list(item_value))
        elif item_key == "type":
            if isinstance(item_value, str):
                out.append("type:" + format_argument(item_value.upper()))
            else:
                out.append("type:" + format_argument([str(t).upper() for t in item_value]))
        else:
            out.append(f"{item_key}:" + format_argument(item_value))
    return "".join(out)


def format_function_declaration(tool: Mapping[str, Any]) -> str:
    """Port of the ``format_function_declaration`` Jinja macro.

    Accepts either the nested OpenAI shape
    (``{"type": "function", "function": {...}}``) or a flat
    ``{"name", "description", "parameters"}`` spec.
    """
    func = tool.get("function") if "function" in tool else tool
    out = [
        "declaration:",
        str(func["name"]),
        "{description:",
        _quoted(func.get("description") or ""),
    ]

    params = func.get("parameters")
    if params:
        out.append(",parameters:{")
        if params.get("properties"):
            out.append("properties:{" + format_parameters(params["properties"]) + "},")
        if params.get("required"):
            out.append("required:" + _quoted_list(params["required"]) + ",")
        if params.get("type"):
            # The canonical macro closes ``parameters:{`` here and nowhere
            # else — a schema with no ``type`` leaves the brace unbalanced.
            out.append("type:" + _quoted(_upper(params["type"])) + "}")

    if "response" in func:
        response = func["response"]
        out.append(",response:{")
        if response.get("description"):
            out.append("description:" + _quoted(response["description"]) + ",")
        if _upper(response.get("type")) == "OBJECT":
            out.append("type:" + _quoted("OBJECT") + "}")

    out.append("}")
    return "".join(out)


def format_tool_call_arguments(arguments: Any) -> str:
    """Body between the braces of ``<|tool_call>call:NAME{...}``.

    Keys are bare and values follow :func:`format_argument` with
    ``escape_keys=False``; ``None`` renders as an empty body.
    """
    if arguments is None:
        return ""
    if not isinstance(arguments, Mapping):
        raise ValueError(
            "tool_calls[].function.arguments must be a JSON object (mapping), "
            f"not {type(arguments).__name__}. Deserialize arguments first."
        )
    return ",".join(f"{key}:{format_argument(value, escape_keys=False)}" for key, value in _dictsort(arguments))


def format_tool_response_body(response: Any) -> str:
    """Body between the braces of ``<|tool_response>response:NAME{...}``."""
    if isinstance(response, Mapping):
        return ",".join(f"{key}:{format_argument(value, escape_keys=False)}" for key, value in _dictsort(response))
    return "value:" + format_argument(response, escape_keys=False)


# ── Deserialization ─────────────────────────────────────────────────────


class _ArgumentScanner:
    """Recursive-descent reader for the compact argument syntax."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def parse(self) -> Any:
        value = self._value()
        if self.pos != len(self.text):
            raise ValueError(f"trailing input at {self.pos}: {self.text[self.pos :]!r}")
        return value

    def _value(self) -> Any:
        if self.text.startswith(ESC, self.pos):
            return self._string()
        if self.text.startswith("{", self.pos):
            return self._mapping()
        if self.text.startswith("[", self.pos):
            return self._sequence()
        return self._scalar()

    def _string(self) -> str:
        start = self.pos + len(ESC)
        end = self.text.find(ESC, start)
        if end < 0:
            raise ValueError(f"unterminated string at {self.pos}")
        self.pos = end + len(ESC)
        return self.text[start:end]

    def _key(self) -> str:
        if self.text.startswith(ESC, self.pos):
            return self._string()
        end = self.text.find(":", self.pos)
        if end < 0:
            raise ValueError(f"key without ':' at {self.pos}")
        key = self.text[self.pos : end]
        self.pos = end
        return key

    def _mapping(self) -> dict[str, Any]:
        self.pos += 1  # '{'
        out: dict[str, Any] = {}
        if self.text.startswith("}", self.pos):
            self.pos += 1
            return out
        while True:
            key = self._key()
            if not self.text.startswith(":", self.pos):
                raise ValueError(f"expected ':' after key {key!r} at {self.pos}")
            self.pos += 1
            out[key] = self._value()
            if self.text.startswith(",", self.pos):
                self.pos += 1
                continue
            if self.text.startswith("}", self.pos):
                self.pos += 1
                return out
            raise ValueError(f"expected ',' or '}}' at {self.pos}")

    def _sequence(self) -> list[Any]:
        self.pos += 1  # '['
        out: list[Any] = []
        if self.text.startswith("]", self.pos):
            self.pos += 1
            return out
        while True:
            out.append(self._value())
            if self.text.startswith(",", self.pos):
                self.pos += 1
                continue
            if self.text.startswith("]", self.pos):
                self.pos += 1
                return out
            raise ValueError(f"expected ',' or ']' at {self.pos}")

    def _scalar(self) -> Any:
        end = self.pos
        while end < len(self.text) and self.text[end] not in ",}]":
            end += 1
        raw = self.text[self.pos : end]
        self.pos = end
        token = raw.strip()
        if token == "null":
            return None
        if token == "true":
            return True
        if token == "false":
            return False
        try:
            return int(token)
        except ValueError:
            pass
        try:
            return float(token)
        except ValueError:
            # Not a literal this format can produce; hand back the raw text
            # rather than guessing.
            return raw


def parse_arguments(body: str) -> dict[str, Any]:
    """Deserialize a ``{k:v,...}`` tool-call body back into a dict.

    Inverse of :func:`format_tool_call_arguments` up to ``dictsort``
    ordering (which Python dict equality ignores).
    """
    value = _ArgumentScanner(body).parse()
    if not isinstance(value, dict):
        raise ValueError(f"tool-call arguments must be a map, got {type(value).__name__}")
    return value


# ── Renderer ────────────────────────────────────────────────────────────


class Gemma4Renderer:
    """Deterministic message ↔ token renderer for Google Gemma 4 models."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        config: Gemma4RendererConfig | None = None,
    ):
        self._tokenizer = tokenizer
        self.config = config or Gemma4RendererConfig()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "tool_cycle",
        )

        self._bos = self._token_id(BOS)
        self._eos = self._token_id(EOS)
        self._sot = self._token_id(SOT)
        self._eot = self._token_id(EOT)
        self._soc = self._token_id(SOC)
        self._eoc = self._token_id(EOC)
        self._std = self._token_id(STD)
        self._etd = self._token_id(ETD)
        self._stc = self._token_id(STC)
        self._etc = self._token_id(ETC)
        self._str = self._token_id(STR_)
        self._etr = self._token_id(ETR)
        self._esc = self._token_id(ESC)

    def _token_id(self, token: str) -> int:
        tid = self._tokenizer.convert_tokens_to_ids(token)
        assert isinstance(tid, int) and tid != self._tokenizer.unk_token_id, (
            f"Special token {token!r} not found in tokenizer vocabulary"
        )
        return tid

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def _visible_text(content: Any) -> str:
        """Message body as text. ``None`` (legal on pure tool-call turns)
        normalizes to the empty string."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(item.get("text") or "")
                    elif item.get("type") in {
                        "image",
                        "image_url",
                        "audio",
                        "input_audio",
                        "video",
                    }:
                        raise ValueError(
                            "Gemma4Renderer is text-only; media content parts "
                            f"({item.get('type')!r}) are not supported."
                        )
            return "".join(parts)
        return str(content)

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Port of the ``strip_thinking`` Jinja macro.

        Drops every ``<|channel>...<channel|>`` span and trims the rest, so
        a thought channel that leaked into ``content`` never reaches the
        token stream as literal channel markers.
        """
        out: list[str] = []
        for part in text.split(EOC):
            out.append(part.split(SOC)[0] if SOC in part else part)
        return "".join(out).strip()

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")

        tokens: list[int] = []
        indices: list[int] = []
        sampled: list[bool] = []
        content_mask: list[bool] = []

        def emit_special(token_id: int, msg_idx: int, *, is_sampled: bool, is_content: bool) -> None:
            tokens.append(token_id)
            indices.append(msg_idx)
            sampled.append(is_sampled)
            content_mask.append(is_content)

        def emit_text(text: str, msg_idx: int, *, is_sampled: bool, is_content: bool) -> None:
            ids = self._encode(text)
            tokens.extend(ids)
            indices.extend([msg_idx] * len(ids))
            sampled.extend([is_sampled] * len(ids))
            content_mask.extend([is_content] * len(ids))

        def emit_text_segments(segments: list[tuple[str, bool]], msg_idx: int, *, is_sampled: bool) -> None:
            for tok_id, is_content in attribute_text_segments(self._tokenizer, segments):
                tokens.append(tok_id)
                indices.append(msg_idx)
                sampled.append(is_sampled)
                content_mask.append(is_content)

        emit_special(self._bos, -1, is_sampled=False, is_content=False)

        # ── System turn (system / developer prompt + tool declarations) ──
        first_is_system = messages[0].get("role") in {"system", "developer"}
        body: list[Message] = messages[1:] if first_is_system else messages
        offset = 1 if first_is_system else 0

        if first_is_system or tools:
            sys_idx = 0 if first_is_system else -1
            emit_special(self._sot, sys_idx, is_sampled=False, is_content=False)
            segments: list[tuple[str, bool]] = [("system\n", False)]
            if first_is_system:
                segments.append((self._visible_text(messages[0].get("content")).strip(), True))
            emit_text_segments(segments, sys_idx, is_sampled=False)
            for tool in tools or []:
                emit_special(self._std, sys_idx, is_sampled=False, is_content=False)
                emit_text(
                    format_function_declaration(tool).strip(),
                    sys_idx,
                    is_sampled=False,
                    is_content=False,
                )
                emit_special(self._etd, sys_idx, is_sampled=False, is_content=False)
            emit_special(self._eot, sys_idx, is_sampled=False, is_content=False)
            emit_text("\n", sys_idx, is_sampled=False, is_content=False)

        # ── Conversation ────────────────────────────────────────────────
        # ``open_turn`` tracks the model turn a run of assistant + tool
        # messages shares; ``open_turn_owner`` is the assistant message the
        # turn's closing tokens are attributed to, and ``open_turn_stops``
        # records whether that assistant ended the turn of its own accord
        # (no tool call) — the only case where ``<turn|>`` is model-sampled.
        open_turn = False
        open_turn_owner = -1
        open_turn_stops = False

        def close_model_turn() -> None:
            nonlocal open_turn
            emit_special(
                self._eot,
                open_turn_owner,
                is_sampled=open_turn_stops,
                is_content=False,
            )
            emit_text("\n", open_turn_owner, is_sampled=False, is_content=False)
            open_turn = False

        for i, msg in enumerate(body):
            msg_idx = i + offset
            role = msg.get("role")

            if role == "assistant":
                if not open_turn:
                    emit_special(self._sot, msg_idx, is_sampled=False, is_content=False)
                    emit_text("model\n", msg_idx, is_sampled=False, is_content=False)
                    emit_special(self._soc, msg_idx, is_sampled=False, is_content=False)
                    emit_text(_THOUGHT_PREFIX, msg_idx, is_sampled=False, is_content=False)
                    emit_special(self._eoc, msg_idx, is_sampled=False, is_content=False)
                    open_turn = True
                self._render_assistant(msg, msg_idx, emit_special=emit_special, emit_text=emit_text)
                open_turn_owner = msg_idx
                open_turn_stops = not msg.get("tool_calls")

            elif role == "tool":
                self._render_tool_response(
                    body,
                    i,
                    msg_idx,
                    emit_special=emit_special,
                    emit_text=emit_text,
                )

            else:
                if open_turn:
                    close_model_turn()
                emit_special(self._sot, msg_idx, is_sampled=False, is_content=False)
                text = self._visible_text(msg.get("content")).strip()
                emit_text_segments([(f"{role}\n", False), (text, True)], msg_idx, is_sampled=False)
                emit_special(self._eot, msg_idx, is_sampled=False, is_content=False)
                emit_text("\n", msg_idx, is_sampled=False, is_content=False)

        # A turn whose last assistant segment made no tool call is finished:
        # the model emitted ``<turn|>`` itself. A turn left mid tool cycle
        # stays open, so a training row is a strict prefix of the same
        # conversation rendered with a generation prompt.
        if open_turn and open_turn_stops:
            close_model_turn()

        if add_generation_prompt and not open_turn:
            emit_special(self._sot, -1, is_sampled=False, is_content=False)
            emit_text("model\n", -1, is_sampled=False, is_content=False)
            emit_special(self._soc, -1, is_sampled=False, is_content=False)
            emit_text(_THOUGHT_PREFIX, -1, is_sampled=False, is_content=False)
            emit_special(self._eoc, -1, is_sampled=False, is_content=False)

        return RenderedTokens(
            token_ids=tokens,
            message_indices=indices,
            sampled_mask=sampled,
            is_content=content_mask,
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
        )

    def _render_assistant(self, msg: Message, msg_idx: int, *, emit_special, emit_text) -> None:
        """Visible text then tool calls — generation order, all supervised.

        ``reasoning`` / ``reasoning_content`` are deliberately ignored; see
        the module docstring.
        """
        content = self._strip_thinking(self._visible_text(msg.get("content")))
        emit_text(content, msg_idx, is_sampled=True, is_content=True)

        for call in msg.get("tool_calls") or []:
            func = call.get("function") or call
            emit_special(self._stc, msg_idx, is_sampled=True, is_content=True)
            body = format_tool_call_arguments(func.get("arguments"))
            emit_text(
                f"call:{func.get('name', '')}{{{body}}}",
                msg_idx,
                is_sampled=True,
                is_content=True,
            )
            emit_special(self._etc, msg_idx, is_sampled=True, is_content=True)

    def _render_tool_response(
        self,
        body: list[Message],
        pos: int,
        msg_idx: int,
        *,
        emit_special,
        emit_text,
    ) -> None:
        """One ``<|tool_response>response:NAME{...}<tool_response|>`` block.

        The block body is harness-injected, so every token is
        ``is_sampled=False``; the payload carries ``is_content=True`` so
        ``content_sft_roles={"tool"}`` can supervise tool bodies without the
        wrapper.

        The opening ``<|tool_response>`` is the exception. Directly after an
        assistant message it is the model's own turn-handback stop token, so
        it is marked sampled (see the module docstring). Later markers in a
        run of parallel responses follow another tool message, not the
        model's emission, and stay masked.
        """
        msg = body[pos]
        name = self._tool_name(body, pos)
        response = msg.get("content")
        hands_back = pos > 0 and body[pos - 1].get("role") == "assistant"

        emit_special(self._str, msg_idx, is_sampled=hands_back, is_content=False)
        if isinstance(response, Mapping):
            emit_text(f"response:{name}{{", msg_idx, is_sampled=False, is_content=False)
            emit_text(
                format_tool_response_body(response),
                msg_idx,
                is_sampled=False,
                is_content=True,
            )
            emit_text("}", msg_idx, is_sampled=False, is_content=False)
        else:
            # ``{value:<|"|>text<|"|>}`` — the escape tokens are hard
            # tokenizer boundaries, so the payload run is exact.
            emit_text(f"response:{name}{{value:", msg_idx, is_sampled=False, is_content=False)
            emit_special(self._esc, msg_idx, is_sampled=False, is_content=False)
            emit_text(
                self._visible_text(response),
                msg_idx,
                is_sampled=False,
                is_content=True,
            )
            emit_special(self._esc, msg_idx, is_sampled=False, is_content=False)
            emit_text("}", msg_idx, is_sampled=False, is_content=False)
        emit_special(self._etr, msg_idx, is_sampled=False, is_content=False)

    @staticmethod
    def _tool_name(body: list[Message], pos: int) -> str:
        """Function name for a ``role:tool`` message.

        ``name`` when the caller supplied it, else the name of the tool call
        whose id matches ``tool_call_id``, else ``"unknown"`` — the
        canonical template's fallback.
        """
        msg = body[pos]
        if msg.get("name"):
            return str(msg["name"])
        call_id = msg.get("tool_call_id")
        if call_id:
            for previous in reversed(body[:pos]):
                for call in previous.get("tool_calls") or []:
                    if call.get("id") == call_id:
                        return str((call.get("function") or {}).get("name", "unknown"))
                if previous.get("role") == "assistant":
                    break
        return "unknown"

    def render_ids(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        return self.render(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        ).token_ids

    def get_stop_token_ids(self) -> list[int]:
        """``generation_config.json``'s eos ids: ``<eos>``, ``<turn|>`` and
        ``<|tool_response>`` — the last one is how the model hands control
        back to the harness after a tool call."""
        return [self._eos, self._eot, self._str]

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,
    ) -> ParsedResponse:
        ids = list(token_ids)
        stop_ids = set(self.get_stop_token_ids())
        while ids and ids[-1] in stop_ids:
            ids.pop()

        content_parts: list[str] = []
        reasoning: str | None = None
        calls: list[ParsedToolCall] = []
        i = 0
        while i < len(ids):
            if ids[i] == self._soc:
                end = _index_of(ids, self._eoc, i + 1)
                block = self._decode(ids[i + 1 : end if end >= 0 else len(ids)])
                if block.startswith(_THOUGHT_PREFIX):
                    block = block[len(_THOUGHT_PREFIX) :]
                reasoning = block.strip() or None
                i = (end + 1) if end >= 0 else len(ids)
            elif ids[i] == self._stc:
                end = _index_of(ids, self._etc, i + 1)
                closed = end >= 0
                stop = end if closed else len(ids)
                calls.append(
                    self._parse_tool_call(
                        self._decode(ids[i + 1 : stop]),
                        (i, (stop + 1) if closed else stop),
                        closed=closed,
                    )
                )
                i = (stop + 1) if closed else stop
            else:
                start = i
                while i < len(ids) and ids[i] not in {self._soc, self._stc}:
                    i += 1
                content_parts.append(self._decode(ids[start:i]))

        return ParsedResponse(
            content="".join(content_parts).strip(),
            reasoning_content=reasoning,
            tool_calls=calls,
        )

    def _decode(self, ids: list[int]) -> str:
        if not ids:
            return ""
        return self._tokenizer.decode(ids, skip_special_tokens=False)

    @staticmethod
    def _parse_tool_call(raw: str, token_span: tuple[int, int], *, closed: bool) -> ParsedToolCall:
        if not closed:
            return ParsedToolCall(
                raw=raw,
                token_span=token_span,
                status=ToolCallParseStatus.UNCLOSED_BLOCK,
            )
        match = _CALL_RE.match(raw.strip())
        if match is None:
            return ParsedToolCall(
                raw=raw,
                token_span=token_span,
                status=ToolCallParseStatus.MALFORMED_STRUCTURE,
            )
        name = match.group("name")
        try:
            arguments = parse_arguments(match.group("arguments"))
        except ValueError:
            return ParsedToolCall(
                raw=raw,
                name=name,
                arguments=match.group("arguments"),
                token_span=token_span,
                status=ToolCallParseStatus.INVALID_JSON,
            )
        return ParsedToolCall(raw=raw, name=name, arguments=arguments, token_span=token_span)

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
    ) -> RenderedTokens | None:
        if not previous_prompt_ids or not new_messages or reject_assistant_in_extension(new_messages):
            return None

        previous_ids = trim_to_turn_close(
            previous_prompt_ids,
            previous_completion_ids,
            set(self.get_stop_token_ids()),
            synthesize_close=self._str if new_messages[0].get("role") == "tool" else self._eot,
        )
        if previous_ids is None:
            return None

        ext: list[int] = []
        ext_indices: list[int] = []
        ext_content: list[bool] = []

        def emit_special(token_id: int, msg_idx: int, *, is_sampled, is_content) -> None:
            ext.append(token_id)
            ext_indices.append(msg_idx)
            ext_content.append(is_content)

        def emit_text(text: str, msg_idx: int, *, is_sampled, is_content) -> None:
            ids = self._encode(text)
            ext.extend(ids)
            ext_indices.extend([msg_idx] * len(ids))
            ext_content.extend([is_content] * len(ids))

        # The trimmed prefix ends on the model's stop token. ``<|tool_response>``
        # means it opened a tool-response block the harness must complete, so
        # the first tool message resumes mid-block; anything else closed the
        # model turn outright.
        open_turn = previous_ids[-1] == self._str
        resume_in_block = open_turn

        for i, msg in enumerate(new_messages):
            role = msg.get("role")
            if role == "tool":
                if not open_turn:
                    return None
                if resume_in_block:
                    resume_in_block = False
                else:
                    emit_special(self._str, i, is_sampled=False, is_content=False)
                self._emit_tool_response_body(new_messages, i, i, emit_special=emit_special, emit_text=emit_text)
            elif role in {"user", "system", "developer"}:
                if resume_in_block:
                    return None
                if open_turn:
                    emit_special(self._eot, -1, is_sampled=False, is_content=False)
                    emit_text("\n", -1, is_sampled=False, is_content=False)
                    open_turn = False
                emit_special(self._sot, i, is_sampled=False, is_content=False)
                text = self._visible_text(msg.get("content")).strip()
                for tok_id, is_content in attribute_text_segments(
                    self._tokenizer, [(f"{role}\n", False), (text, True)]
                ):
                    ext.append(tok_id)
                    ext_indices.append(i)
                    ext_content.append(is_content)
                emit_special(self._eot, i, is_sampled=False, is_content=False)
                emit_text("\n", i, is_sampled=False, is_content=False)
            else:
                return None

        if not open_turn:
            emit_special(self._sot, -1, is_sampled=False, is_content=False)
            emit_text("model\n", -1, is_sampled=False, is_content=False)
            emit_special(self._soc, -1, is_sampled=False, is_content=False)
            emit_text(_THOUGHT_PREFIX, -1, is_sampled=False, is_content=False)
            emit_special(self._eoc, -1, is_sampled=False, is_content=False)

        total_len = len(previous_ids) + len(ext)
        return RenderedTokens(
            token_ids=previous_ids + ext,
            message_indices=[-1] * len(previous_ids) + ext_indices,
            sampled_mask=[False] * total_len,
            is_content=[False] * len(previous_ids) + ext_content,
            message_roles=[m.get("role") or "" for m in new_messages],
            message_tool_names=extract_message_tool_names(new_messages),
        )

    def _emit_tool_response_body(self, body, pos, msg_idx, *, emit_special, emit_text) -> None:
        """Everything after ``<|tool_response>`` in one response block."""
        name = self._tool_name(body, pos)
        response = body[pos].get("content")
        if isinstance(response, Mapping):
            emit_text(f"response:{name}{{", msg_idx, is_sampled=False, is_content=False)
            emit_text(
                format_tool_response_body(response),
                msg_idx,
                is_sampled=False,
                is_content=True,
            )
            emit_text("}", msg_idx, is_sampled=False, is_content=False)
        else:
            emit_text(f"response:{name}{{value:", msg_idx, is_sampled=False, is_content=False)
            emit_special(self._esc, msg_idx, is_sampled=False, is_content=False)
            emit_text(self._visible_text(response), msg_idx, is_sampled=False, is_content=True)
            emit_special(self._esc, msg_idx, is_sampled=False, is_content=False)
            emit_text("}", msg_idx, is_sampled=False, is_content=False)
        emit_special(self._etr, msg_idx, is_sampled=False, is_content=False)


def _index_of(ids: list[int], target: int, start: int) -> int:
    for i in range(start, len(ids)):
        if ids[i] == target:
            return i
    return -1
