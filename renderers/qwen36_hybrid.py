"""Qwen3.6 Hybrid Renderer — per-turn think/no-think supervision masks.

Token stream: byte-identical to ``Qwen36Renderer`` with
``preserve_thinking=True`` (the audited v1-glm-thinking configuration).
Every assistant turn renders exactly one ``<think>`` block; a turn whose
``reasoning_content`` is absent/empty renders the disabled-mode scaffold
``<think>\\n\\n</think>\\n\\n`` — the same bytes the generation prompt
prefills when ``enable_thinking=False``.

What changes is the LOSS MASK, in two ways:

1. **Masked no-think scaffold.** On a turn without reasoning, the four
   scaffold tokens ``<think>`` ``\\n\\n`` ``</think>`` ``\\n\\n`` are
   ``is_sampled=False``: at serve time they are template prefill, never
   sampled, so supervising them (as ``qwen3.6`` +
   ``preserve_thinking=True`` does — weight 1.0 on the empty wrapper)
   teaches the degenerate open-think-close-immediately pattern
   (RENDER_AUDIT finding 4, 13.3% of v1 turns). This renderer is the fix
   for that defect class: a supervised empty ``<think>`` block cannot be
   produced. Supervision resumes at the first content/tool-call token,
   exactly where sampling starts after the serve-side prefill. A turn
   WITH reasoning is delegated to ``Qwen36Renderer`` unchanged: the
   reconstruction is supervised inside ``<think>...</think>`` as today.

2. **Optional last-turn-only supervision** (``supervise_history=False``)
   for turn-level training: only the final assistant message keeps its
   sampled bits; every earlier assistant turn — think block, content,
   tool calls, ``<|im_end|>`` — is forced ``is_sampled=False`` so the
   trainer's loss covers the target turn only, while the context renders
   byte-identically to the serve-path prompt for that state.

Per-turn think/no-think is data-driven: the builder decides which turns
think by attaching or omitting ``reasoning_content``; the renderer only
derives the scaffold-vs-supervised split from presence. With the default
``preserve_thinking=True`` the render has no ``last_query_index``
dependence, so a conversation renders to the same bytes whether it is
cut at turn 3 or turn 7 (prefix stability — required for turn-level
examples to be exact prefixes of the query-level render).

Deviation from the stock Jinja template (documented, deliberate): with
``preserve_thinking=False`` the template strips the empty wrapper from
historical no-think turns; this renderer re-emits it (masked) so
re-renders stay token-stable with what the model actually sampled — the
same convention ``Qwen35Renderer`` applies under ``enable_thinking=False``
(see its module docstring). A whitespace-only ``reasoning_content`` is
treated as absent (masked scaffold), where the parent renderer would
supervise an empty wrapper. Literal ``<think>``/``</think>`` text inside
a no-think turn's ``content`` raises instead of rendering stray tags.
"""

from __future__ import annotations

import json

from renderers.base import Message, RenderedTokens, ToolSpec, attribute_text_segments
from renderers.configs import Qwen36HybridRendererConfig
from renderers.qwen36 import Qwen36Renderer


class Qwen36HybridRenderer(Qwen36Renderer):
    """Qwen3.6 renderer with per-turn hybrid-thinking loss masks."""

    _config_cls = Qwen36HybridRendererConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Index of the final assistant message of the render in flight;
        # consumed by ``_render_assistant`` when ``supervise_history`` is
        # off. Per-call state, same thread-safety story as the parent's
        # ``_image_cache`` (one renderer per worker).
        self._final_assistant_idx = -1

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        self._final_assistant_idx = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "assistant"),
            -1,
        )
        return super().render(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )

    def _render_assistant(
        self,
        msg: Message,
        msg_idx: int,
        content: str,
        last_query_index: int,
        *,
        emit_special,
        emit_text,
        emit_ids,
        emit_text_segments,
    ) -> None:
        if not self.config.supervise_history and msg_idx != self._final_assistant_idx:
            # Historical turn of a turn-level example: same bytes, zero loss.
            emit_special, emit_text, emit_ids, emit_text_segments = _force_unsampled(
                emit_special, emit_text, emit_ids, emit_text_segments
            )

        raw_reasoning = msg.get("reasoning_content")
        has_reasoning = isinstance(raw_reasoning, str) and raw_reasoning.strip()
        legacy_inline = not isinstance(raw_reasoning, str) and "</think>" in content

        if has_reasoning or legacy_inline:
            # Thinking turn: parent path, byte- and mask-identical to the
            # audited qwen3.6 + preserve_thinking render (reconstruction
            # supervised inside <think>...</think>).
            super()._render_assistant(
                msg,
                msg_idx,
                content,
                last_query_index,
                emit_special=emit_special,
                emit_text=emit_text,
                emit_ids=emit_ids,
                emit_text_segments=emit_text_segments,
            )
            return

        if "<think>" in content or "</think>" in content:
            raise ValueError(
                f"assistant message {msg_idx} has no usable reasoning_content but its "
                "content carries literal <think> tags — refusing to render stray tags "
                "on a no-think turn"
            )

        # ── No-think turn ───────────────────────────────────────────
        # Bytes mirror the parent's preserve_thinking render of an
        # empty-reasoning turn exactly; only the sampled bits differ.
        emit_special(self._im_start, msg_idx, is_sampled=False, is_content=False)
        emit_text("assistant\n", msg_idx, is_sampled=False, is_content=False)

        # Disabled-mode scaffold, MASKED: at serve enable_thinking=False
        # prefills exactly these tokens, so they are template output, not
        # model output. Parent equivalent bytes: <think> + "\n"+""+"\n" +
        # </think> — all at weight 1.0, which is the defect this class
        # removes.
        emit_special(self._think, msg_idx, is_sampled=False, is_content=False)
        emit_text("\n\n", msg_idx, is_sampled=False, is_content=False)
        emit_special(self._think_end, msg_idx, is_sampled=False, is_content=False)

        # Parent emits "\n\n" + content in one BPE pass; reproduce that
        # pass but attribute per token: the "\n\n" separator is prefill
        # scaffold (masked), the visible content is model output
        # (supervised). Sampling at serve starts on the first token after
        # the prefilled "\n\n".
        for tok_id, is_body in attribute_text_segments(
            self._tokenizer, [("\n\n", False), (content, True)]
        ):
            emit_special(tok_id, msg_idx, is_sampled=is_body, is_content=is_body)

        # Tool calls + turn close: mirrors Qwen35Renderer._render_assistant
        # byte-for-byte (all model-sampled output).
        tool_calls = msg.get("tool_calls") or []
        for tc_idx, tc in enumerate(tool_calls):
            func = tc.get("function") or tc
            name = func.get("name", "")
            arguments = func.get("arguments", {})

            if tc_idx == 0:
                if content.strip():
                    emit_text("\n\n", msg_idx, is_sampled=True, is_content=True)
            else:
                emit_text("\n", msg_idx, is_sampled=True, is_content=True)

            emit_special(self._tool_call, msg_idx, is_sampled=True, is_content=True)
            emit_text(
                "\n<function=" + name + ">\n",
                msg_idx,
                is_sampled=True,
                is_content=True,
            )

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if isinstance(arguments, dict):
                for arg_name, arg_value in arguments.items():
                    value_str = self._render_arg_value(arg_value)
                    emit_text(
                        "<parameter="
                        + arg_name
                        + ">\n"
                        + value_str
                        + "\n</parameter>\n",
                        msg_idx,
                        is_sampled=True,
                        is_content=True,
                    )

            emit_text("</function>\n", msg_idx, is_sampled=True, is_content=True)
            emit_special(self._tool_call_end, msg_idx, is_sampled=True, is_content=True)

        emit_special(self._im_end, msg_idx, is_sampled=True, is_content=True)
        emit_text("\n", msg_idx, is_sampled=False, is_content=False)


def _force_unsampled(emit_special, emit_text, emit_ids, emit_text_segments):
    """Wrap the emit callbacks so every token lands with ``is_sampled=False``.

    ``is_content`` attribution is preserved — only the loss-mask signal is
    zeroed, so downstream content accounting still sees the turn's body.
    """

    def special(token_id, msg_idx, *, is_sampled, is_content):
        emit_special(token_id, msg_idx, is_sampled=False, is_content=is_content)

    def text(text_value, msg_idx, *, is_sampled, is_content):
        emit_text(text_value, msg_idx, is_sampled=False, is_content=is_content)

    def ids(ids_value, msg_idx, *, is_sampled, is_content):
        emit_ids(ids_value, msg_idx, is_sampled=False, is_content=is_content)

    def segments(segs, msg_idx, *, is_sampled):
        emit_text_segments(segs, msg_idx, is_sampled=False)

    return special, text, ids, segments
