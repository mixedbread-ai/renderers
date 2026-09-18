"""PaddleOCR-VL renderer with single-turn image + text support.

PaddleOCR-VL's chat template is far smaller than the Qwen-VL family's:
no tools, no thinking channel, no video, no per-image numbering. A
conversation renders to

    ``<|begin_of_sentence|>``
    ``User: `` + per-image ``<|IMAGE_START|>``N×``<|IMAGE_PLACEHOLDER|>``
    ``<|IMAGE_END|>`` + the concatenated text parts + ``"\\n"``
    ``Assistant:\\n`` + assistant text + ``</s>``

with ``Assistant:\\n`` alone as the generation prompt. The template emits
*all* image parts of a user message before *any* of its text parts,
regardless of their order in the content list, and a system message
contributes only its text parts, each followed by ``"\\n"``.

``N = image_grid_thw.prod() // merge_size**2``, matching what the HF
processor substitutes for the single ``<|IMAGE_PLACEHOLDER|>`` the
template emits per image.

Image data reaches the inference engine through
``RenderedTokens.multi_modal_data``: ``mm_placeholders`` records the
``(offset, length)`` span of each image's placeholder run,
``mm_items`` carries the per-image processor output (``pixel_values``,
``image_grid_thw``), and ``mm_hashes`` carries a stable cache key. The
wire-format conversion lives in ``renderers.client``.

Every image is passed through :func:`pad_thin_image` first — the HF
image processor refuses aspect ratios above 200:1, and the training
pipeline pads such crops to exactly 200:1 with white before calling the
processor. Rollout and training preprocessing must agree byte-for-byte,
so the renderer applies the same padding.

BPE boundary discipline follows ``renderers.qwen3_vl``: the shared
``_Emitter`` buffers text and flushes only on special tokens or on an
``is_sampled`` / message-index change, so contiguous template output is
encoded in one tokenizer call. Every forced split in this template sits
on a ``"\\n"`` boundary, which this tokenizer emits as an atomic
``<0x0A>`` byte token and never merges across.
"""

from __future__ import annotations

import hashlib
from math import ceil
from typing import Any

from transformers.tokenization_utils import PreTrainedTokenizer

from renderers.base import (
    Message,
    MultiModalData,
    ParsedResponse,
    PlaceholderRange,
    RenderedTokens,
    ToolSpec,
    extract_message_tool_names,
    resolve_thinking_retention,
)
from renderers.configs import PaddleOCRVLRendererConfig
from renderers.image_cache import ImageCache
from renderers.parsing import _strip_stop_tokens
from renderers.qwen3_vl import (
    _Emitter,
    _image_hash,
    _is_image_part,
    _is_video_part,
    _load_pil_image,
)

THIN_CROP_PADDING: dict[str, Any] = {
    "version": "paddle-thin-crop-padding-v1",
    "max_aspect_ratio": 200,
    "fill": "white",
}
"""Preprocessing contract shared with the training pipeline. Bump the
version only together with the trainer's copy — a mismatch silently
changes the pixels the policy sees between rollout and update."""


def pad_thin_image(image):
    """White-pad ``image`` until its aspect ratio is within 200:1.

    The image is centered in the padded canvas. Images already inside
    the limit are returned unchanged. ``PaddleOCRVLImageProcessor``
    raises on anything thinner, so line crops from a page-layout stage
    must be padded before the processor sees them.
    """
    from PIL import Image

    width, height = image.size
    limit = THIN_CROP_PADDING["max_aspect_ratio"]
    size = max(width, ceil(height / limit)), max(height, ceil(width / limit))
    if size == image.size:
        return image
    padded = Image.new("RGB", size, THIN_CROP_PADDING["fill"])
    padded.paste(image, ((size[0] - width) // 2, (size[1] - height) // 2))
    return padded


class PaddleOCRVLRenderer:
    """Deterministic message-to-token renderer for PaddleOCR-VL models.

    Constructor args:
        tokenizer: HF tokenizer for the model (or checkpoint path).
        config: Typed renderer config (see
            :class:`renderers.PaddleOCRVLRendererConfig`). Defaults to a
            blank config, which keeps the checkpoint's saved image size.
        processor: Optional ``PaddleOCRVLProcessor``. Required when
            rendering messages that contain image parts. If not supplied,
            the renderer lazy-loads it via ``AutoProcessor.from_pretrained``
            keyed off ``tokenizer.name_or_path`` the first time an image
            part is seen.

    PaddleOCR-VL has no tool-calling and no reasoning channel, so the
    bridge policy resolves to ``"all"`` and ``bridge_to_next_turn``
    always declines (the format is single-turn; the caller falls back
    to a full re-render).
    """

    supports_tools: bool = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        config: PaddleOCRVLRendererConfig | None = None,
        *,
        processor: Any = None,
    ):
        self._tokenizer = tokenizer
        self._processor = processor
        self.config = config or PaddleOCRVLRendererConfig()
        self.effective_thinking_retention = resolve_thinking_retention(
            self.config,
            "all",
        )

        self._bos = self._token_id("<|begin_of_sentence|>")
        self._eos = self._token_id("</s>")
        self._image_start = self._token_id("<|IMAGE_START|>")
        self._image_end = self._token_id("<|IMAGE_END|>")
        self._image_token = self._token_id("<|IMAGE_PLACEHOLDER|>")

        self.image_cache = ImageCache(self.config.image_cache_max, self.config.image_cache_max_bytes)

    def share_image_cache(self, other: PaddleOCRVLRenderer) -> None:
        """Share only within a pool using the same processor contract."""
        if (
            self.config != other.config
            or self._processor is not other._processor
            or self._tokenizer.name_or_path != other._tokenizer.name_or_path
        ):
            raise ValueError("Cannot share an image cache across different processors/configs")
        self.image_cache = other.image_cache

    def _token_id(self, token: str) -> int:
        tid = self._tokenizer.convert_tokens_to_ids(token)
        assert isinstance(tid, int) and tid != self._tokenizer.unk_token_id, (
            f"Special token {token!r} not found in tokenizer vocabulary"
        )
        return tid

    @property
    def mm_token_type_id_map(self) -> dict[int, int]:
        """Token-id → modality marker used to build ``mm_token_type_ids``.

        PaddleOCR-VL has one placeholder token per merged image patch
        (``<|IMAGE_PLACEHOLDER|>``); the trainer's forward expects 1 on
        image patches and 0 elsewhere. Video is declared in the config
        but unsupported here, so it never appears in the map.
        """
        return {self._image_token: 1}

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tokenizer.encode(text, add_special_tokens=False)

    def _get_processor(self):
        if self._processor is not None:
            return self._processor
        from transformers import AutoProcessor

        name = getattr(self._tokenizer, "name_or_path", None)
        if not name:
            raise RuntimeError(
                "PaddleOCRVLRenderer needs a processor to render image parts. "
                "Pass `processor=AutoProcessor.from_pretrained(...)` to the "
                "constructor, or load the tokenizer with a known name_or_path "
                "so the processor can be auto-loaded."
            )
        self._processor = AutoProcessor.from_pretrained(name, local_files_only=True)
        return self._processor

    def _size_kwargs(self, image_processor) -> dict[str, Any]:
        """Resolve the per-call ``size`` override for the image processor.

        The checkpoint ships ``longest_edge=1003520``; production runs
        raise it (2571520). ``size`` must always carry both edges, so
        unset config fields fall back to the processor's saved values.
        """
        saved = image_processor.size
        shortest = self.config.min_pixels
        longest = self.config.max_pixels
        return {
            "size": {
                "shortest_edge": saved.shortest_edge if shortest is None else shortest,
                "longest_edge": saved.longest_edge if longest is None else longest,
            }
        }

    def _process_image(self, part: dict[str, Any]):
        """Resolve, pad, process, and characterize a single image part.

        Returns ``(processor_out, num_image_tokens, image_hash)``. The
        hash is taken after padding so it keys the exact pixels the
        processor saw.
        """
        # Immutable inline sources can hit before PNG decoding. Mutable PIL
        # images, file paths and HTTP URLs must still be read and pixel-hashed.
        if "image" in part:
            raw = part["image"]
        elif "image_url" in part:
            raw = part["image_url"]
            if isinstance(raw, dict):
                raw = raw.get("url")
        else:
            raw = part.get("url") or part.get("path")
        if isinstance(raw, str) and raw.startswith("data:"):
            key = ("inline", hashlib.sha256(raw.encode()).digest())
        elif isinstance(raw, bytes):
            key = ("inline", hashlib.sha256(raw).digest())
        else:
            pil = pad_thin_image(_load_pil_image(part))
            h = _image_hash(pil)
            return self.image_cache.get_or_compute(("pixels", h), lambda: self._process_pixels(pil, h))

        def process():
            pil = pad_thin_image(_load_pil_image(part))
            return self._process_pixels(pil, _image_hash(pil))

        return self.image_cache.get_or_compute(key, process)

    def _process_pixels(self, pil, h):
        image_processor = self._get_processor().image_processor
        out = image_processor(
            images=[pil],
            return_tensors="np",
            **self._size_kwargs(image_processor),
        )
        grid_thw = out["image_grid_thw"][0]
        merge_size = image_processor.merge_size
        num_image_tokens = int(grid_thw.prod()) // (merge_size * merge_size)
        return out, num_image_tokens, h

    @staticmethod
    def _content_parts(content: Any) -> list[Any]:
        """Normalize a message's content to the template's part list.

        The Jinja template iterates ``message["content"]`` and indexes
        ``content["type"]``, so it only accepts a list of parts. Plain
        strings are accepted here and treated as a single text part.
        """
        if content is None:
            return []
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if isinstance(content, list):
            return content
        raise TypeError(f"Unexpected content type: {type(content)}")

    @classmethod
    def _text_of(cls, item: Any) -> str | None:
        """Text carried by a content part, or ``None`` if it carries none."""
        if isinstance(item, str):
            return item
        if not isinstance(item, dict):
            raise ValueError(f"Unexpected content item: {item}")
        if _is_image_part(item):
            return None
        if _is_video_part(item):
            raise NotImplementedError(
                "Video parts are not supported by PaddleOCRVLRenderer."
            )
        return item.get("text")

    def render(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        add_generation_prompt: bool = False,
    ) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")
        if tools:
            raise ValueError(
                "PaddleOCR-VL has no tool-calling format; drop `tools` or use a renderer whose template defines one."
            )

        em = _Emitter(self._encode, tokenizer=self._tokenizer)
        mm_hashes: dict[str, list[str]] = {}
        mm_placeholders: dict[str, list[PlaceholderRange]] = {}
        mm_items: dict[str, list[dict[str, Any]]] = {}

        def emit_image(part: dict[str, Any]) -> None:
            # The image wrap is prompt-side scaffolding the model never
            # samples. The placeholder run stands in for caller-supplied
            # pixels, so it is body content; the ``<|IMAGE_START|>`` /
            # ``<|IMAGE_END|>`` markers around it are not.
            out, n, h = self._process_image(part)
            em.special(self._image_start, is_sampled=False, is_content=False)
            offset = em.cursor()
            for _ in range(n):
                em.special(self._image_token, is_sampled=False, is_content=True)
            em.special(self._image_end, is_sampled=False, is_content=False)
            mm_hashes.setdefault("image", []).append(h)
            mm_placeholders.setdefault("image", []).append(
                PlaceholderRange(offset=offset, length=n)
            )
            mm_items.setdefault("image", []).append(
                {
                    "pixel_values": out["pixel_values"],
                    "image_grid_thw": out["image_grid_thw"],
                }
            )

        em.set_msg_idx(-1)
        em.special(self._bos, is_sampled=False, is_content=False)

        for i, msg in enumerate(messages):
            role = msg.get("role")
            parts = self._content_parts(msg.get("content"))
            em.set_msg_idx(i)

            if role == "system":
                for item in parts:
                    text = self._text_of(item)
                    if text is None:
                        continue
                    em.text(text, is_sampled=False, is_content=True)
                    em.text("\n", is_sampled=False, is_content=False)

            elif role == "user":
                em.text("User: ", is_sampled=False, is_content=False)
                # The template emits every image part before any text
                # part, whatever order the caller listed them in.
                for item in parts:
                    if isinstance(item, dict) and _is_image_part(item):
                        emit_image(item)
                for item in parts:
                    text = self._text_of(item)
                    if text:
                        em.text(text, is_sampled=False, is_content=True)
                em.text("\n", is_sampled=False, is_content=False)

            elif role == "assistant":
                # ``Assistant:\n`` is the generation prompt the template
                # injects; the model resumes after it and samples through
                # ``</s>``, its stop token.
                em.text("Assistant:\n", is_sampled=False, is_content=False)
                for item in parts:
                    text = self._text_of(item)
                    if text:
                        em.text(text, is_sampled=True, is_content=True)
                em.special(self._eos, is_sampled=True, is_content=True)

            else:
                raise ValueError(f"Unexpected message role: {role}")

        if add_generation_prompt:
            em.set_msg_idx(-1)
            em.text("Assistant:\n", is_sampled=False, is_content=False)

        em.finalize()

        mm_data: MultiModalData | None = None
        if mm_hashes or mm_placeholders or mm_items:
            mm_data = MultiModalData(
                mm_hashes=mm_hashes,
                mm_placeholders=mm_placeholders,
                mm_items=mm_items,
            )

        return RenderedTokens(
            token_ids=em.token_ids,
            message_indices=em.message_indices,
            sampled_mask=em.sampled,
            is_content=em.is_content,
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
            multi_modal_data=mm_data,
        )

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

    def parse_response(
        self,
        token_ids: list[int],
        *,
        tools: list[ToolSpec] | None = None,  # noqa: ARG002 — no tool format
    ) -> ParsedResponse:
        ids = _strip_stop_tokens(list(token_ids), {self._eos})
        if not ids:
            return ParsedResponse(content="")
        return ParsedResponse(
            content=self._tokenizer.decode(ids, skip_special_tokens=False)
        )

    def get_stop_token_ids(self) -> list[int]:
        return [self._eos]

    def bridge_to_next_turn(
        self,
        previous_prompt_ids: list[int],
        previous_completion_ids: list[int],
        new_messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        previous_multi_modal_data: MultiModalData | None = None,
    ) -> "RenderedTokens | None":
        """Always declines — PaddleOCR-VL's template is single-turn.

        The template reopens ``User: `` inside the same flat stream with
        no turn delimiter after ``</s>``, so a prior turn cannot be
        extended without re-deriving the boundary from raw token ids.
        Returning ``None`` sends the caller to a full re-render, which
        is exact.
        """
        return None
