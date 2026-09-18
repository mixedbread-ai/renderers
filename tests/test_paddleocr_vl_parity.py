"""PaddleOCR-VL renderer parity against the checkpoint's own processor.

Every case asserts token-for-token equality between
``PaddleOCRVLRenderer.render_ids`` and the reference expansion the
training pipeline uses: ``processor.apply_chat_template(tokenize=False)``
with each ``<|IMAGE_PLACEHOLDER|>`` replaced by
``image_grid_thw.prod() // merge_size**2`` copies of itself, tokenized
with ``add_special_tokens=False``.

The checkpoint is a local directory (no hub id), so the tests skip when
it is absent. Images are synthesized with PIL — nothing here touches the
network.
"""

from __future__ import annotations

import base64
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from renderers import PaddleOCRVLRendererConfig, create_renderer
from renderers.base import load_tokenizer

pytest.importorskip("PIL", reason="Pillow required for multimodal tests")

from PIL import Image, ImageDraw  # noqa: E402

CHECKPOINT = Path(
    os.environ.get(
        "PADDLEOCR_VL_CHECKPOINT",
        "/data/ocr-training/paddle_otsl_v3_20260911/run/export",
    )
)

# Production override of the checkpoint's saved ``longest_edge``.
MAX_PIXELS = 2571520

PROMPT = "Extract the text from this image."

# Arabic + Devanagari, matching the multilingual half of the corpus.
MULTILINGUAL_PROMPT = "اقرأ النص التالي. इस छवि का पाठ पढ़ें। Read the text."

TARGET = "<table><tr><td>مرحبا</td><td>नमस्ते</td></tr></table>"


pytestmark = pytest.mark.skipif(
    not (CHECKPOINT / "config.json").is_file(),
    reason=f"PaddleOCR-VL checkpoint not available at {CHECKPOINT}",
)


def _make_image(width: int, height: int) -> Image.Image:
    """A deterministic synthetic crop with some ink on it."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    step = max(4, min(width, height) // 3)
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=(20, 20, 20), width=1)
    draw.rectangle([1, 1, width - 2, height - 2], outline=(0, 0, 0))
    return image


def _data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_loaded: dict[str, object] = {}


def _processor():
    if "processor" not in _loaded:
        from transformers import AutoProcessor

        _loaded["processor"] = AutoProcessor.from_pretrained(
            str(CHECKPOINT), local_files_only=True, trust_remote_code=False
        )
    return _loaded["processor"]


@pytest.fixture(scope="module")
def processor():
    return _processor()


@pytest.fixture(scope="module")
def renderer(processor):
    tokenizer = load_tokenizer(str(CHECKPOINT))
    return create_renderer(
        tokenizer,
        PaddleOCRVLRendererConfig(max_pixels=MAX_PIXELS),
    )


def _template_messages(prompt: str, target: str | None = None):
    """Message list in the shape the checkpoint's Jinja template expects."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return messages


def _expected_ids(processor, messages, *, add_generation_prompt, image_tokens):
    """Reference stream: chat template + placeholder expansion.

    Mirrors ``training/train/paddle/preflight.py::expanded_ids``.
    """
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    chunks = rendered.split(processor.image_token)
    assert len(chunks) - 1 == len(image_tokens), (
        "chat template emitted a different number of image placeholders "
        f"({len(chunks) - 1}) than images supplied ({len(image_tokens)})"
    )
    out = chunks[0]
    for count, chunk in zip(image_tokens, chunks[1:]):
        out += processor.image_token * count + chunk
    return processor.tokenizer(out, add_special_tokens=False, truncation=False)["input_ids"]


def _num_image_tokens(processor, image: Image.Image) -> int:
    """Placeholder count the processor produces for an already-padded image."""
    image_processor = processor.image_processor
    out = image_processor(
        images=[image],
        return_tensors="np",
        size={
            "shortest_edge": image_processor.size.shortest_edge,
            "longest_edge": MAX_PIXELS,
        },
    )
    grid_thw = out["image_grid_thw"][0]
    return int(grid_thw.prod()) // (image_processor.merge_size**2)


# (id, width, height) — a landscape page crop, a portrait column, a
# square tile, and a line crop thinner than the processor's 200:1 limit.
IMAGE_SHAPES = [
    ("landscape", 640, 480),
    ("portrait", 300, 900),
    ("square", 224, 224),
    ("thin_crop", 4000, 12),
]


@pytest.fixture(params=IMAGE_SHAPES, ids=[case[0] for case in IMAGE_SHAPES])
def image_case(request):
    _, width, height = request.param
    return _make_image(width, height)


def test_prompt_only_parity(processor, renderer, image_case):
    """(a) ``add_generation_prompt=True`` prompt render, several aspect ratios."""
    from renderers.paddleocr_vl import pad_thin_image

    n = _num_image_tokens(processor, pad_thin_image(image_case))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _data_uri(image_case)}},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]

    got = renderer.render_ids(messages, add_generation_prompt=True)
    expected = _expected_ids(
        processor,
        _template_messages(PROMPT),
        add_generation_prompt=True,
        image_tokens=[n],
    )
    assert got == expected


def test_full_render_with_target_parity(processor, renderer, image_case):
    """(b) Full render including the assistant target and its EOS."""
    from renderers.paddleocr_vl import pad_thin_image

    n = _num_image_tokens(processor, pad_thin_image(image_case))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_case},
                {"type": "text", "text": PROMPT},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": TARGET}]},
    ]

    got = renderer.render_ids(messages)
    expected = _expected_ids(
        processor,
        _template_messages(PROMPT, TARGET),
        add_generation_prompt=False,
        image_tokens=[n],
    )
    assert got == expected
    assert got[-1] == processor.tokenizer.eos_token_id


def test_multilingual_prompt_parity(processor, renderer):
    """(d) Arabic + Devanagari prompt, prompt-only and full render."""
    from renderers.paddleocr_vl import pad_thin_image

    image = _make_image(512, 256)
    n = _num_image_tokens(processor, pad_thin_image(image))
    user = {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": MULTILINGUAL_PROMPT},
        ],
    }

    assert renderer.render_ids([user], add_generation_prompt=True) == _expected_ids(
        processor,
        _template_messages(MULTILINGUAL_PROMPT),
        add_generation_prompt=True,
        image_tokens=[n],
    )

    messages = [
        user,
        {"role": "assistant", "content": [{"type": "text", "text": TARGET}]},
    ]
    assert renderer.render_ids(messages) == _expected_ids(
        processor,
        _template_messages(MULTILINGUAL_PROMPT, TARGET),
        add_generation_prompt=False,
        image_tokens=[n],
    )


def test_thin_crop_padding_is_load_bearing(processor):
    """(c) The unpadded thin crop is exactly what the processor rejects."""
    from renderers.paddleocr_vl import THIN_CROP_PADDING, pad_thin_image

    thin = _make_image(4000, 12)
    with pytest.raises(ValueError, match="aspect ratio"):
        processor.image_processor(images=[thin], return_tensors="np")

    padded = pad_thin_image(thin)
    width, height = padded.size
    assert max(width, height) / min(width, height) <= (THIN_CROP_PADDING["max_aspect_ratio"])
    assert _num_image_tokens(processor, padded) > 0
    assert pad_thin_image(_make_image(640, 480)).size == (640, 480)


def test_prompt_is_prefix_of_full_render(renderer):
    """The generation prompt lands exactly where the target starts."""
    image = _make_image(320, 240)
    user = {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": PROMPT},
        ],
    }
    prompt_ids = renderer.render_ids([user], add_generation_prompt=True)
    full_ids = renderer.render_ids([user, {"role": "assistant", "content": [{"type": "text", "text": TARGET}]}])
    assert full_ids[: len(prompt_ids)] == prompt_ids


def test_multi_modal_data_anchors_placeholders(renderer):
    """``mm_placeholders`` covers exactly the placeholder run."""
    image = _make_image(448, 448)
    rendered = renderer.render(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    mm = rendered.multi_modal_data
    assert mm is not None
    assert list(mm.mm_items) == ["image"]
    assert len(mm.mm_hashes["image"]) == 1
    assert set(mm.mm_items["image"][0]) == {"pixel_values", "image_grid_thw"}

    image_token = renderer._image_token
    run = [i for i, t in enumerate(rendered.token_ids) if t == image_token]
    (placeholder,) = mm.mm_placeholders["image"]
    assert run == list(range(placeholder.offset, placeholder.offset + placeholder.length))
    assert renderer.mm_token_type_id_map == {image_token: 1}


def test_attribution_and_stop_tokens(renderer):
    """Per-token side channels line up with the message structure."""
    image = _make_image(256, 256)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": TARGET}]},
    ]
    rendered = renderer.render(messages)
    n = len(rendered.token_ids)
    assert len(rendered.message_indices) == n
    assert len(rendered.sampled_mask) == n
    assert len(rendered.is_content) == n
    assert rendered.message_roles == ["user", "assistant"]

    sampled = [t for t, s in zip(rendered.token_ids, rendered.sampled_mask) if s]
    assert sampled[-1] == renderer.get_stop_token_ids()[0]
    assert renderer._tokenizer.decode(sampled[:-1]) == TARGET

    # Assistant sampled tokens are body; the ``Assistant:\n`` opener is not.
    for is_sampled, is_content, msg_idx in zip(rendered.sampled_mask, rendered.is_content, rendered.message_indices):
        if msg_idx == 1:
            assert is_sampled == is_content


def test_parse_response_roundtrip(renderer):
    """``parse_response`` recovers the target and drops the stop token."""
    ids = renderer._tokenizer.encode(TARGET, add_special_tokens=False)
    parsed = renderer.parse_response(ids + renderer.get_stop_token_ids())
    assert parsed.content == TARGET
    assert parsed.tool_calls == []


def test_max_pixels_override_changes_token_count(processor):
    """The saved image size is overridable per run, not hardcoded."""
    tokenizer = load_tokenizer(str(CHECKPOINT))
    image = _make_image(2048, 1536)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]

    saved = create_renderer(tokenizer, PaddleOCRVLRendererConfig())
    overridden = create_renderer(tokenizer, PaddleOCRVLRendererConfig(max_pixels=MAX_PIXELS))
    saved_run = saved.render(messages, add_generation_prompt=True)
    override_run = overridden.render(messages, add_generation_prompt=True)

    saved_len = saved_run.multi_modal_data.mm_placeholders["image"][0].length
    override_len = override_run.multi_modal_data.mm_placeholders["image"][0].length
    assert override_len > saved_len


def test_pool_cache_preserves_pixels_tokens_and_features(renderer):
    import numpy as np
    from renderers.base import create_renderer_pool
    from renderers.client import _build_mm_features, _build_paddleocr_vl_features

    pool = create_renderer_pool(str(CHECKPOINT), PaddleOCRVLRendererConfig(max_pixels=MAX_PIXELS), size=4)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _data_uri(_make_image(720, 320))}},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]

    def render(_):
        return pool.render(messages, add_generation_prompt=True)

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(render, range(16)))
    expected = renderer.render(messages, add_generation_prompt=True)
    for actual in results:
        for attr in ("token_ids", "sampled_mask", "is_content", "message_indices"):
            assert getattr(actual, attr) == getattr(expected, attr)
        assert actual.multi_modal_data.mm_hashes == expected.multi_modal_data.mm_hashes
        assert actual.multi_modal_data.mm_placeholders == expected.multi_modal_data.mm_placeholders
        for name in ("pixel_values", "image_grid_thw"):
            np.testing.assert_array_equal(
                actual.multi_modal_data.mm_items["image"][0][name],
                expected.multi_modal_data.mm_items["image"][0][name],
            )
    stats = pool.image_cache.stats()
    assert stats["misses"] == 1
    assert stats["hits"] + stats["coalesced"] == 15
    uncached_features = _build_paddleocr_vl_features(expected.multi_modal_data)
    with ThreadPoolExecutor(max_workers=4) as executor:
        features = list(executor.map(lambda r: _build_mm_features(pool, r.multi_modal_data), results))
    assert all(f == uncached_features for f in features)
    assert pool.image_cache.stats()["misses"] == 2

    from vllm.entrypoints.serve.disagg.mm_serde import decode_mm_kwargs_item

    def different_image(index):
        image = _make_image(224 + index * 16, 192)
        image.putpixel((10, 10), (index, 0, 0))
        rendered = pool.render([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_uri(image)}},
            {"type": "text", "text": PROMPT},
        ]}], add_generation_prompt=True)
        return rendered, _build_mm_features(pool, rendered.multi_modal_data)

    with ThreadPoolExecutor(max_workers=4) as executor:
        distinct = list(executor.map(different_image, range(8)))
    # Decode serially: vLLM's decoder, like its encoder, has per-call state.
    for rendered, wire in distinct:
        decoded = decode_mm_kwargs_item(wire["kwargs_data"]["image"][0])
        assert wire["mm_hashes"] == rendered.multi_modal_data.mm_hashes
        for name, value in rendered.multi_modal_data.mm_items["image"][0].items():
            recovered = decoded[name].data.numpy()
            original = np.asarray(value)
            expected_value = original if recovered.shape == original.shape else original[0]
            np.testing.assert_array_equal(recovered, expected_value)


def test_image_cache_is_bounded_and_failures_are_retryable():
    import threading
    import time

    from renderers.image_cache import ImageCache

    cache = ImageCache(max_entries=2, max_bytes=1024)
    assert cache.get_or_compute("large", lambda: bytes(4096)) == bytes(4096)
    assert cache.stats()["entries"] == 0
    for key in range(5):
        cache.get_or_compute(key, lambda: b"small")
    assert cache.stats()["entries"] <= 2
    assert cache.stats()["retained_bytes"] <= 1024
    started = threading.Event()
    release = threading.Event()

    def fail():
        started.set()
        assert release.wait(5)
        raise ValueError("expected failure")

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(cache.get_or_compute, "failure", fail)
        assert started.wait(5)
        second = executor.submit(cache.get_or_compute, "failure", fail)
        deadline = time.monotonic() + 5
        while cache.stats()["coalesced"] == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert cache.stats()["coalesced"] == 1
        release.set()
        for future in (first, second):
            with pytest.raises(ValueError, match="expected failure"):
                future.result(timeout=5)
    assert cache.get_or_compute("failure", lambda: "recovered") == "recovered"


def test_mutable_image_and_disabled_cache_remain_correct(renderer):
    image = _make_image(320, 240)
    part = {"type": "image", "image": image}
    _, _, before = renderer._process_image(part)
    image.putpixel((30, 30), (255, 0, 0))
    _, _, after = renderer._process_image(part)
    assert before != after
    uncached = create_renderer(
        load_tokenizer(str(CHECKPOINT)),
        PaddleOCRVLRendererConfig(max_pixels=MAX_PIXELS, image_cache_max=0),
    )
    uncached._process_image(part)
    uncached._process_image(part)
    assert uncached.image_cache.stats()["entries"] == 0
    with pytest.raises(ValueError, match="different processors/configs"):
        uncached.share_image_cache(renderer)
