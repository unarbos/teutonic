"""MINI3 Kimi tokenizer compatibility with the pinned document encoding."""

import base64
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from teutonic.evaluator import mini_duel


@pytest.fixture
def kimi_reference(monkeypatch):
    reference = SimpleNamespace(
        eos_id=163585,
        special_tokens={"[BOS]": 163584, "[EOS]": 163585},
        encode=Mock(side_effect=lambda text: list(text.encode())),
    )
    cls = SimpleNamespace(from_pretrained=lambda *args, **kwargs: reference)
    monkeypatch.setitem(
        sys.modules,
        "transformers.dynamic_module_utils",
        SimpleNamespace(get_class_from_dynamic_module=lambda *args, **kwargs: cls),
    )
    return reference


def test_mini3_gigatoken_mixed_batch(tmp_path, kimi_reference):
    pytest.importorskip("gigatoken")
    # A byte-only vocabulary makes every expected ID explicit, including a
    # special token that straddles the Kimi 25,000-character split.
    (tmp_path / "tiktoken.model").write_bytes(
        b"".join(base64.b64encode(bytes([i])) + f" {i}\n".encode() for i in range(256))
    )
    tokenizer = mini_duel.mini_tokenizer(tmp_path, 3, "gigatoken")
    rare = "x\U000331c3"
    split = "x" * 24_999 + "[EOS]"
    texts = ["[BOS]中", rare, "", split, "[EOS]"]
    eos = kimi_reference.eos_id
    expected = [
        [163584, *"中".encode(), eos],
        [*rare.encode(), eos],
        [eos],
        [*split.encode(), eos],
        [eos, eos],
    ]
    assert tokenizer.encode(texts) == expected
    kimi_reference.encode.assert_called_once_with(rare)
    assert [tokenizer.encode([text])[0] for text in texts] == expected
    assert tokenizer.encode([]) == []


def test_mini3_reference_backend_needs_no_gigatoken_or_rank_file(tmp_path, kimi_reference):
    tokenizer = mini_duel.mini_tokenizer(tmp_path, 3, "reference")
    assert tokenizer.encode(["a", "b"]) == [[97, 163585], [98, 163585]]
    assert kimi_reference.encode.call_count == 2
    with pytest.raises(ValueError, match="unknown tokenizer backend"):
        mini_duel.mini_tokenizer(tmp_path, 3, "other")


def test_mini3_run_limits_and_chunk_reset():
    pieces = mini_duel._kimi_pieces
    exact = "中" * 25_000 + " " * 25_000
    assert list(pieces(exact)) == [exact]
    assert list(pieces(exact + "\t" + "x" * 50_001)) == [
        exact,
        "\t" + "x" * 25_000,
        "x" * 25_000,
        "x",
    ]
    chunk = "a " * 199_999 + "xy"
    assert list(pieces(chunk + "z" * 25_000)) == [chunk, "z" * 25_000]
