"""Offline deterministic tests for Ch7 Huffman and FLC text steganography codecs."""

from __future__ import annotations

import pytest

from dive_llms.ch7_stega import (
    StegaError,
    build_flc_codebook,
    build_huffman_codebook,
    run_offline_stega_demo,
    validate_bitstream,
)


def test_huffman_codebook_is_prefix_free() -> None:
    probs = (0.4, 0.25, 0.15, 0.1, 0.06, 0.04)
    book = build_huffman_codebook(probs)
    assert len(book) == len(probs)
    codes = list(book.values())
    for i, c1 in enumerate(codes):
        for j, c2 in enumerate(codes):
            if i != j:
                assert not c1.startswith(c2)


def test_flc_codebook_validates_power_of_two() -> None:
    book = build_flc_codebook(8)
    assert book == {0: "000", 1: "001", 2: "010", 3: "011", 4: "100", 5: "101", 6: "110", 7: "111"}
    with pytest.raises(StegaError, match="power of 2"):
        build_flc_codebook(6)


@pytest.mark.parametrize("method", ["huffman", "flc"])
def test_offline_stega_round_trip_is_lossless(method: str) -> None:
    payload = "1011001011100010101"
    result = run_offline_stega_demo(bits=payload, method=method)  # type: ignore[arg-type]
    assert result.lossless is True
    assert result.embedded_bits == payload
    assert result.recovered_bits == payload


def test_validate_bitstream_rejects_non_binary() -> None:
    with pytest.raises(StegaError):
        validate_bitstream("10201")
    with pytest.raises(StegaError):
        validate_bitstream("   ")
