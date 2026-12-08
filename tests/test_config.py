"""The serving configuration: presets, overrides and layer selection (no GPU needed)."""
import argparse

import pytest

from vlmserve.config import ServingConfig


def parse(*flags):
    parser = argparse.ArgumentParser()
    ServingConfig.add_arguments(parser)
    return ServingConfig.from_args(parser.parse_args(list(flags)))


def test_preset_then_override():
    config = parse("--preset", "stream42", "--stream", "30", "--pageable")
    assert (config.precision, config.stream, config.pinned, config.table_on_cpu) == ("bf16", "30", False, True)


def test_streamed_layers_last_k_and_ranges():
    assert ServingConfig(stream="3").streamed_layers(42) == [39, 40, 41]
    assert ServingConfig(stream="0").streamed_layers(42) == []
    assert ServingConfig(stream="0-1,40-41").streamed_layers(42) == [0, 1, 40, 41]
    with pytest.raises(ValueError):
        ServingConfig(stream="43").streamed_layers(42)


def test_quantized_must_be_resident():
    assert parse("--preset", "nf4").quantized
    assert parse("--precision", "int8").table_on_cpu is False
    assert parse("--precision", "bf16").table_on_cpu is True
    with pytest.raises(ValueError):
        parse("--precision", "nf4", "--stream", "21", "--table", "gpu")
    with pytest.raises(ValueError):
        parse("--accelerate", "--stream", "21")
