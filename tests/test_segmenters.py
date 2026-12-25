"""Tests for cutting long segments, with fake speech detection models."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import audformat
import pandas as pd
import pytest

from nkululeko.segmenting.split import split_segment


@pytest.mark.parametrize(
    "segment, expected",
    [
        ((0, 25), [(0, 10), (10, 20), (20, 25)]),
        # a rest shorter than min_length is added to the part before
        ((0, 21), [(0, 10), (10, 21)]),
        ((0, 11), [(0, 11)]),
        ((0, 22), [(0, 10), (10, 20), (20, 22)]),
        ((5, 25), [(5, 15), (15, 25)]),
        ((0, 10), [(0, 10)]),
        # short segments are kept if they were not cut
        ((30, 31), [(30, 31)]),
    ],
)
def test_split_segment(segment, expected):
    assert split_segment(*segment, min_length=2, max_length=10) == expected


SPEECH = [(0, 25), (30, 31)]
CUT = [(0, 10), (10, 20), (20, 25), (30, 31)]


def seconds(index):
    return [(s.total_seconds(), e.total_seconds()) for _, s, e in index]


def import_fresh(name, monkeypatch):
    # remove it afterwards, so that no other test gets the fake model
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    return importlib.import_module(name)


def test_silero_keeps_all_speech(monkeypatch):
    """GH bagustris/nkululeko#89: the rest and short segments were lost."""

    def timestamps(*args, **kwargs):
        return [{"start": s * 16000, "end": e * 16000} for s, e in SPEECH]

    utils = (timestamps, None, MagicMock(), None, None)
    with patch("torch.hub.load", return_value=(None, utils)):
        module = import_fresh("nkululeko.segmenting.seg_silero", monkeypatch)
    segmenter = module.Silero_segmenter(not_testing=False)
    assert seconds(segmenter.get_segmentation(("a.wav",), 2, 10)) == CUT


def test_pyannote_keeps_all_speech(monkeypatch, tmp_path):
    """Results in the cache must not be used for other lengths."""
    turns = [
        (SimpleNamespace(start=s, end=e), f"s{i}") for i, (s, e) in enumerate(SPEECH)
    ]
    pipeline = MagicMock(return_value=SimpleNamespace(speaker_diarization=turns))
    audio = MagicMock()
    audio.Pipeline.from_pretrained.return_value = pipeline
    monkeypatch.setitem(sys.modules, "pyannote", MagicMock(audio=audio))
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    module = import_fresh("nkululeko.segmenting.seg_pyannote", monkeypatch)
    options = {"hf_token": "x", "max_length": "10"}
    util = MagicMock()
    util.config_val.side_effect = lambda section, key, default: options.get(
        key, default
    )
    util.get_path.return_value = str(tmp_path)
    monkeypatch.setattr(module, "Util", lambda *args: util)

    df = pd.DataFrame(
        {"emotion": ["happy"]}, index=audformat.segmented_index(["a.wav"], [0], [40])
    )
    segmenter = module.Pyannote_segmenter()
    result = segmenter.segment_dataframe(df)
    assert seconds(result.index) == CUT
    assert list(result["speaker"]) == ["s0", "s0", "s0", "s1"]
    assert seconds(segmenter.segment_dataframe(df).index) == CUT
    assert pipeline.call_count == 1  # the second time from the cache

    options["max_length"] = "20"
    assert seconds(segmenter.segment_dataframe(df).index) == [
        (0, 20),
        (20, 25),
        (30, 31),
    ]
