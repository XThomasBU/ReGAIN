"""Clip lists (CPU only, no downloads)."""
import json

from regain.prepare_data import DEFAULT_LISTS, cia_origin, load_lists


def test_cia_origins_from_file_names():
    assert cia_origin("charades_001YG_25.0_30.6") == {"dataset": "charades", "video": "001YG", "start": 25.0, "end": 30.6}
    assert cia_origin("ssv2_100006") == {"dataset": "ssv2", "video": "100006"}
    assert cia_origin("something_else") is None


def test_shipped_lists_resolve_to_sources():
    clips = load_lists(DEFAULT_LISTS)
    assert len(clips) == 52054 + 200
    assert all(c["origin"] is not None for c in clips)
    llava = [c for c in clips if c["path"].startswith("llava/")]
    assert len(llava) == 25070 and all(c["origin"]["subset"] for c in llava)
    held = set(json.loads((DEFAULT_LISTS[0].parent / "cia_heldout_exclude.json").read_text()))
    train_cia = {c["path"][4:-4] for c in clips[:52054] if c["path"].startswith("cia/")}
    assert not train_cia & held
