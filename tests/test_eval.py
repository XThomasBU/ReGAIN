"""eval/evaluate.py scoring, without a GPU."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def ev(monkeypatch):
    spec = importlib.util.spec_from_file_location("regain_eval", REPO / "eval" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "regain_eval", mod)
    spec.loader.exec_module(mod)
    return mod


def test_answer_parsing(ev):
    assert [ev._yes_no(x) for x in ("Yes.", "no", "The answer is: yes", "maybe")] == [1, 0, 1, -1]
    assert [ev._a_b(x) for x in ("A", "(B)", "Answer: a", "none")] == [1, 0, 1, -1]


def test_scoring_timeblind_groups_and_vinoground_pairs(ev, tmp_path, monkeypatch):
    recs = [{"index": i, "type": "yes_no", "response": r} for i, r in enumerate(["Yes.", "No", "no", "yes",     # group 0 all right
                                                                                  "Yes", "Yes", "No", "Yes"])]  # group 1: one wrong
    s = ev.score_timeblind(recs)
    assert s["I_Acc"] == 50.0 and s["Acc"] == 87.5 and s["Q_Acc"] == 75.0 and s["V_Acc"] == 75.0 and s["groups"] == 2
    (tmp_path / "vinoground.csv").write_text("index,major,minor\n0,action,\n1,object,\n")
    monkeypatch.setenv("VINOGROUND_DIR", str(tmp_path))
    vr = [{"split": sp, "idx": f"{i}_{p}", "gt": "A", "response": "A" if (i == 0 or sp == "text") else "B"}
          for i in (0, 1) for sp in ("text", "video") for p in ("pos", "neg")]
    v = ev.score_vinoground(vr)
    assert (v["text"], v["video"], v["group"], v["pairs"]) == (100.0, 50.0, 50.0, 2)
