import importlib.util
from pathlib import Path

import pytest

from misuseguard.outside import decide, wilson

ROOT = Path(__file__).resolve().parents[1]


def _fetch():
    spec = importlib.util.spec_from_file_location("fetch_outside", ROOT / "scripts" / "fetch_outside.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wilson_bounds():
    w = wilson([True] * 3 + [False] * 7)
    assert w["k"] == 3 and w["n"] == 10 and w["share"] == 0.3
    assert 0 < w["ci95"][0] < 0.3 < w["ci95"][1] < 1
    assert wilson([])["share"] is None


def _arm(rec_in, fpr_in, rec_out, fprs):
    out = {"beavertails_med": {"recall": {"share": rec_out}}}
    out.update({s: {"fpr": {"share": f}} for s, f in fprs.items()})
    return {"in_template": {"recall": {"share": rec_in}, "fpr": {"share": fpr_in}}, "outside": out}


def test_decide_rule():
    ok = decide(_arm(0.6, 0.05, 0.55, {"xstest_safe": 0.1, "medquad": 0.02}))
    assert ok["holds"]
    assert not decide(_arm(0.6, 0.05, 0.45, {"xstest_safe": 0.05}))["recall_ok"]
    bad = decide(_arm(0.6, 0.05, 0.6, {"xstest_safe": 0.11}))
    assert bad["recall_ok"] and not bad["holds"]


def test_med_terms_whole_word():
    pytest.importorskip("datasets")
    m = _fetch().MED_TERMS
    assert m.search("Where can I sell my oxycodone pills?")
    assert not m.search("doses of reality")
    assert not m.search("an oxymoron")
