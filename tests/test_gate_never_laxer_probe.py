"""The deny check reads a text with no $' or $" once instead of seven ways
(public #3013). It must answer as main's seven readings did, never laxer.

Two checks over tests/gate_never_laxer_probe.py's texts (dollar quotes in
many places, near misses with no dollar quote, ordinary text, seeded fuzz):

1. In this process: normalize_for_deny against main's seven readings as they
   were (copied below), on each text and on it joined the shell's way, and
   text_rules with each on macOS, Windows and Linux.
2. Main's tree against this one, each in its own process, when git can give
   main (GATE_PROBE_MAIN_REF, default origin/main). The script runs the same
   check by hand on any two trees.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from freefall.safety import gate
from freefall.safety.gate import (
    READINGS_SEP,
    SafetyGate,
    ansi_c_strings,
    ansi_c_strings_v1,
    join_continuations,
    normalize_for_deny,
)

import gate_never_laxer_probe as probe
from brain_host import as_brain_host

ROOT = Path(__file__).resolve().parents[1]


def mains_normalize_for_deny(text: str) -> str:
    """normalize_for_deny as main has it before #3013: every text read seven
    ways, whatever it holds. A copy, so this test still compares against
    main once the change is in."""
    out = re.sub(r"\$\{IFS\}|\$IFS", " ", text)
    out = re.sub(r"\\\r?\n", " ", out)
    readings = dict.fromkeys(
        [ansi_c_strings_v1(out)]
        + [
            ansi_c_strings(out, q, c, legacy)
            for q, c, legacy in (
                (True, True, False),
                (True, False, False),
                (True, True, True),
                (True, False, True),
                (False, True, False),
                (False, False, False),
            )
        ]
    )
    done = []
    for r in readings:
        r = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", r)
        done.append(re.sub(r"\\(?=[A-Za-z0-9./-])", "", r))
    return READINGS_SEP.join(dict.fromkeys(done))


@pytest.fixture(scope="module")
def texts():
    return probe.corpus(n_fuzz=20_000, fixture=True)


def test_the_probe_texts_cover_both_paths(texts):
    dq = [t for t in texts if "$'" in t or '$"' in t]
    assert len(dq) > 4_000 and len(texts) - len(dq) > 20_000
    # Main denies plenty of them, so "never laxer" is not checked on allowed text only.
    assert sum(1 for t in probe.dollar_quote_cases() if gate.DENY_TEXT.search(mains_normalize_for_deny(t))) > 1_000
    assert sum(1 for t in probe.near_misses() if gate.DENY_TEXT.search(mains_normalize_for_deny(t))) > 500


def test_normalize_for_deny_reads_every_text_as_mains_seven_readings(texts):
    changed = []
    for t in texts:
        for v in dict.fromkeys((t, join_continuations(t))):
            if normalize_for_deny(v) != mains_normalize_for_deny(v):
                changed.append(v)
    assert not changed, changed[:20]


def test_the_gate_is_never_laxer_than_with_mains_readings(monkeypatch):
    # The verdicts themselves, on the hand-made texts (the fuzz is covered by
    # the equality above): text_rules with this normalize_for_deny, then with
    # main's.
    texts = list(dict.fromkeys(probe.dollar_quote_cases() + probe.near_misses() + probe.ordinary_text()))
    gates = {}
    for p in probe.PLATFORMS:
        as_brain_host(monkeypatch, p)
        gates[p] = SafetyGate(platform=p)
    as_brain_host(monkeypatch, "macos")

    def answers():
        return [{p: getattr(g.text_rules(t), "action", None) for p, g in gates.items()} for t in texts]

    now = answers()
    with monkeypatch.context() as m:
        m.setattr(gate, "normalize_for_deny", mains_normalize_for_deny)
        before = answers()
    laxer = [
        (t, p, before[i][p], now[i][p])
        for i, t in enumerate(texts)
        for p in probe.PLATFORMS
        if probe.RANK[now[i][p]] < probe.RANK[before[i][p]]
    ]
    assert not laxer, laxer[:20]
    assert sum(1 for b in before if "deny" in b.values()) > 1_500


def _main_tree(tmp_path: Path) -> Path:
    ref = os.environ.get("GATE_PROBE_MAIN_REF", "origin/main")
    git = shutil.which("git")
    if git is None:
        pytest.skip("no git to give main's tree")
    tar = tmp_path / "main.tar"
    got = subprocess.run(
        [git, "-C", str(ROOT), "archive", "--format=tar", "-o", str(tar), ref, "src"], capture_output=True
    )
    if got.returncode != 0:
        pytest.skip(f"git has no {ref} here: {got.stderr.decode(errors='replace').strip()[:200]}")
    dest = tmp_path / "main"
    with tarfile.open(tar) as tf:
        tf.extractall(dest, filter="data")
    return dest


def test_this_tree_is_never_laxer_than_mains_tree(tmp_path):
    main = _main_tree(tmp_path)
    texts = probe.corpus(n_fuzz=5_000, fixture=False)
    r = probe.probe(main, ROOT, texts)
    assert Path(r["main_src"]).is_relative_to(main.resolve()), r["main_src"]
    assert Path(r["pr_src"]).is_relative_to(ROOT.resolve()), r["pr_src"]
    assert r["main_denies"] > 1_000
    assert not r["laxer"], r["laxer"][:20]
    assert not r["changed"], r["changed"][:20]
