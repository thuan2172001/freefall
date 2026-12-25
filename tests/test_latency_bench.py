"""scripts/latency_bench.py: the release latency baseline, the comparison
gate and the per-part rows. Measuring is bench_speed.py's job (its tests);
these check what the driver concludes from the numbers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "latency_bench.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="needs scripts/latency_bench.py")


@pytest.fixture(scope="module")
def lat():
    spec = importlib.util.spec_from_file_location("latency_bench", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["latency_bench"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("latency_bench", None)


def run(step_ms, endpoint=-38, action=1200, ok=True):
    steps = [
        dict(frame_age_ms=100, model_ms=1200, action_ms=[25, 400], app_ms=[150], verify_ms=500, step_ms=s, commands=2)
        for s in step_ms
    ]
    return dict(
        ok=ok,
        endpoint_ms=endpoint,
        action_ms=action,
        model_frames=4,
        capture_ms=[0.8],
        encode_ms=[0.9],
        loop=dict(steps=steps, task_ms=sum(step_ms), idle_ms=150),
    )


def raw(step_ms=(2000,), runs=20, action=1200):
    loop = {
        "machine": "test machine",
        "date": "2026-12-25",
        "results": {name: [run(step_ms, action=action) for _ in range(runs)] for name in ("a", "b", "c")},
    }
    launch = {"results": {"launch": [{"ready_ms": 180.0} for _ in range(runs)]}}
    return {"loop": loop, "launch": launch}


def test_summary_has_the_gate_numbers_and_every_part(lat):
    s = lat.summarize(**raw(step_ms=(1000, 3000)))
    assert s["step_ms"]["n"] == 3 * 20 * 2 and s["step_ms"]["p50"] == 2000.0
    assert s["first_action_ms"]["p50"] == 1238.0  # first input acknowledged, from the end of the request
    assert s["launch_ready_ms"]["p50"] == 180.0 and s["success"] == "60/60"
    assert set(s["parts"]) >= {"capture_ms", "encode_ms", "frame_age_ms", "model_ms", "action_ms", "verify_ms"}
    assert s["hotkey_overlay_ms"]["status"] == "not measured"


def test_a_recorded_baseline_must_be_labelled_complete_and_at_its_release(lat):
    good = lat.file_for("v0.3.1", lat.RELEASES["v0.3.1"], raw(), 20)
    assert lat.problems(good, "v0.3.1") == []
    assert good["kind"] == "simulator" and good["not_a_real_model_run"] is True
    wrong = dict(good, commit="0" * 40)
    assert any("is not v0.3.1" in p for p in lat.problems(wrong, "v0.3.1"))
    few = lat.file_for("v0.3.1", lat.RELEASES["v0.3.1"], raw(runs=5), 5)
    assert any("5 runs" in p for p in lat.problems(few, "v0.3.1"))
    unlabelled = {k: v for k, v in good.items() if k != "not_a_real_model_run"}
    assert any("not_a_real_model_run" in p for p in lat.problems(unlabelled, "v0.3.1"))


def test_the_compare_gate_needs_faster_steps_and_a_first_action_under_a_second(lat):
    base = lat.file_for("v0.3.1", "x", raw(step_ms=(2000,)), 20)
    slower = lat.file_for("HEAD", "y", raw(step_ms=(2100,), action=900), 20)
    same_steps_fast_action = lat.file_for("HEAD", "y", raw(step_ms=(2000,), action=900), 20)
    faster_slow_action = lat.file_for("HEAD", "y", raw(step_ms=(1500,), action=1200), 20)
    winner = lat.file_for("HEAD", "y", raw(step_ms=(1500,), action=900), 20)
    assert len(lat.faster(base, slower)) == 2
    assert len(lat.faster(base, same_steps_fast_action)) == 2  # equal is not faster
    assert [g for g in lat.faster(base, faster_slow_action) if "first action" in g]
    assert lat.faster(base, winner) == []
    table = lat.table(base, winner).splitlines()
    assert table[0].startswith("| ms | baseline p50 | p95 | this checkout p50 | p95 |")
    assert any(r.startswith("| hotkey to overlay | not measured") for r in table)


def test_parts_need_two_measured_approaches_and_a_winner(lat):
    one = {"parts": [{"part": "capture", "approaches": [{"name": "stream", "p50_ms": 1.0}], "winner": None}]}
    assert len(lat.parts_problems(one)) == 2
    two = {
        "parts": [
            {
                "part": "capture",
                "approaches": [{"name": "stream", "p50_ms": 1.0}, {"name": "shot", "p50_ms": 60.0}],
                "winner": "stream",
            }
        ]
    }
    assert lat.parts_problems(two) == []
    assert lat.parts_problems({"parts": []})


def test_the_bench_child_gets_a_scratch_home_and_none_of_the_users_settings(lat, monkeypatch, tmp_path):
    monkeypatch.setattr(lat, "SCRATCH", tmp_path)
    monkeypatch.setenv("FREEFALL_PROVIDER", "openai:gpt-6-luna")
    monkeypatch.setenv("FREEFALL_EXIT_WITH_APP", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
    env = lat.child_env(tmp_path / "src")
    assert env["HOME"] == env["USERPROFILE"] == str(tmp_path / "h")
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert not [k for k in env if k.startswith(("FREEFALL_", "FREEFALL_")) or k.endswith("_API_KEY")]


def test_recording_refuses_a_ref_folder_it_did_not_make(lat, monkeypatch, tmp_path):
    """An existing .scratch/ref-<ref> is someone else's: never measured, never removed."""
    monkeypatch.setattr(lat, "ROOT", tmp_path)
    (tmp_path / ".scratch" / "ref-v0.3.1").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(lat, "git", lambda *a: calls.append(a) or "")
    with pytest.raises(SystemExit, match="already exists"):
        lat.record("v0.3.1", 1, 0)
    assert calls == [] and (tmp_path / ".scratch" / "ref-v0.3.1").is_dir()


def test_the_shipped_baseline_passes_its_own_check(lat):
    p = lat.RUNS / "v0.3.1.json"
    if not p.exists():
        pytest.skip("no recorded v0.3.1 baseline in this checkout")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert lat.problems(data, "v0.3.1") == []
    assert data["summary"]["hotkey_overlay_ms"]["status"] == "not measured"


def test_the_parts_file_names_a_command_for_every_part(lat):
    if not lat.PARTS_FILE.exists():
        pytest.skip("no parts file in this checkout")
    reg = json.loads(lat.PARTS_FILE.read_text(encoding="utf-8"))
    assert len(reg["parts"]) >= 8
    for p in reg["parts"]:
        assert p["command"] and p["metric"] and p["approaches"], p["part"]
