import tempfile
from pathlib import Path

from promptlab.cli import main
from promptlab.config import load_suite
from promptlab.metrics import summarize
from promptlab.runner import run_suite

SUITE = str(Path(__file__).resolve().parent.parent / "suites" / "starter.yaml")


def _run(tmp):
    suite = load_suite(SUITE)
    for t in suite.targets:
        t.provider = "mock"
    return summarize(run_suite(suite, cache_dir=f"{tmp}/cache", out_jsonl=f"{tmp}/results.jsonl"))


def test_starter_suite_runs_and_separates_targets():
    with tempfile.TemporaryDirectory() as tmp:
        s = _run(tmp)
        tg = s["targets"]
        assert tg["mock-improved"]["pass_rate"] >= tg["mock-baseline"]["pass_rate"]
        assert tg["mock-improved"]["pass_rate"] == 100.0
        assert s["n_tasks"] == 25
        # the audit log has one line per (task × target)
        assert sum(1 for _ in open(f"{tmp}/results.jsonl")) == 50


def test_kappa_is_computed_and_reasonable():
    with tempfile.TemporaryDirectory() as tmp:
        s = _run(tmp)
        assert s["kappa"]["kappa"] is not None
        assert s["kappa"]["kappa"] > 0.4  # substantial judge-vs-rule agreement on the starter suite


def test_ci_gate_exit_codes(tmp_path):
    out = str(tmp_path / "r.jsonl")
    html = str(tmp_path / "r.html")
    # gate at 0.6 passes (lowest target is 76%)
    assert main(["run", SUITE, "--provider", "mock", "--min-pass-rate", "0.6", "--jsonl", out, "--html", html]) == 0
    # gate at 0.9 fails (baseline is 76%)
    assert main(["run", SUITE, "--provider", "mock", "--min-pass-rate", "0.9", "--jsonl", out, "--html", html]) == 1
