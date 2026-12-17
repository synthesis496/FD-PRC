import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]


def test_recovery_script_produces_finite_error_traces(monkeypatch):
    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda self, path, **kwargs: saved.append(path))
    result = runpy.run_path(str(ROOT / "scripts" / "fig3_recovery.py"))

    n_test = len(result["u"]) - result["n_tr"] - 1
    for name in ("err_no", "err_h"):
        assert result[name].shape == (n_test,)
        assert np.isfinite(result[name]).all()
    assert result["perturb_at"] > result["n_tr"]
    assert result["heal"].input_anomaly_count >= 1
    assert result["mae_h"] < 0.85 * result["mae_no"]
    start = result["perturb_at"] - result["n_tr"]
    assert result["mae_h"] == np.mean(result["err_h"][start:start + 20])
    assert result["mae_no"] == np.mean(result["err_no"][start:start + 20])
    figures = ROOT / "docs" / "figures"
    assert saved == [figures / "fig3_recovery.png", figures / "fig3_recovery.svg"]


def test_physics_verifier_runs_outside_repository(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_physics.py")],
        cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    assert result.stdout.count("| PASS") == 6


def test_physics_verifier_reports_failure(monkeypatch, capsys):
    script = runpy.run_path(str(ROOT / "scripts" / "verify_physics.py"))

    def fail():
        raise AssertionError("check failed")

    main = script["main"]
    monkeypatch.setitem(main.__globals__, "TESTS", [("Broken check", fail)])
    assert main() == 1
    assert "FAIL: check failed" in capsys.readouterr().out
