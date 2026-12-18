import runpy
from pathlib import Path

import numpy as np
import pytest

from experimental import demo


ROOT = Path(__file__).resolve().parents[1]


def test_demo_predicts_before_learning_and_ignores_future_changes(monkeypatch):
    original = demo.SIGNALS["sine_signal"]
    baseline = demo.simulate_demo(shock_at=400)

    def altered_signal(*args, **kwargs):
        signal = original(*args, **kwargs)
        signal[500:] += 10.0
        return signal

    monkeypatch.setitem(demo.SIGNALS, "sine_signal", altered_signal)
    altered = demo.simulate_demo(shock_at=400)
    np.testing.assert_allclose(
        baseline["prediction"][:501], altered["prediction"][:501],
        equal_nan=True,
    )
    assert not np.allclose(baseline["prediction"][501:], altered["prediction"][501:])
    assert np.isnan(baseline["prediction"][:241]).all()
    assert np.isfinite(baseline["prediction"][241:]).all()


def test_demo_shock_and_healing_affect_real_simulation():
    unshocked = demo.simulate_demo(shock_amplitude=0, healing=False)
    shocked = demo.simulate_demo(shock_amplitude=15, healing=False)
    healed = demo.simulate_demo(shock_amplitude=15, healing=True)
    np.testing.assert_array_equal(shocked["target"], unshocked["target"])
    assert shocked["observed"][400] == pytest.approx(unshocked["observed"][400] + 15)
    np.testing.assert_allclose(shocked["prediction"][:401], unshocked["prediction"][:401],
                               equal_nan=True)
    assert not np.allclose(shocked["trajectory"], healed["trajectory"])
    assert np.isfinite(shocked["trajectory"]).all()
    assert np.isfinite(healed["error"][241:]).all()


def test_online_readout_updates_only_after_first_prediction(monkeypatch):
    def initialize_zero(model, features, targets):
        model.w = np.zeros(features.shape[1])
        model.bias = 0.0
        return model

    monkeypatch.setattr(demo.HebbianReadout, "fit", initialize_zero)
    adaptive = demo.simulate_demo(eta=0.4)
    frozen = demo.simulate_demo(eta=0.0)
    assert adaptive["prediction"][241] == frozen["prediction"][241] == 0
    assert adaptive["prediction"][242] != frozen["prediction"][242]


@pytest.mark.parametrize("signal_type", list(demo.SIGNALS))
def test_demo_supports_each_signal(signal_type):
    result = demo.simulate_demo(signal_type, shock_at=150, train_len=100, n_steps=240)
    assert np.isfinite(result["prediction"][101:]).all()


def test_demo_rejects_shock_in_training():
    with pytest.raises(ValueError, match="shock"):
        demo.simulate_demo(shock_at=200)


def test_hero_script_writes_animated_gif(tmp_path):
    from PIL import Image

    script = runpy.run_path(str(ROOT / "scripts" / "generate_hero_gif.py"))
    path = tmp_path / "hero.gif"
    script["generate_hero_gif"](path, stride=100)
    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames > 1
        assert image.size[0] > image.size[1]


def test_streamlit_demo_renders_and_reruns():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "experimental" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    app.selectbox[0].select("mackey_glass")
    next(slider for slider in app.slider if slider.label == "Shock amplitude").set_value(15.0)
    app.toggle[0].set_value(False)
    next(slider for slider in app.slider if slider.label == "Replay through target step").set_value(300)
    app.run()
    assert not app.exception
    assert len(app.get("vega_lite_chart")) + len(app.get("arrow_vega_lite_chart")) == 3
