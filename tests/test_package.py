"""The package imports without TensorFlow and selects Keras 2 before TensorFlow is imported."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import stardist2d
from stardist2d import keras_backend

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter with src/ on the path (so module state starts clean)."""
    chosen_by_the_package = {"TF_USE_LEGACY_KERAS", "TF_ENABLE_ONEDNN_OPTS"}
    full_env = {key: value for key, value in os.environ.items() if key not in chosen_by_the_package}
    full_env.update({"PYTHONPATH": str(ROOT / "src"), **(env or {})})
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=full_env, check=False)


def test_import_is_light_and_selects_legacy_keras():
    result = _run(
        "import os, sys, stardist2d; "
        "print(os.environ['TF_USE_LEGACY_KERAS'], 'tensorflow' in sys.modules, 'stardist' in sys.modules)"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["1", "False", "False"]


def test_an_explicit_choice_is_respected():
    result = _run("import os, stardist2d; print(os.environ['TF_USE_LEGACY_KERAS'])", env={"TF_USE_LEGACY_KERAS": "0"})
    assert result.stdout.strip() == "0"


def test_import_turns_off_onednn_on_windows_only():
    """oneDNN made the network about 200 times slower on a Windows Core Ultra laptop; other systems keep the default."""
    result = _run("import os, stardist2d; print(os.environ.get('TF_ENABLE_ONEDNN_OPTS', 'unset'))")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ("0" if sys.platform == "win32" else "unset")


@pytest.mark.parametrize(("system", "expected"), [("Windows", "0"), ("Linux", None), ("Darwin", None)])
def test_onednn_is_turned_off_on_windows_only(monkeypatch, system, expected):
    monkeypatch.delenv("TF_ENABLE_ONEDNN_OPTS", raising=False)
    keras_backend.turn_off_onednn_on_windows(system)
    assert os.environ.get("TF_ENABLE_ONEDNN_OPTS") == expected


def test_an_explicit_onednn_choice_is_respected(monkeypatch):
    monkeypatch.setenv("TF_ENABLE_ONEDNN_OPTS", "1")
    keras_backend.turn_off_onednn_on_windows("Windows")
    assert os.environ["TF_ENABLE_ONEDNN_OPTS"] == "1"


def _fake_tensorflow(layer_module):
    """A stand-in for TensorFlow whose tf.keras.layers.Layer comes from *layer_module* (as the real check reads)."""
    layer = type("Layer", (), {"__module__": layer_module})
    return types.SimpleNamespace(keras=types.SimpleNamespace(layers=types.SimpleNamespace(Layer=layer)))


def test_tensorflow_imported_first_with_keras_3_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", _fake_tensorflow("tf_keras.src.engine.base_layer"))
    monkeypatch.setenv("TF_USE_LEGACY_KERAS", "0")
    with pytest.raises(keras_backend.KerasBackendError, match="Import stardist2d first"):
        keras_backend.check_keras_backend()
    monkeypatch.setenv("TF_USE_LEGACY_KERAS", "1")
    keras_backend.check_keras_backend()
    # The variable set too late: TensorFlow already loaded Keras 3 (audit finding 10).
    monkeypatch.setitem(sys.modules, "tensorflow", _fake_tensorflow("keras.src.layers.layer"))
    with pytest.raises(keras_backend.KerasBackendError, match="already uses Keras 3"):
        keras_backend.check_keras_backend()


def test_version_is_pep440():
    from packaging.version import Version

    assert str(Version(stardist2d.__version__)) == stardist2d.__version__
