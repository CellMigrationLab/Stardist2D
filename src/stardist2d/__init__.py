"""StarDist 2D (ZeroCostDL4Mic port) for LabConstrictor: training, quality control and prediction.

Importing the package is light (no TensorFlow): the LabConstrictor installer checks
``import stardist2d`` at the end of every installation. It selects Keras 2 for TensorFlow,
and on Windows turns off TensorFlow's oneDNN optimisations (:mod:`stardist2d.keras_backend`),
before any module imports it.
"""

from __future__ import annotations

from stardist2d.keras_backend import turn_off_onednn_on_windows, use_legacy_keras

use_legacy_keras()
turn_off_onednn_on_windows()

__version__ = "1.2.3"
"""Package version; moves with the notebook's ``current_version`` and the release tag."""

__all__ = ["__version__"]
