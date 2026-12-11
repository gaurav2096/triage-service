"""Save/load the light model. Retrains automatically if the artifact is
missing or was pickled by a different scikit-learn version (pickles are not
portable across versions)."""
from __future__ import annotations

import logging
import os
import warnings

import joblib
import sklearn

from .model import LightModel

log = logging.getLogger(__name__)


def save(model: LightModel, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(model, path, compress=3)


def load(path: str) -> LightModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(path)
    built_with = model.meta.get("sklearn_version")
    if built_with != sklearn.__version__:
        raise RuntimeError(f"artifact built with scikit-learn {built_with}, running {sklearn.__version__}")
    return model


def load_or_train(path: str, data_path: str) -> LightModel:
    try:
        return load(path)
    except Exception as exc:  # missing, corrupt or version mismatch
        log.warning("Could not load %s (%s); training from %s", path, exc, data_path)
    from .training import load_tickets, train

    model = train(load_tickets(data_path), verbose=False)
    try:
        save(model, path)
    except OSError as exc:
        log.warning("Could not save model to %s: %s", path, exc)
    return model
