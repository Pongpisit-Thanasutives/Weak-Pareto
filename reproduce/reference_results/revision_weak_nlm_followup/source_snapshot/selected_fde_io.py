"""Save/load selected governing FDEs as simple JSON records.

The file format is intentionally lightweight and independent of any downstream
refinement/simulation code:

    {
      "format": "selected_governing_fde_v1",
      "dataset_name": "paper_FADE_tsfade_fft",
      "alpha": 0.8,
      "terms": [
        {"power": 0, "beta": 1.0, "coefficient": -1.0, "side": "spectral_directional"},
        {"power": 0, "beta": 1.7, "coefficient": 0.5, "side": "spectral_directional"}
      ],
      "equation": "D_t^0.8 u = ..."
    }

The word ``side`` means the spatial derivative convention used for the RHS
operator, not the PDE equation side. All listed terms are RHS terms.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import json
import time
import math

import numpy as np

from temporal_modes import model_mode


FORMAT_VERSION = "selected_governing_fde_v1"


def _model_to_dict(model_or_dict: Any) -> dict[str, Any]:
    """Return a JSON-compatible selected-model dictionary.

    Accepts either a ``PDEModel`` object from ``pareto_fde_discovery`` or a dict
    such as ``summary["selected"]``.
    """
    if hasattr(model_or_dict, "to_dict"):
        return model_or_dict.to_dict()
    if isinstance(model_or_dict, dict):
        return dict(model_or_dict)
    raise TypeError("Expected a PDEModel or a selected-model dictionary")


def _spatial_kind(config: Any | None, dataset_name: str | None) -> str | None:
    if config is not None:
        if config.backend == "spectral_l1":
            return "riesz" if config.spectral_riesz else "spectral_directional"
        return config.regularized_space_kind
    if dataset_name in {
        "synthetic_space_fractional_RD", "synthetic_time_space_fractional_RD", "synthetic_two_fractional_rhs",
    }:
        return "riesz"
    if dataset_name == "paper_FADE_tsfade_fft":
        return "spectral_directional"
    return None


def infer_spatial_side(*, config: Any | None = None, dataset_name: str | None = None, default: str = "left") -> str:
    """Resolve the finite side or periodic convention for a strong-form model."""
    kind = _spatial_kind(config, dataset_name)
    if kind == "riesz":
        return "riesz_like"
    if kind == "spectral_directional":
        return "spectral_directional"
    return str(getattr(config, "regularized_space_side", default))


def _json_diagnostics(value: Any) -> Any:
    """Convert missing diagnostic floats to standard JSON null."""
    if isinstance(value, np.ndarray):
        return _json_diagnostics(value.tolist())
    if isinstance(value, np.generic):
        return _json_diagnostics(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_diagnostics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_diagnostics(item) for item in value]
    return value


def selected_model_to_fde_dict(
    model_or_dict: Any,
    *,
    dataset_name: str | None = None,
    config: Any | None = None,
    side: str | None = None,
    sides: Sequence[str] | None = None,
    operator: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a Pareto-selected model into a portable selected-FDE dict.

    Parameters
    ----------
    model_or_dict:
        Either the ``PDEModel`` returned by ``select_model`` or a dictionary such
        as ``summary['selected']``.
    dataset_name:
        Dataset identifier used for traceability.
    config:
        Pareto ``DiscoveryConfig`` used to infer spatial derivative side.
    side:
        One spatial operator side applied to all RHS terms. Use this when you
        know the selected terms should all be left-sided or Riesz-like.
    sides:
        Optional per-term spatial operator sides. Overrides ``side``.
    operator:
        Actual weak feature-bank choices, if supplied. These override the strong backend defaults.
    metadata:
        Extra JSON-serializable metadata to store with the file.
    """
    selected = _model_to_dict(model_or_dict)
    alpha = float(selected.get("alpha", selected.get("r", selected.get("time_order"))))
    raw_terms = selected.get("terms")
    if raw_terms is None:
        p_tuple = selected.get("p_tuple", [])
        beta_tuple = selected.get("beta_tuple", [])
        if len(p_tuple) != len(beta_tuple):
            raise ValueError("p_tuple and beta_tuple must have one entry per RHS term")
        raw_terms = list(zip(p_tuple, beta_tuple))
    coefs = selected.get("coefficients", [])
    if sides is not None and len(sides) != len(raw_terms):
        raise ValueError("sides must have one entry per selected RHS term")
    if len(coefs) and len(coefs) != len(raw_terms):
        raise ValueError("coefficients must have one entry per selected RHS term")
    if not math.isfinite(alpha):
        raise ValueError("the selected temporal order must be finite")
    convention = dict(operator or {})
    kind = convention.get("space_kind", _spatial_kind(config, dataset_name))
    default_side = convention.get("space_side", infer_spatial_side(config=config, dataset_name=dataset_name))
    if kind == "riesz":
        default_side = "riesz_like"
    elif kind == "spectral_directional":
        default_side = "spectral_directional"
    default_side = side or default_side
    if config is not None:
        convention.setdefault("time_kind", "caputo" if config.backend == "spectral_l1" else config.regularized_time_kind)
    convention.update(space_kind=kind, space_side=default_side)

    terms: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_terms):
        if isinstance(raw, dict):
            power = int(raw["power"] if "power" in raw else raw["p"])
            beta = float(raw["beta"] if "beta" in raw else raw["q"])
            coefficient = raw.get("coefficient", coefs[i] if i < len(coefs) else None)
            term_side = raw.get("side", default_side)
        else:
            power = int(raw[0])
            beta = float(raw[1])
            coefficient = coefs[i] if i < len(coefs) else None
            term_side = default_side
        if coefficient is None:
            raise ValueError(f"missing coefficient for RHS term {i + 1}")
        coef = float(coefficient)
        if not math.isfinite(beta) or not math.isfinite(coef):
            raise ValueError("selected spatial orders and coefficients must be finite")
        if sides is not None:
            term_side = str(sides[i])
        terms.append({"power": power, "beta": beta, "coefficient": coef, "side": str(term_side)})

    out = {
        "format": FORMAT_VERSION,
        "dataset_name": dataset_name,
        "name": f"{dataset_name or 'unknown_dataset'}_pareto_selected",
        "alpha": alpha,
        "alpha_mode": model_mode(alpha, selected.get("alpha_mode")),
        "operator": convention,
        "terms": terms,
        "equation": selected.get("equation", ""),
        "source": "pareto_discovery",
        "created_unix_time": time.time(),
        "pareto_selected": _json_diagnostics(selected),
    }
    if metadata:
        out["metadata"] = dict(metadata)
    return out


def save_selected_fde(
    model_or_dict: Any,
    path: str | Path,
    *,
    dataset_name: str | None = None,
    config: Any | None = None,
    side: str | None = None,
    sides: Sequence[str] | None = None,
    operator: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a Pareto-selected governing FDE to a JSON file.

    Returns the resolved ``Path`` to the written file.
    """
    path = Path(path)
    payload = selected_model_to_fde_dict(
        model_or_dict,
        dataset_name=dataset_name,
        config=config,
        side=side,
        sides=sides,
        operator=operator,
        metadata=metadata,
    )
    contents = json.dumps(payload, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents + "\n", encoding="utf-8")
    return path


def load_selected_fde_dict(path: str | Path) -> dict[str, Any]:
    """Load a selected-FDE JSON file as a dictionary."""
    path = Path(path)
    with path.open("r") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    if payload.get("format") not in {FORMAT_VERSION, None}:
        raise ValueError(f"Unsupported selected FDE format: {payload.get('format')!r}")
    if "alpha" not in payload or "terms" not in payload:
        raise ValueError("Selected FDE JSON must contain top-level 'alpha' and 'terms'")
    return payload
