"""Lưu/tải model artifact cho MLP tim mạch 70K (.npz + .json)."""

import json
import os
from datetime import datetime
import numpy as np

SCHEMA_VERSION = "1.0"


def _base_paths(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    return (
        os.path.join(base_dir, "weights.npz"),
        os.path.join(base_dir, "metadata.json"),
    )


def save_model_artifact(model, base_dir, config=None, metrics=None, threshold=0.5, history=None):
    weights_path, metadata_path = _base_paths(base_dir)
    np.savez(
        weights_path,
        W1=model["W1"], b1=model["b1"],
        W2=model["W2"], b2=model["b2"],
        W3=model["W3"], b3=model["b3"],
        mean=model["mean"], std=model["std"],
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": config or {},
        "metrics": metrics or {},
        "threshold": float(threshold),
        "training_history": history or [],
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return weights_path, metadata_path


def load_model_artifact(base_dir):
    weights_path, metadata_path = _base_paths(base_dir)
    if not (os.path.exists(weights_path) and os.path.exists(metadata_path)):
        return None
    with np.load(weights_path) as data:
        model = {
            "W1": data["W1"], "b1": data["b1"],
            "W2": data["W2"], "b2": data["b2"],
            "W3": data["W3"], "b3": data["b3"],
            "mean": data["mean"], "std": data["std"],
        }
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Schema version không khớp: {metadata.get('schema_version')} != {SCHEMA_VERSION}")
    model["threshold"] = metadata.get("threshold", 0.5)
    model["metadata"] = metadata
    return model
