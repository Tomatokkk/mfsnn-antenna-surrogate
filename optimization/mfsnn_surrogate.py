"""PyTorch-backed surrogate implementation and JSON-lines model server for WSL."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from linux_mfsnn_trainer.pipeline import inspect_model_checkpoint, load_model
from mfsnn.training import predict

from .candidate import build_s11_response
from .surrogate import SurrogateInterface


class MFSNNSurrogate(SurrogateInterface):
    def __init__(self, model_path):
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.model, self.checkpoint, self.device = load_model(self.model_path)
        self._metadata = inspect_model_checkpoint(self.model_path)

    @property
    def metadata(self) -> Mapping:
        return self._metadata

    def _normalize_parameters(self, parameters: Mapping[str, float]) -> Dict[str, float]:
        expected = list(self._metadata["design_columns"])
        missing = [name for name in expected if name not in parameters]
        extra = [name for name in parameters if name not in expected]
        if missing or extra:
            raise ValueError(f"Model parameters mismatch; missing={missing}, extra={extra}")
        values = {name: float(parameters[name]) for name in expected}
        if self._metadata.get("model_domain"):
            from shared.affine_domain import AffineDomain
            domain = AffineDomain.from_dict(self._metadata["model_domain"])
            domain.encode([values[name] for name in domain.names])
        return values

    def predict_s11(self, parameters: Mapping[str, float], frequencies):
        return self.predict_batch([parameters], frequencies)[0]

    def predict_batch(
        self, parameters: Sequence[Mapping[str, float]], frequencies
    ) -> list[Dict[str, np.ndarray]]:
        designs = [self._normalize_parameters(value) for value in parameters]
        frequency = np.asarray(frequencies, dtype=float).reshape(-1)
        if not len(designs) or not len(frequency) or not np.all(np.isfinite(frequency)):
            raise ValueError("At least one design and finite frequency point are required")
        rows = len(designs) * len(frequency)
        columns = []
        for name in self.checkpoint["input_columns"]:
            if name == "frequency":
                columns.append(np.tile(frequency, len(designs)))
            else:
                columns.append(
                    np.repeat([design[name] for design in designs], len(frequency))
                )
        inputs = np.column_stack(columns)
        x_state = self.checkpoint["input_scaler"]
        y_state = self.checkpoint["hf_target_scaler"]
        scaled = (inputs - np.asarray(x_state["mean"])) / np.asarray(x_state["scale"])
        output_scaled = predict(self.model, scaled.astype(np.float32), self.device)
        output = output_scaled * np.asarray(y_state["scale"]) + np.asarray(y_state["mean"])
        if output.shape != (rows, 2):
            raise RuntimeError(f"Unexpected MFSNN output shape: {output.shape}")
        output = output.reshape(len(designs), len(frequency), 2)
        return [
            build_s11_response(frequency, values[:, 0], values[:, 1]) for values in output
        ]

    def close(self) -> None:
        self.model = None


def _json_safe_response(response: Mapping) -> Dict[str, list]:
    return {
        "frequency": np.asarray(response["frequency"], dtype=float).tolist(),
        "re_s11": np.asarray(response["re_s11"], dtype=float).tolist(),
        "im_s11": np.asarray(response["im_s11"], dtype=float).tolist(),
        "s11_linear": np.asarray(response["s11_linear"], dtype=float).tolist(),
        "s11_db": np.asarray(response["s11_db"], dtype=float).tolist(),
    }


def serve_model(model_path) -> int:
    surrogate = MFSNNSurrogate(model_path)
    print(
        json.dumps({"event": "ready", "ok": True, "metadata": surrogate.metadata}),
        flush=True,
    )
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            command = request.get("command")
            if command == "shutdown":
                print(json.dumps({"id": request_id, "ok": True}), flush=True)
                break
            if command != "predict_batch":
                raise ValueError(f"Unsupported model-server command: {command}")
            responses = surrogate.predict_batch(
                request["parameters"], request["frequencies"]
            )
            value = {
                "id": request_id,
                "ok": True,
                "responses": [_json_safe_response(item) for item in responses],
            }
        except Exception:
            value = {"id": request_id, "ok": False, "error": traceback.format_exc()}
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)
    surrogate.close()
    return 0
