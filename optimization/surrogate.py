"""Surrogate interface and a persistent Windows-to-WSL model client."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from abc import ABC, abstractmethod
from collections import deque
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .candidate import build_s11_response


class SurrogateInterface(ABC):
    @property
    @abstractmethod
    def metadata(self) -> Mapping:
        raise NotImplementedError

    @abstractmethod
    def predict_s11(self, parameters: Mapping[str, float], frequencies) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    @abstractmethod
    def predict_batch(
        self, parameters: Sequence[Mapping[str, float]], frequencies
    ) -> list[Dict[str, np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class WSLPersistentSurrogate(SurrogateInterface):
    """Keep one PyTorch model loaded in WSL for an entire PSO run."""

    def __init__(
        self,
        distribution: str,
        project_dir: str,
        model_path: str,
        python_path: Optional[str] = None,
        startup_timeout: float = 120.0,
    ):
        self.distribution = str(distribution).strip()
        self.project_dir = str(project_dir).rstrip("/")
        self.model_path = str(model_path).strip()
        self.python_path = str(python_path or "").strip() or (
            f"{self.project_dir}/.venv-linux/bin/python"
        )
        if not self.distribution or not self.project_dir or not self.model_path:
            raise ValueError("WSL distribution, project directory and model path are required")
        self.launcher_path = f"{self.project_dir}/linux_train.py"
        self._process: Optional[subprocess.Popen] = None
        self._metadata: Dict = {}
        self._lock = threading.Lock()
        self._request_id = 0
        self._stderr = deque(maxlen=200)
        self._start(float(startup_timeout))

    @property
    def metadata(self) -> Mapping:
        return self._metadata

    @staticmethod
    def _creation_flags() -> int:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

    def _start(self, startup_timeout: float) -> None:
        command = [
            "wsl.exe",
            "-d",
            self.distribution,
            "--",
            self.python_path,
            self.launcher_path,
            "serve-model",
            "--model",
            self.model_path,
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=self._creation_flags(),
        )
        threading.Thread(target=self._collect_stderr, daemon=True).start()
        timer = threading.Timer(startup_timeout, self._terminate)
        timer.start()
        try:
            message = self._read_message()
        finally:
            timer.cancel()
        if message.get("event") != "ready":
            self.close()
            raise RuntimeError(f"WSL model server did not become ready: {message}")
        self._metadata = dict(message["metadata"])

    def _collect_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for line in process.stderr:
            if line.strip():
                self._stderr.append(line.rstrip())

    def _read_message(self) -> Dict:
        process = self._process
        if process is None or process.stdout is None:
            raise RuntimeError("WSL model server is not running")
        line = process.stdout.readline()
        if not line:
            detail = "\n".join(self._stderr) or f"exit code {process.poll()}"
            raise RuntimeError(f"WSL model server stopped unexpectedly: {detail}")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid WSL model server response: {line.rstrip()}") from error
        if message.get("ok") is False:
            raise RuntimeError(str(message.get("error", "WSL model prediction failed")))
        return message

    def _request(self, command: str, **payload) -> Dict:
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                detail = "\n".join(self._stderr)
                raise RuntimeError(f"WSL model server is unavailable: {detail}")
            self._request_id += 1
            request = {"id": self._request_id, "command": command, **payload}
            process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            process.stdin.flush()
            response = self._read_message()
            if response.get("id") != self._request_id:
                raise RuntimeError("WSL model server response ID mismatch")
            return response

    @staticmethod
    def _decode_response(value: Mapping) -> Dict[str, np.ndarray]:
        return build_s11_response(
            value["frequency"], value["re_s11"], value["im_s11"]
        )

    def predict_s11(self, parameters: Mapping[str, float], frequencies) -> Dict[str, np.ndarray]:
        return self.predict_batch([parameters], frequencies)[0]

    def predict_batch(
        self, parameters: Sequence[Mapping[str, float]], frequencies
    ) -> list[Dict[str, np.ndarray]]:
        parameter_values = [
            {name: float(value) for name, value in design.items()} for design in parameters
        ]
        response = self._request(
            "predict_batch",
            parameters=parameter_values,
            frequencies=np.asarray(frequencies, dtype=float).tolist(),
        )
        return [self._decode_response(item) for item in response["responses"]]

    def _terminate(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            try:
                self._request("shutdown")
            except Exception:
                self._terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream:
                stream.close()
        self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
