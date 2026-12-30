"""Check each bundled ONNX model offline, without fetching a MuJoCo scene."""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def log_mel(samples: np.ndarray) -> np.ndarray:
    """Build the stop detector's input from 1.25 s of mono, 16 kHz float audio."""
    if samples.shape != (20_000,):
        raise ValueError("Expected 20,000 mono samples at 16 kHz")
    mel = 2595 * np.log10(1 + np.array([60, 7600]) / 700)
    edges = 700 * (10 ** (np.linspace(*mel, 42) / 2595) - 1)
    hz = np.linspace(0, 8000, 257)
    filters = np.stack([
        np.maximum(0, np.minimum((hz - a) / (b - a), (c - hz) / (c - b)))
        for a, b, c in zip(edges[:-2], edges[1:-1], edges[2:])
    ]).astype(np.float32)
    window = np.zeros(512, dtype=np.float32)
    window[56:456] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    frames = np.lib.stride_tricks.sliding_window_view(samples, 512)[::160]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    features = np.log(filters @ power.T.astype(np.float32) + 1e-6)
    return ((features - features.mean()) / 3.0)[None, None].astype(np.float32)


def check_models() -> int:
    """Check the release manifest and exercise every network with a neutral input."""
    weights = set()
    for line in (ASSETS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the release manifest")
        if path.suffix == ".onnx":
            weights.add(path)
    if weights != set(ASSETS.rglob("*.onnx")):
        raise ValueError("ONNX files differ from assets/SHA256SUMS")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    for path in sorted(weights):
        model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if path.name == "stop.onnx":
            inputs = {"mel": log_mel(np.zeros(20_000, np.float32))}
            shape = (1,)
        else:
            inputs = {"obs": np.zeros(model.get_inputs()[0].shape, np.float32)}
            shape = (1, 14)
        output, = model.run(None, inputs)
        if output.shape != shape or not np.isfinite(output).all():
            raise ValueError(f"Unexpected output from {path.name}")
        print(f"{path.name:24} {next(iter(inputs.values())).shape} -> {shape}")
    return len(weights)


if __name__ == "__main__":
    print(f"Verified {check_models()} ONNX models and the training parent.")
