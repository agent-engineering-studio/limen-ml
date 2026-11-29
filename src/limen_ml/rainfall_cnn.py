"""A small 1D-CNN over a week of hourly rain: the probability of a landslide.

The network is deliberately small (three convolutions and a sigmoid head) so
that once exported to ONNX it weighs tens of kilobytes and scores a cell in
milliseconds on a CPU.

- :func:`build_rainfall_cnn`: an untrained network (needs the ``dl`` extra,
  PyTorch);
- :func:`train_rainfall_cnn`: train it on windows of :data:`SEQUENCE_LENGTH_HOURS`
  and export it to ONNX;
- :class:`RainfallProbability`: score a window with the ONNX model (needs the
  ``serve`` extra, onnxruntime). Without a usable model it answers 0.5, "no
  signal", so the caller never crashes on it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: One week of hourly rain: the antecedent that triggers most Italian flow slides.
SEQUENCE_LENGTH_HOURS = 168
#: What :class:`RainfallProbability` answers when it cannot score.
NEUTRAL = 0.5


def build_rainfall_cnn() -> Any:
    """A fresh, untrained 1D-CNN. The caller sets up the optimiser."""
    import torch
    from torch import nn

    class RainfallCNN(nn.Module):  # type: ignore[misc, unused-ignore]
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_channels=1, out_channels=16, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x: Any) -> Any:
            return torch.sigmoid(self.net(x)).squeeze(-1)

    return RainfallCNN()


@dataclass(frozen=True, slots=True)
class TrainedCNN:
    onnx_path: Path | None
    epochs: int
    final_loss: float


def train_rainfall_cnn(
    sequences: Any,
    labels: Any,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    onnx_path: Path | None = None,
) -> TrainedCNN:
    """Train the network on ``sequences`` (``[N, 168]``) and ``labels`` (``[N]``).

    With ``onnx_path`` the trained network is exported there. A failed export
    is logged and leaves ``onnx_path`` at ``None`` in the result: the training
    is not lost to it. Raises ``ValueError`` on an empty input or windows of
    the wrong length.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    seq = np.asarray(sequences, dtype=float)
    if len(seq) == 0 or seq.ndim != 2 or seq.shape[1] != SEQUENCE_LENGTH_HOURS:
        raise ValueError(f"expected [N, {SEQUENCE_LENGTH_HOURS}] windows, got {seq.shape}")
    x = torch.tensor(seq, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(np.asarray(labels, dtype=float), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    model = build_rainfall_cnn()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.BCELoss()
    final_loss = 0.0
    for epoch in range(epochs):
        running = 0.0
        for batch_x, batch_y in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimiser.step()
            running += float(loss.item())
        final_loss = running / max(len(loader), 1)
        log.info("epoch %d, loss %.4f", epoch, final_loss)
    saved = try_export_onnx(model, onnx_path) if onnx_path is not None else None
    return TrainedCNN(onnx_path=saved, epochs=epochs, final_loss=final_loss)


def export_onnx(model: Any, dest: Path) -> Path:
    """Export the network to ONNX at ``dest``, with a dynamic batch."""
    import torch

    dest.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 1, SEQUENCE_LENGTH_HOURS), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(dest),
        input_names=["rainfall_window"],
        output_names=["probability"],
        dynamic_axes={"rainfall_window": {0: "batch"}, "probability": {0: "batch"}},
        opset_version=17,
    )
    return dest


def try_export_onnx(model: Any, dest: Path) -> Path | None:
    """:func:`export_onnx`, but a failure is logged and answers ``None``."""
    try:
        return export_onnx(model, dest)
    except Exception as exc:
        log.warning("ONNX export to %s failed: %s", dest, exc)
        return None


def pad_or_trim(values: Sequence[float], *, length: int = SEQUENCE_LENGTH_HOURS) -> list[float]:
    """The last ``length`` values, padded with zeros in front when fewer."""
    if len(values) >= length:
        return [float(v) for v in values[-length:]]
    return [0.0] * (length - len(values)) + [float(v) for v in values]


class RainfallProbability:
    """An ONNX rainfall model: ``predict(window)`` is P(landslide | window).

    Answers :data:`NEUTRAL` when onnxruntime is missing, the model file is
    missing or unreadable, or a prediction fails.
    """

    def __init__(self, model_path: Path) -> None:
        self._model_path = Path(model_path)
        self._session: Any = None
        self._input_name = "rainfall_window"

    @property
    def sequence_length(self) -> int:
        return SEQUENCE_LENGTH_HOURS

    @property
    def model_path(self) -> Path:
        return self._model_path

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError:
            log.warning("onnxruntime is not installed: install the serve extra")
            return
        if not self._model_path.exists():
            log.warning("rainfall model not found: %s", self._model_path)
            return
        try:
            self._session = ort.InferenceSession(
                str(self._model_path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
        except Exception as exc:
            log.warning("rainfall model not loaded: %s", exc)

    def predict(self, window: Sequence[float]) -> float:
        """P(landslide | window); :data:`NEUTRAL` on any failure."""
        self._ensure_session()
        if self._session is None:
            return NEUTRAL
        import numpy as np

        arr = np.asarray(pad_or_trim(window), dtype=np.float32).reshape(1, 1, SEQUENCE_LENGTH_HOURS)
        try:
            outputs = self._session.run(None, {self._input_name: arr})
        except Exception as exc:
            log.warning("rainfall prediction failed: %s", exc)
            return NEUTRAL
        return float(np.asarray(outputs[0]).flatten()[0])


__all__ = [
    "NEUTRAL",
    "SEQUENCE_LENGTH_HOURS",
    "RainfallProbability",
    "TrainedCNN",
    "build_rainfall_cnn",
    "export_onnx",
    "pad_or_trim",
    "train_rainfall_cnn",
    "try_export_onnx",
]
