from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque


@dataclass
class StableSignalResult:
    emitted_signal: str | None
    state: str
    current_label: str
    current_confidence: float


class SignalBufferManager:
    """Gerencia estabilidade temporal e buffer final de sinais para tradução."""

    def __init__(
        self,
        buffer_max_signs: int = 20,
        min_consecutive_frames: int = 4,
        min_confidence: float = 0.75,
    ) -> None:
        self.sequence_buffer: Deque[str] = deque(maxlen=buffer_max_signs)
        self.min_consecutive_frames = min_consecutive_frames
        self.min_confidence = min_confidence
        self._candidate_label = ""
        self._candidate_count = 0
        self._last_emitted = ""

    def stable_signal_detector(self, label: str, confidence: float) -> StableSignalResult:
        if not label or label == "NENHUM" or confidence < self.min_confidence:
            self._candidate_label = ""
            self._candidate_count = 0
            return StableSignalResult(None, "detectando", label or "NENHUM", confidence)

        if label == self._candidate_label:
            self._candidate_count += 1
        else:
            self._candidate_label = label
            self._candidate_count = 1

        if self._candidate_count >= self.min_consecutive_frames:
            if label != self._last_emitted:
                self.sequence_buffer.append(label)
                self._last_emitted = label
                return StableSignalResult(label, "estável", label, confidence)
            return StableSignalResult(None, "estável", label, confidence)

        return StableSignalResult(None, "detectando", label, confidence)

    def get_sequence(self) -> list[str]:
        return list(self.sequence_buffer)

    def clear_sequence(self) -> None:
        self.sequence_buffer.clear()
        self._last_emitted = ""
        self._candidate_label = ""
        self._candidate_count = 0
