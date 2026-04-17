from __future__ import annotations

from collections import deque
from math import acos
from typing import Deque

import numpy as np


LABEL_NONE = "NENHUM"


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(acos(cosine)))


def _finger_open(landmarks: np.ndarray, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    tip = landmarks[tip_idx][:2]
    pip = landmarks[pip_idx][:2]
    mcp = landmarks[mcp_idx][:2]
    return tip[1] < pip[1] < mcp[1] and _angle(tip, pip, mcp) > 155


def _thumb_open(landmarks: np.ndarray) -> bool:
    thumb_tip = landmarks[4][:2]
    thumb_ip = landmarks[3][:2]
    thumb_mcp = landmarks[2][:2]
    index_mcp = landmarks[5][:2]
    open_angle = _angle(thumb_tip, thumb_ip, thumb_mcp) > 145
    spread = _distance(thumb_tip, index_mcp) > _distance(thumb_mcp, index_mcp) * 1.2
    return open_angle and spread


def classify_hand_pose(landmarks: np.ndarray) -> tuple[str, float]:
    """Classifica pose estática da mão usando landmarks e regras determinísticas."""
    thumb = _thumb_open(landmarks)
    index = _finger_open(landmarks, 8, 6, 5)
    middle = _finger_open(landmarks, 12, 10, 9)
    ring = _finger_open(landmarks, 16, 14, 13)
    pinky = _finger_open(landmarks, 20, 18, 17)

    open_count = int(thumb) + int(index) + int(middle) + int(ring) + int(pinky)

    if open_count >= 4:
        return "OLA", 0.9
    if open_count == 0:
        return "EU", 0.88
    if index and not middle and not ring and not pinky:
        return "VOCÊ", 0.86
    if index and middle and not ring and not pinky:
        return "DOIS", 0.85
    return LABEL_NONE, 0.35


class GestureClassifier:
    """Classificador de gesto com suporte temporal para detectar movimento horizontal."""

    def __init__(self, wrist_history_size: int = 8) -> None:
        self.wrist_history: Deque[float] = deque(maxlen=wrist_history_size)

    def _detect_horizontal_motion(self) -> tuple[bool, float]:
        if len(self.wrist_history) < self.wrist_history.maxlen:
            return False, 0.0
        delta = self.wrist_history[-1] - self.wrist_history[0]
        if abs(delta) < 0.12:
            return False, 0.0
        confidence = min(0.95, 0.75 + min(abs(delta), 0.3))
        return True, confidence

    def classify(self, landmarks: np.ndarray) -> tuple[str, float]:
        wrist_x = float(landmarks[0][0])
        self.wrist_history.append(wrist_x)

        label, confidence = classify_hand_pose(landmarks)
        moving, motion_conf = self._detect_horizontal_motion()
        if moving:
            return "IR", motion_conf
        return label, confidence
