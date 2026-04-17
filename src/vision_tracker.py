from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
from mediapipe.python.solutions import drawing_utils as mp_drawing
from mediapipe.python.solutions import hands as mp_hands


class HandTracker:
    """Camada de visão: detecta mãos e retorna landmarks normalizados."""

    def __init__(
        self,
        max_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    @staticmethod
    def _landmarks_to_array(landmarks) -> np.ndarray:
        points = [[lm.x, lm.y, lm.z] for lm in landmarks]
        return np.array(points, dtype=np.float32)

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        hands_landmarks: list[np.ndarray] = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
                hands_landmarks.append(self._landmarks_to_array(hand_landmarks.landmark))

        return frame, hands_landmarks
