from __future__ import annotations

from datetime import datetime

import cv2

from buffer_manager import SignalBufferManager
from gesture_classifier import GestureClassifier
from gemma_motor import GemmaDecoder
from vision_tracker import HandTracker

CAMERA_INDEX = 0
FPS_TARGET = 30
BUFFER_MAX_SIGNS = 20
WINDOW_NAME = "Libras CV"


def _draw_overlay(
    frame,
    current_label: str,
    confidence: float,
    state: str,
    sequence: list[str],
    translation: str,
) -> None:
    cv2.putText(
        frame,
        f"Label: {current_label}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Confidence: {confidence:.2f}",
        (10, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Estado: {state}",
        (10, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255) if state == "detectando" else (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Buffer: " + (" | ".join(sequence) if sequence else "(vazio)"),
        (10, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Tradução: {translation or '(pressione SPACE para traduzir)'}",
        (10, frame.shape[0] - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    tracker = HandTracker()
    classifier = GestureClassifier()
    buffer_manager = SignalBufferManager(buffer_max_signs=BUFFER_MAX_SIGNS)
    decoder = GemmaDecoder()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmera no índice {CAMERA_INDEX}.")

    last_translation = ""
    current_label = "NENHUM"
    current_confidence = 0.0
    current_state = "detectando"

    wait_ms = max(1, int(1000 / FPS_TARGET))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            annotated, hands_landmarks = tracker.process_frame(frame)

            if hands_landmarks:
                label, confidence = classifier.classify(hands_landmarks[0])
                stable_result = buffer_manager.stable_signal_detector(label, confidence)
                current_label = stable_result.current_label
                current_confidence = stable_result.current_confidence
                current_state = stable_result.state
            else:
                stable_result = buffer_manager.stable_signal_detector("NENHUM", 0.0)
                current_label = stable_result.current_label
                current_confidence = stable_result.current_confidence
                current_state = stable_result.state

            _draw_overlay(
                annotated,
                current_label=current_label,
                confidence=current_confidence,
                state=current_state,
                sequence=buffer_manager.get_sequence(),
                translation=last_translation,
            )

            cv2.imshow(WINDOW_NAME, annotated)

            key = cv2.waitKey(wait_ms) & 0xFF
            if key == 27 or key == ord("q"):
                break

            if key == 32:
                sequence = buffer_manager.get_sequence()
                last_translation = decoder.decode_sequence(sequence)
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{ts}] sinais={sequence} -> traducao={last_translation}")
                buffer_manager.clear_sequence()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
