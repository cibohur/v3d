"""
detection.py
Wrapper de MediaPipe Pose para detección de esqueleto y dibujo de landmarks.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple, Any

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


class PoseDetector:
    """
    Encapsula mp.solutions.pose.Pose con utilidades de dibujo.

    Parámetros
    ----------
    min_detection_confidence : float
        Confianza mínima para detectar una persona (0-1).
    min_tracking_confidence : float
        Confianza mínima para el tracking (0-1).
    model_complexity : int
        0 = ligero, 1 = normal, 2 = pesado (más preciso, más lento).
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence:  float = 0.6,
        model_complexity: int = 1,
    ):
        self._pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarks = None   # último resultado

    # ── detección ───────────────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> Optional[Any]:
        """
        Procesa un frame BGR y guarda los landmarks.
        Devuelve el objeto results de MediaPipe (o None si no detecta).
        """
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        self.landmarks = (
            result.pose_landmarks.landmark
            if result.pose_landmarks else None
        )
        return result

    # ── dibujo ──────────────────────────────────────────────────────────
    def draw_skeleton(
        self,
        frame: np.ndarray,
        result,
        color_override: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """
        Dibuja el esqueleto sobre el frame.
        Si `color_override` es un tuple BGR, usa ese color para todas las conexiones.
        """
        if result is None or not result.pose_landmarks:
            return frame

        if color_override:
            # Estilo personalizado
            conn_spec = mp_drawing.DrawingSpec(
                color=color_override, thickness=3, circle_radius=3
            )
            lm_spec = mp_drawing.DrawingSpec(
                color=color_override, thickness=2, circle_radius=4
            )
            mp_drawing.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                lm_spec,
                conn_spec,
            )
        else:
            mp_drawing.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_styles.get_default_pose_landmarks_style(),
            )

        return frame

    def draw_angle_labels(
        self,
        frame: np.ndarray,
        angles: dict,
    ) -> np.ndarray:
        """
        Dibuja los ángulos articulares calculados sobre el frame.
        Los pinta cerca del landmark correspondiente.
        """
        if self.landmarks is None:
            return frame

        h, w = frame.shape[:2]

        # Mapeo joint_name → índice del landmark donde pintar el ángulo
        JOINT_LANDMARK = {
            "left_elbow":    13,
            "right_elbow":   14,
            "left_shoulder": 11,
            "right_shoulder":12,
            "left_knee":     25,
            "right_knee":    26,
            "left_hip":      23,
            "right_hip":     24,
        }

        for joint, angle in angles.items():
            idx = JOINT_LANDMARK.get(joint)
            if idx is None:
                continue
            lm = self.landmarks[idx]
            px = int(lm.x * w)
            py = int(lm.y * h) - 10
            cv2.putText(
                frame,
                f"{int(angle)}°",
                (px, py),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

        return frame

    def close(self):
        self._pose.close()
