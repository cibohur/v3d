"""
pose_classifier.py
Cálculo de ángulos corporales y clasificación PERFECT / GOOD / MISS.
"""

import numpy as np
from typing import Dict, Tuple, Optional


# ─────────────────────────────────────────────
#  Geometría
# ─────────────────────────────────────────────

def calculate_angle(a, b, c) -> float:
    """
    Ángulo en el vértice b formado por los puntos a-b-c.
    Devuelve grados [0, 180].
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    angle  = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return float(angle)


# ─────────────────────────────────────────────
#  Extracción de ángulos desde landmarks
# ─────────────────────────────────────────────

def extract_angles(landmarks) -> Dict[str, float]:
    """
    Recibe la lista de landmarks de MediaPipe Pose (33 puntos)
    y devuelve un dict con los ángulos articulares relevantes.

    Índices MediaPipe Pose:
        11 left_shoulder   12 right_shoulder
        13 left_elbow      14 right_elbow
        15 left_wrist      16 right_wrist
        23 left_hip        24 right_hip
        25 left_knee       26 right_knee
        27 left_ankle      28 right_ankle
    """
    def lm(idx):
        p = landmarks[idx]
        return [p.x, p.y, p.z if hasattr(p, 'z') else 0.0]

    angles = {}

    try:
        # Codos
        angles["left_elbow"]  = calculate_angle(lm(11), lm(13), lm(15))
        angles["right_elbow"] = calculate_angle(lm(12), lm(14), lm(16))

        # Hombros (eje torso-hombro-codo)
        angles["left_shoulder"]  = calculate_angle(lm(23), lm(11), lm(13))
        angles["right_shoulder"] = calculate_angle(lm(24), lm(12), lm(14))

        # Rodillas
        angles["left_knee"]  = calculate_angle(lm(23), lm(25), lm(27))
        angles["right_knee"] = calculate_angle(lm(24), lm(26), lm(28))

        # Caderas
        angles["left_hip"]  = calculate_angle(lm(11), lm(23), lm(25))
        angles["right_hip"] = calculate_angle(lm(12), lm(24), lm(26))

    except (IndexError, AttributeError):
        pass  # Si faltan landmarks simplemente devolvemos lo que hay

    return angles


# ─────────────────────────────────────────────
#  Evaluador de poses
# ─────────────────────────────────────────────

THRESHOLDS = {
    "PERFECT": 10,   # error medio < 10°
    "GOOD":    25,   # error medio < 25°
}

def evaluate_pose(
    player_angles: Dict[str, float],
    target_angles: Dict[str, float]
) -> Tuple[str, float]:
    """
    Compara los ángulos del jugador con los de la pose objetivo.

    Returns
    -------
    (rating, mean_error)
        rating     : "PERFECT" | "GOOD" | "MISS"
        mean_error : error promedio en grados
    """
    errors = []
    for joint, target_val in target_angles.items():
        if joint in player_angles:
            errors.append(abs(player_angles[joint] - target_val))

    if not errors:
        return "MISS", 999.0

    mean_error = float(np.mean(errors))

    if mean_error < THRESHOLDS["PERFECT"]:
        return "PERFECT", mean_error
    elif mean_error < THRESHOLDS["GOOD"]:
        return "GOOD", mean_error
    else:
        return "MISS", mean_error


def best_match(
    player_angles: Dict[str, float],
    all_targets: Dict[str, Dict[str, float]]
) -> Tuple[str, str, float]:
    """
    Encuentra la pose del catálogo que mejor encaja con los ángulos actuales.

    Returns
    -------
    (pose_name, rating, mean_error)
    """
    best_pose   = None
    best_rating = "MISS"
    best_error  = 999.0

    for pose_name, target in all_targets.items():
        rating, error = evaluate_pose(player_angles, target)
        if error < best_error:
            best_error  = error
            best_pose   = pose_name
            best_rating = rating

    return best_pose or "UNKNOWN", best_rating, best_error
