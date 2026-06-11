"""
main.py  –  PoseDance 3D  (Entrega 1 + Gemelo Digital)
========================================================
Ejecuta el juego de detección de poses con una o dos cámaras.

Uso
---
  python main.py                          # webcam local (índice 0)
  python main.py --cam1 0                 # webcam explícita
  python main.py --cam1 0 --cam2 http://192.168.1.X:8080/video
  python main.py --cam1 http://IP1/video --cam2 http://IP2/video
  python main.py --list-poses             # muestra las poses disponibles
  python main.py --pose TPOSE             # empieza directamente con esa pose
  python main.py --no-angles              # oculta etiquetas de ángulos
  python main.py --no-twin                # desactiva el gemelo digital Open3D

Dependencias
------------
  pip install opencv-python mediapipe numpy open3d
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ── módulos locales ──────────────────────────────────────────────────────────
from capture import CameraSource, stack_frames
from detection import PoseDetector
from pose_classifier import extract_angles, evaluate_pose

# Gemelo digital (Open3D) – opcional
try:
    from digital_twin import DigitalTwin, pose_json_to_landmarks, array_to_landmarks
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    print("[AVISO] open3d no instalado. Ejecuta:  pip install open3d")


# ════════════════════════════════════════════════════════════════════════════
#  Constantes visuales
# ════════════════════════════════════════════════════════════════════════════

COLORS = {
    "PERFECT": (0,   255, 100),   # verde neón
    "GOOD":    (0,   200, 255),   # amarillo-cian
    "MISS":    (0,    50, 255),   # rojo
    "HUD":     (255, 255, 255),
    "DIM":     (180, 180, 180),
    "OVERLAY": (20,   20,  20),
}

FONT        = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD   = cv2.FONT_HERSHEY_DUPLEX
WINDOW_NAME = "PoseDance 3D"

# Tiempo que se muestra el resultado antes de pasar a la siguiente pose
RESULT_DISPLAY_SECS = 2.0
# Cuenta atrás antes de evaluar
COUNTDOWN_SECS      = 3
# Margen de evaluación: se evalúa durante este número de segundos
EVAL_WINDOW_SECS    = 1.5
# Puntuación
SCORE_MAP = {"PERFECT": 300, "GOOD": 100, "MISS": 0}


# ════════════════════════════════════════════════════════════════════════════
#  Helpers de dibujo
# ════════════════════════════════════════════════════════════════════════════

def draw_text_centered(
    img: np.ndarray,
    text: str,
    y: int,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 2,
    font=FONT_BOLD,
):
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (img.shape[1] - tw) // 2
    # sombra
    cv2.putText(img, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    pose_name: str,
    description: str,
    score: int,
    combo: int,
    progress: float,          # 0-1 barra de tiempo
    phase: str,               # "COUNTDOWN" | "EVAL" | "RESULT"
    countdown_val: int = 0,
    result: str = "",
):
    h, w = frame.shape[:2]

    # ── fondo semi-transparente superior ───────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), COLORS["OVERLAY"], -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # ── nombre de pose + descripción ──────────────────────────────────
    cv2.putText(frame, f"POSE: {pose_name}", (20, 30),
                FONT_BOLD, 0.9, COLORS["HUD"], 2, cv2.LINE_AA)
    cv2.putText(frame, description, (20, 58),
                FONT, 0.55, COLORS["DIM"], 1, cv2.LINE_AA)

    # ── puntuación ───────────────────────────────────────────────────
    score_txt = f"SCORE: {score:06d}   COMBO x{combo}"
    (sw, _), _ = cv2.getTextSize(score_txt, FONT_BOLD, 0.7, 2)
    cv2.putText(frame, score_txt, (w - sw - 20, 35),
                FONT_BOLD, 0.7, COLORS["HUD"], 2, cv2.LINE_AA)

    # ── barra de progreso ────────────────────────────────────────────
    bar_y = h - 18
    bar_h = 10
    bar_x0, bar_x1 = 20, w - 20
    bar_len = int((bar_x1 - bar_x0) * max(0.0, min(1.0, progress)))
    cv2.rectangle(frame, (bar_x0, bar_y), (bar_x1, bar_y + bar_h), (50, 50, 50), -1)
    color_bar = COLORS["PERFECT"] if phase == "EVAL" else COLORS["DIM"]
    cv2.rectangle(frame, (bar_x0, bar_y), (bar_x0 + bar_len, bar_y + bar_h), color_bar, -1)

    # ── cuenta atrás ─────────────────────────────────────────────────
    if phase == "COUNTDOWN" and countdown_val > 0:
        draw_text_centered(frame, str(countdown_val), h // 2 + 50, 5.0,
                           COLORS["HUD"], 8)

    # ── resultado ────────────────────────────────────────────────────
    if phase == "RESULT" and result:
        color = COLORS.get(result, COLORS["HUD"])
        draw_text_centered(frame, result, h // 2 + 60, 4.5, color, 7)


def draw_pose_silhouette(
    frame: np.ndarray,
    pose_name: str,
):
    """
    Dibuja en la esquina inferior-derecha un icono de texto indicando
    la pose que hay que hacer (placeholder hasta tener sprites reales).
    """
    h, w = frame.shape[:2]
    icons = {
        "TPOSE":       "—O—",
        "HANDS_UP":    "\\O/",
        "SQUAT":       "_O_",
        "LEFT_PUNCH":  "O->",
        "RIGHT_PUNCH": "<-O",
        "VICTORY":     "\\O/",
    }
    icon = icons.get(pose_name, " O ")
    cv2.putText(frame, icon, (w - 120, h - 40),
                FONT_BOLD, 1.4, (100, 100, 255), 2, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════════════════════
#  Motor del juego
# ════════════════════════════════════════════════════════════════════════════

class PoseDanceGame:

    def __init__(
        self,
        poses: Dict,
        cam_sources: List,
        show_angles: bool = True,
        start_pose: Optional[str] = None,
        use_twin: bool = True,
    ):
        self.poses       = poses
        self.show_angles = show_angles

        # Filtrar claves "description" de cada pose
        self.target_poses: Dict[str, Dict[str, float]] = {}
        self.descriptions: Dict[str, str]              = {}
        for name, data in poses.items():
            self.descriptions[name] = data.get("description", name)
            self.target_poses[name] = {
                k: v for k, v in data.items() if k != "description"
            }

        self.pose_sequence = list(self.target_poses.keys())

        # Índice de la pose actual
        if start_pose and start_pose in self.pose_sequence:
            self.pose_idx = self.pose_sequence.index(start_pose)
        else:
            self.pose_idx = 0

        # Cámaras y detectores
        self.cameras   = [CameraSource(src) for src in cam_sources]
        self.detectors = [PoseDetector() for _ in cam_sources]

        # ── Gemelo digital ───────────────────────────────────────────────
        self.twin: Optional["DigitalTwin"] = None
        if use_twin and OPEN3D_AVAILABLE:
            self.twin = DigitalTwin()
            self.twin.start()
            print("[DigitalTwin] Ventana 3D iniciada.")
        elif use_twin and not OPEN3D_AVAILABLE:
            print("[DigitalTwin] No disponible (open3d no instalado).")

        # Estado del juego
        self.score  = 0
        self.combo  = 0
        self.phase  = "COUNTDOWN"   # COUNTDOWN | EVAL | RESULT
        self.phase_start = time.time()

        self.last_result       = ""
        self.best_result       = "MISS"
        self.best_error        = 999.0

    # ── bucle principal ─────────────────────────────────────────────────
    def run(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1280, 480 if len(self.cameras) > 1 else 480)

        try:
            while True:
                frames = []
                for cam in self.cameras:
                    ok, f = cam.read()
                    if not ok or f is None:
                        f = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(f, "Sin señal", (200, 240),
                                    FONT_BOLD, 1.5, (0, 0, 200), 2)
                    frames.append(f)

                results_mp = [
                    det.process(frames[i]) for i, det in enumerate(self.detectors)
                ]

                now = time.time()
                current_pose_name = self.pose_sequence[self.pose_idx]
                current_target    = self.target_poses[current_pose_name]
                description       = self.descriptions[current_pose_name]
                elapsed           = now - self.phase_start

                # ── lógica de fases ────────────────────────────────────
                if self.phase == "COUNTDOWN":
                    countdown_val = max(0, COUNTDOWN_SECS - int(elapsed))
                    progress      = elapsed / COUNTDOWN_SECS

                    if elapsed >= COUNTDOWN_SECS:
                        self.phase       = "EVAL"
                        self.phase_start = time.time()
                        self.best_result = "MISS"
                        self.best_error  = 999.0

                elif self.phase == "EVAL":
                    countdown_val = 0
                    progress      = elapsed / EVAL_WINDOW_SECS

                    # Evaluar ángulos del jugador (promedio de cámaras)
                    all_angles: List[Dict[str, float]] = []
                    for i, det in enumerate(self.detectors):
                        if det.landmarks:
                            ang = extract_angles(det.landmarks)
                            if ang:
                                all_angles.append(ang)

                    if all_angles:
                        # Promedio multi-cámara
                        merged: Dict[str, List[float]] = {}
                        for a in all_angles:
                            for k, v in a.items():
                                merged.setdefault(k, []).append(v)
                        avg_angles = {k: float(np.mean(vs)) for k, vs in merged.items()}

                        rating, error = evaluate_pose(avg_angles, current_target)
                        if error < self.best_error:
                            self.best_error  = error
                            self.best_result = rating

                    if elapsed >= EVAL_WINDOW_SECS:
                        self._apply_result(self.best_result)
                        self.last_result = self.best_result
                        self.phase       = "RESULT"
                        self.phase_start = time.time()
                        # Notificar resultado al gemelo digital
                        if self.twin:
                            self.twin.set_result(self.best_result)

                elif self.phase == "RESULT":
                    countdown_val = 0
                    progress      = elapsed / RESULT_DISPLAY_SECS

                    if elapsed >= RESULT_DISPLAY_SECS:
                        # Siguiente pose
                        self.pose_idx   = (self.pose_idx + 1) % len(self.pose_sequence)
                        self.phase      = "COUNTDOWN"
                        self.phase_start = time.time()
                        # Limpiar color de resultado en el gemelo
                        if self.twin:
                            self.twin.set_result(None)

                # ── dibujo ─────────────────────────────────────────────
                annotated = []
                for i, (frame, result, det) in enumerate(
                    zip(frames, results_mp, self.detectors)
                ):
                    f = frame.copy()
                    det.draw_skeleton(f, result)

                    if self.show_angles and det.landmarks:
                        ang = extract_angles(det.landmarks)
                        det.draw_angle_labels(f, ang)

                    # Etiqueta de cámara
                    label = f"CAM {i+1}"
                    cv2.putText(f, label, (10, f.shape[0] - 30),
                                FONT, 0.6, COLORS["DIM"], 1, cv2.LINE_AA)

                    draw_hud(
                        f,
                        pose_name   = current_pose_name,
                        description = description,
                        score       = self.score,
                        combo       = self.combo,
                        progress    = progress,
                        phase       = self.phase,
                        countdown_val = countdown_val if self.phase == "COUNTDOWN" else 0,
                        result      = self.last_result if self.phase == "RESULT" else "",
                    )
                    draw_pose_silhouette(f, current_pose_name)
                    annotated.append(f)

                # ── actualizar gemelo digital ───────────────────────────
                if self.twin:
                    # Landmarks del jugador: usar la primera cámara que detecte
                    player_lm = None
                    for det in self.detectors:
                        if det.landmarks is not None:
                            player_lm = det.landmarks
                            break

                    # Pose objetivo como landmarks sintéticos
                    target_lm = None
                    if OPEN3D_AVAILABLE:
                        target_pts = pose_json_to_landmarks(current_target)
                        target_lm  = array_to_landmarks(target_pts)

                    self.twin.update(player_lm, target_lm)

                # Componer vista final
                if len(annotated) == 1:
                    display = annotated[0]
                else:
                    display = stack_frames(annotated, cols=2)

                cv2.imshow(WINDOW_NAME, display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:   # Q o Escape
                    break
                elif key == ord('n'):               # saltar pose manualmente
                    self._next_pose()
                elif key == ord('r'):               # reiniciar
                    self._reset()

        finally:
            self._cleanup()

    # ── métodos internos ────────────────────────────────────────────────
    def _apply_result(self, result: str):
        pts = SCORE_MAP.get(result, 0)
        if pts > 0:
            self.combo  += 1
            self.score  += pts * max(1, self.combo // 3)
        else:
            self.combo   = 0

    def _next_pose(self):
        self.pose_idx    = (self.pose_idx + 1) % len(self.pose_sequence)
        self.phase       = "COUNTDOWN"
        self.phase_start = time.time()
        self.last_result = ""

    def _reset(self):
        self.score       = 0
        self.combo       = 0
        self.pose_idx    = 0
        self.phase       = "COUNTDOWN"
        self.phase_start = time.time()
        self.last_result = ""

    def _cleanup(self):
        for cam in self.cameras:
            cam.release()
        for det in self.detectors:
            det.close()
        if self.twin:
            self.twin.stop()
        cv2.destroyAllWindows()


# ════════════════════════════════════════════════════════════════════════════
#  Entrada principal
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="PoseDance 3D – Just Dance con MediaPipe"
    )
    parser.add_argument(
        "--cam1", default="0",
        help="Cámara 1: índice (0,1…) o URL (http://IP:8080/video)"
    )
    parser.add_argument(
        "--cam2", default=None,
        help="Cámara 2 opcional: índice o URL"
    )
    parser.add_argument(
        "--poses", default="poses.json",
        help="Ruta al archivo de poses (default: poses.json)"
    )
    parser.add_argument(
        "--pose", default=None,
        help="Empezar con una pose concreta (nombre exacto)"
    )
    parser.add_argument(
        "--no-angles", action="store_true",
        help="Ocultar etiquetas de ángulos en pantalla"
    )
    parser.add_argument(
        "--no-twin", action="store_true",
        help="Desactivar el gemelo digital Open3D"
    )
    parser.add_argument(
        "--list-poses", action="store_true",
        help="Mostrar poses disponibles y salir"
    )
    return parser.parse_args()


def load_poses(path: str) -> Dict:
    poses_path = Path(path)
    if not poses_path.exists():
        # Intentar en el mismo directorio que main.py
        poses_path = Path(__file__).parent / path
    if not poses_path.exists():
        print(f"[ERROR] No se encontró {path}")
        sys.exit(1)
    with open(poses_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_source(s: str):
    """Convierte el argumento de cámara al tipo correcto (int o str)."""
    try:
        return int(s)
    except ValueError:
        return s   # URL de stream


def main():
    args = parse_args()

    poses = load_poses(args.poses)

    if args.list_poses:
        print("\nPoses disponibles:")
        for name, data in poses.items():
            desc = data.get("description", "")
            joints = [k for k in data if k != "description"]
            print(f"  {name:20s}  {desc}  →  {joints}")
        print()
        sys.exit(0)

    # Construir lista de fuentes de cámara
    sources = [parse_source(args.cam1)]
    if args.cam2 is not None:
        sources.append(parse_source(args.cam2))

    print(f"\n{'='*50}")
    print(f"  PoseDance 3D  –  {'1' if len(sources)==1 else '2'} cámara(s)")
    print(f"  Poses cargadas: {list(poses.keys())}")
    if args.pose:
        print(f"  Pose inicial: {args.pose}")
    twin_status = "ON" if (not args.no_twin and OPEN3D_AVAILABLE) else "OFF"
    print(f"  Gemelo digital: {twin_status}")
    print(f"{'='*50}")
    print("  [Q / ESC]  salir")
    print("  [N]        siguiente pose")
    print("  [R]        reiniciar")
    print(f"{'='*50}\n")

    game = PoseDanceGame(
        poses       = poses,
        cam_sources = sources,
        show_angles = not args.no_angles,
        start_pose  = args.pose,
        use_twin    = not args.no_twin,
    )
    game.run()


if __name__ == "__main__":
    main()
