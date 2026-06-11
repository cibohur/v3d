"""
capture.py
Abstracción de captura de vídeo: webcam local o cámara IP (DroidCam / IP Webcam).

Uso típico
----------
    from capture import CameraSource

    cam = CameraSource(source=0)           # webcam local
    cam = CameraSource(source="http://192.168.1.X:8080/video")  # IP cam

    ok, frame = cam.read()
    cam.release()
"""

import cv2
import threading
import time
from typing import Union, Optional, Tuple
import numpy as np


class CameraSource:
    """
    Wrapper alrededor de cv2.VideoCapture con:
      - Soporte para webcam local (int) o URL de stream (str).
      - Lectura en hilo separado para evitar bloqueos.
      - Auto-reconexión si se cae el stream IP.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int  = 640,
        height: int = 480,
        fps: int    = 30,
        threaded: bool = True,
    ):
        self.source   = source
        self.width    = width
        self.height   = height
        self.fps      = fps
        self.threaded = threaded

        self._cap     = None
        self._frame   = None
        self._ok      = False
        self._running = False
        self._lock    = threading.Lock()
        self._thread  = None

        self._connect()

        if threaded:
            self._running = True
            self._thread  = threading.Thread(
                target=self._update_loop, daemon=True
            )
            self._thread.start()

    # ── conexión ────────────────────────────────────────────────────────
    def _connect(self) -> bool:
        if self._cap is not None:
            self._cap.release()

        self._cap = cv2.VideoCapture(self.source)

        if isinstance(self.source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._ok = self._cap.isOpened()
        return self._ok

    # ── hilo de captura ─────────────────────────────────────────────────
    def _update_loop(self):
        """Lee frames en background para no bloquear el bucle principal."""
        fail_count = 0
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                fail_count = 0
                with self._lock:
                    self._frame = frame
                    self._ok    = True
            else:
                fail_count += 1
                if fail_count > 30:          # ~1 s a 30 fps
                    # intentar reconectar (útil con cámaras IP)
                    self._connect()
                    fail_count = 0
                time.sleep(0.03)

    # ── API pública ─────────────────────────────────────────────────────
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Devuelve (ok, frame).
        En modo threaded devuelve el último frame capturado.
        En modo síncrono hace una lectura directa.
        """
        if self.threaded:
            with self._lock:
                if self._frame is None:
                    return False, None
                return self._ok, self._frame.copy()
        else:
            ok, frame = self._cap.read()
            return ok, frame

    def is_opened(self) -> bool:
        return self._ok

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


# ─────────────────────────────────────────────
#  Utilidades de display
# ─────────────────────────────────────────────

def resize_keep_aspect(frame: np.ndarray, target_w: int) -> np.ndarray:
    h, w = frame.shape[:2]
    ratio = target_w / w
    return cv2.resize(frame, (target_w, int(h * ratio)))


def stack_frames(frames: list, cols: int = 2) -> np.ndarray:
    """
    Apila una lista de frames en una cuadrícula de `cols` columnas.
    Todos los frames se redimensionan al tamaño del primero.
    """
    if not frames:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    h, w = frames[0].shape[:2]
    resized = [cv2.resize(f, (w, h)) for f in frames]

    rows = []
    for i in range(0, len(resized), cols):
        row = resized[i : i + cols]
        # rellenar la última fila si está incompleta
        while len(row) < cols:
            row.append(np.zeros_like(resized[0]))
        rows.append(np.hstack(row))

    return np.vstack(rows)
