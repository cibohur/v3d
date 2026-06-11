"""
digital_twin.py  –  PoseDance 3D
==================================
Gemelo digital 3D con Open3D.

Muestra en una ventana separada un esqueleto stick-figure que:
  1. Imita en tiempo real los movimientos del jugador (landmarks MediaPipe).
  2. Superpone en otro color la pose OBJETIVO actual.
  3. Cambia de color según el resultado: PERFECT (verde) / GOOD (amarillo) / MISS (rojo).

Uso standalone
--------------
    from digital_twin import DigitalTwin
    twin = DigitalTwin()
    twin.start()                          # abre ventana Open3D en hilo aparte
    twin.update(landmarks, target_lm)     # llama cada frame
    twin.set_result("PERFECT")
    twin.stop()

Requisitos
----------
    pip install open3d numpy
"""

import threading
import time
import copy
from typing import Optional, List, Dict

import numpy as np
import open3d as o3d


# ════════════════════════════════════════════════════════════════════════════
#  Conexiones del esqueleto (índices MediaPipe Pose, 33 landmarks)
# ════════════════════════════════════════════════════════════════════════════

SKELETON_CONNECTIONS = [
    # Cabeza
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Brazo izquierdo
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    # Brazo derecho
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    # Pierna izquierda
    (23, 25), (25, 27), (27, 29), (27, 31),
    # Pierna derecha
    (24, 26), (26, 28), (28, 30), (28, 32),
]

# Nodos clave que pintamos como esferas grandes (articulaciones principales)
KEY_JOINTS = {11, 12, 13, 14, 23, 24, 25, 26}   # hombros, codos, caderas, rodillas

# Colores Open3D (RGB 0-1)
COLOR_PLAYER  = np.array([0.2, 0.8, 1.0])   # cian  – jugador
COLOR_TARGET  = np.array([1.0, 0.4, 0.0])   # naranja – pose objetivo
COLOR_PERFECT = np.array([0.0, 1.0, 0.4])   # verde neón
COLOR_GOOD    = np.array([1.0, 0.9, 0.0])   # amarillo
COLOR_MISS    = np.array([1.0, 0.1, 0.1])   # rojo
COLOR_GHOST   = np.array([0.4, 0.4, 0.4])   # gris oscuro (sin detección)


# ════════════════════════════════════════════════════════════════════════════
#  Helpers geométricos
# ════════════════════════════════════════════════════════════════════════════

def _lm_to_np(landmarks) -> Optional[np.ndarray]:
    """
    Convierte lista de landmarks MediaPipe (33) a array (33, 3).
    MediaPipe usa coordenadas normalizadas [0,1] con Y hacia abajo.
    Lo convertimos a un sistema centrado, Y hacia arriba.
    """
    if landmarks is None:
        return None
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    # Centrar en la cadera (media de 23 y 24)
    origin = (pts[23] + pts[24]) * 0.5
    pts -= origin
    # Escalar para que quede bonito (~1.8 m de altura)
    pts *= 2.5
    # Invertir Y (MediaPipe Y hacia abajo → Open3D Y hacia arriba)
    pts[:, 1] *= -1
    return pts


def _build_sphere(center, radius=0.04, color=None, resolution=8):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    mesh.translate(center)
    mesh.compute_vertex_normals()
    if color is not None:
        mesh.paint_uniform_color(color)
    return mesh


def _build_cylinder(p1, p2, radius=0.02, color=None, resolution=8):
    """Cilindro entre dos puntos 3D."""
    p1 = np.array(p1, dtype=np.float64)
    p2 = np.array(p2, dtype=np.float64)
    vec = p2 - p1
    length = np.linalg.norm(vec)
    if length < 1e-6:
        return None

    cyl = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius, height=length, resolution=resolution, split=1
    )

    # Rotar el cilindro (por defecto a lo largo del eje Z) para alinearlo con vec
    z_axis = np.array([0.0, 0.0, 1.0])
    vec_n  = vec / length
    cross  = np.cross(z_axis, vec_n)
    cross_norm = np.linalg.norm(cross)

    if cross_norm > 1e-6:
        cross /= cross_norm
        angle = np.arccos(np.clip(np.dot(z_axis, vec_n), -1, 1))
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(cross * angle)
        cyl.rotate(R, center=np.zeros(3))

    # Trasladar al punto medio
    midpoint = (p1 + p2) * 0.5
    cyl.translate(midpoint)
    cyl.compute_vertex_normals()
    if color is not None:
        cyl.paint_uniform_color(color)
    return cyl


def _skeleton_geometries(
    pts: np.ndarray,
    color_joint: np.ndarray,
    color_bone:  np.ndarray,
    joint_radius: float = 0.045,
    bone_radius:  float = 0.018,
) -> List:
    """Construye esferas + cilindros para un esqueleto completo."""
    geoms = []
    n = len(pts)

    # Articulaciones
    for i in range(n):
        r = joint_radius if i in KEY_JOINTS else joint_radius * 0.6
        geoms.append(_build_sphere(pts[i], radius=r, color=color_joint))

    # Huesos
    for (a, b) in SKELETON_CONNECTIONS:
        if a < n and b < n:
            cyl = _build_cylinder(pts[a], pts[b], radius=bone_radius, color=color_bone)
            if cyl is not None:
                geoms.append(cyl)

    return geoms


def _floor_grid(size=2.0, step=0.25) -> o3d.geometry.LineSet:
    """Cuadrícula de suelo decorativa."""
    lines = []
    points = []
    idx = 0
    vals = np.arange(-size, size + step, step)
    for v in vals:
        # líneas en X
        points += [[-size, -1.0, v], [size, -1.0, v]]
        lines.append([idx, idx + 1]); idx += 2
        # líneas en Z
        points += [[v, -1.0, -size], [v, -1.0, size]]
        lines.append([idx, idx + 1]); idx += 2

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(points))
    ls.lines  = o3d.utility.Vector2iVector(np.array(lines))
    ls.paint_uniform_color([0.15, 0.15, 0.15])
    return ls


# ════════════════════════════════════════════════════════════════════════════
#  Clase principal
# ════════════════════════════════════════════════════════════════════════════

class DigitalTwin:
    """
    Gemelo digital 3D que corre en un hilo aparte.

    Interfaz pública
    ----------------
    start()                     Abre la ventana Open3D.
    stop()                      Cierra la ventana.
    update(player_lm, target_lm)  Actualiza posiciones (llama cada frame).
    set_result(rating)          "PERFECT" | "GOOD" | "MISS" | None
    is_alive()                  True mientras la ventana está abierta.
    """

    def __init__(self, window_title: str = "PoseDance 3D – Gemelo Digital"):
        self._title   = window_title
        self._lock    = threading.Lock()

        # Datos compartidos hilo-principal ↔ hilo-Open3D
        self._player_pts: Optional[np.ndarray] = None
        self._target_pts: Optional[np.ndarray] = None
        self._result:     Optional[str]        = None
        self._dirty = False        # True cuando hay datos nuevos
        self._running = False

        self._thread: Optional[threading.Thread] = None

    # ── API pública ──────────────────────────────────────────────────────

    def start(self):
        """Lanza la ventana Open3D en un hilo daemon."""
        self._running = True
        self._thread  = threading.Thread(
            target=self._render_loop, daemon=True, name="DigitalTwin"
        )
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def update(self, player_landmarks, target_landmarks=None):
        """
        Actualiza los landmarks del jugador y (opcionalmente) de la pose objetivo.
        Llama esto cada frame desde el bucle principal.
        """
        player_pts = _lm_to_np(player_landmarks)
        target_pts = _lm_to_np(target_landmarks) if target_landmarks else None

        with self._lock:
            self._player_pts = player_pts
            self._target_pts = target_pts
            self._dirty      = True

    def set_result(self, rating: Optional[str]):
        """Cambia el color del esqueleto del jugador según el resultado."""
        with self._lock:
            self._result = rating
            self._dirty  = True

    def is_alive(self) -> bool:
        return self._running and (self._thread is not None) and self._thread.is_alive()

    # ── bucle de renderizado ─────────────────────────────────────────────

    def _render_loop(self):
        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name=self._title,
            width=700, height=700,
            left=50, top=50,
        )

        # Fondo negro
        opt = vis.get_render_option()
        opt.background_color = np.array([0.05, 0.05, 0.08])
        opt.light_on = True

        # Cuadrícula de suelo (permanente)
        grid = _floor_grid()
        vis.add_geometry(grid)

        # Ejes de referencia pequeños
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        axes.translate([0, -1.0, 0])
        vis.add_geometry(axes)

        # Cámara inicial: vista frontal ligeramente elevada
        ctr = vis.get_view_control()
        ctr.set_zoom(0.55)
        ctr.set_front([0, 0.3, 1])
        ctr.set_up([0, 1, 0])
        ctr.set_lookat([0, 0, 0])

        # Geometrías activas (se sustituyen cada frame con dirty=True)
        active_geoms: List = []

        # Texto de estado (panel 2D) – Open3D no tiene texto 2D nativo,
        # usamos un marcador esférico de color para indicar el resultado.
        status_sphere = _build_sphere([0, 1.4, 0], radius=0.07, color=COLOR_GHOST)
        vis.add_geometry(status_sphere)

        last_snapshot_player = None
        last_snapshot_target = None
        last_result          = None

        try:
            while self._running:
                # Leer datos compartidos
                with self._lock:
                    dirty        = self._dirty
                    player_pts   = self._player_pts.copy() if self._player_pts is not None else None
                    target_pts   = self._target_pts.copy() if self._target_pts is not None else None
                    result       = self._result
                    self._dirty  = False

                if dirty:
                    # ── eliminar geometrías anteriores ──────────────────
                    for g in active_geoms:
                        vis.remove_geometry(g, reset_bounding_box=False)
                    active_geoms.clear()

                    # ── escoger color del jugador según resultado ───────
                    if result == "PERFECT":
                        col_j = COLOR_PERFECT; col_b = COLOR_PERFECT * 0.7
                        status_col = COLOR_PERFECT
                    elif result == "GOOD":
                        col_j = COLOR_GOOD;    col_b = COLOR_GOOD * 0.7
                        status_col = COLOR_GOOD
                    elif result == "MISS":
                        col_j = COLOR_MISS;    col_b = COLOR_MISS * 0.7
                        status_col = COLOR_MISS
                    else:
                        col_j = COLOR_PLAYER;  col_b = COLOR_PLAYER * 0.6
                        status_col = COLOR_GHOST

                    # ── pose objetivo (naranja, semitransparente simulado) ──
                    if target_pts is not None:
                        tg = _skeleton_geometries(
                            target_pts,
                            color_joint=COLOR_TARGET,
                            color_bone =COLOR_TARGET * 0.5,
                            joint_radius=0.035,
                            bone_radius =0.012,
                        )
                        active_geoms.extend(tg)

                    # ── esqueleto del jugador ───────────────────────────
                    if player_pts is not None:
                        pg = _skeleton_geometries(
                            player_pts,
                            color_joint=col_j,
                            color_bone =col_b,
                            joint_radius=0.05,
                            bone_radius =0.022,
                        )
                        active_geoms.extend(pg)
                    else:
                        # Sin detección: fantasma gris en posición neutra
                        ghost_pts = _default_tpose()
                        gg = _skeleton_geometries(
                            ghost_pts,
                            color_joint=COLOR_GHOST,
                            color_bone =COLOR_GHOST * 0.5,
                        )
                        active_geoms.extend(gg)

                    for g in active_geoms:
                        vis.add_geometry(g, reset_bounding_box=False)

                    # Actualizar esfera de estado
                    vis.remove_geometry(status_sphere, reset_bounding_box=False)
                    status_sphere = _build_sphere([0, 1.45, 0], radius=0.07, color=status_col)
                    vis.add_geometry(status_sphere, reset_bounding_box=False)

                vis.poll_events()
                vis.update_renderer()
                time.sleep(0.016)   # ~60 fps

        except Exception as e:
            print(f"[DigitalTwin] Error en render loop: {e}")
        finally:
            vis.destroy_window()
            self._running = False


# ════════════════════════════════════════════════════════════════════════════
#  Pose neutra (T-pose) para cuando no hay detección
# ════════════════════════════════════════════════════════════════════════════

def _default_tpose() -> np.ndarray:
    """
    33 puntos en T-pose aproximada, misma escala que _lm_to_np.
    Solo se usan los índices con conexiones en SKELETON_CONNECTIONS.
    """
    pts = np.zeros((33, 3), dtype=np.float64)
    # Cabeza
    pts[0]  = [ 0.00,  1.05,  0.0]   # nariz
    pts[1]  = [-0.05,  1.10,  0.02]
    pts[2]  = [-0.08,  1.08,  0.04]
    pts[3]  = [-0.10,  1.06,  0.06]
    pts[4]  = [ 0.05,  1.10,  0.02]
    pts[5]  = [ 0.08,  1.08,  0.04]
    pts[6]  = [ 0.10,  1.06,  0.06]
    pts[7]  = [-0.07,  1.07, -0.02]
    pts[8]  = [ 0.07,  1.07, -0.02]
    # Hombros
    pts[11] = [-0.35,  0.65,  0.0]
    pts[12] = [ 0.35,  0.65,  0.0]
    # Codos
    pts[13] = [-0.70,  0.65,  0.0]
    pts[14] = [ 0.70,  0.65,  0.0]
    # Muñecas
    pts[15] = [-1.05,  0.65,  0.0]
    pts[16] = [ 1.05,  0.65,  0.0]
    # Manos
    pts[17] = [-1.10,  0.60,  0.0]; pts[19] = [-1.12,  0.65,  0.0]; pts[21] = [-1.10,  0.70,  0.0]
    pts[18] = [ 1.10,  0.60,  0.0]; pts[20] = [ 1.12,  0.65,  0.0]; pts[22] = [ 1.10,  0.70,  0.0]
    # Caderas
    pts[23] = [-0.18,  0.0,   0.0]
    pts[24] = [ 0.18,  0.0,   0.0]
    # Rodillas
    pts[25] = [-0.18, -0.50,  0.0]
    pts[26] = [ 0.18, -0.50,  0.0]
    # Tobillos
    pts[27] = [-0.18, -1.00,  0.0]
    pts[28] = [ 0.18, -1.00,  0.0]
    # Pies
    pts[29] = [-0.22, -1.05,  0.05]; pts[31] = [-0.14, -1.05,  0.05]
    pts[30] = [ 0.22, -1.05,  0.05]; pts[32] = [ 0.14, -1.05,  0.05]
    return pts


# ════════════════════════════════════════════════════════════════════════════
#  Conversor de poses JSON → landmarks sintéticos
# ════════════════════════════════════════════════════════════════════════════

def pose_json_to_landmarks(pose_angles: Dict[str, float]):
    """
    Convierte un dict de ángulos articulares (poses.json) a un array (33,3)
    de landmarks sintéticos para mostrarlo como pose objetivo en el gemelo.

    La estrategia es: partir de la T-pose y rotar cada segmento según el ángulo.
    Es una aproximación cinemática directa simplificada.
    """
    pts = _default_tpose().copy()

    def rotate_segment(pivot_idx, end_idx, plane, target_angle_deg):
        """Rota el punto end_idx alrededor de pivot_idx en el plano dado."""
        pivot = pts[pivot_idx]
        vec   = pts[end_idx] - pivot
        length = np.linalg.norm(vec)
        if length < 1e-6:
            return

        current_angle = np.degrees(np.arctan2(vec[1], vec[0] if plane == "XY" else vec[2]))
        delta = np.radians(target_angle_deg - 180)  # 180° = brazo extendido

        if plane == "XY":
            c, s = np.cos(delta), np.sin(delta)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        else:   # YZ
            c, s = np.cos(delta), np.sin(delta)
            R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

        pts[end_idx] = pivot + R @ vec

    # Aplicar ángulos de codo (plano XY)
    if "left_elbow" in pose_angles:
        rotate_segment(13, 15, "XY", pose_angles["left_elbow"])
    if "right_elbow" in pose_angles:
        rotate_segment(14, 16, "XY", pose_angles["right_elbow"])

    # Aplicar ángulos de hombro (plano YZ)
    if "left_shoulder" in pose_angles:
        rotate_segment(11, 13, "YZ", pose_angles["left_shoulder"])
    if "right_shoulder" in pose_angles:
        rotate_segment(12, 14, "YZ", pose_angles["right_shoulder"])

    # Aplicar ángulos de rodilla
    if "left_knee" in pose_angles:
        rotate_segment(25, 27, "YZ", pose_angles["left_knee"])
    if "right_knee" in pose_angles:
        rotate_segment(26, 28, "YZ", pose_angles["right_knee"])

    return pts


# ════════════════════════════════════════════════════════════════════════════
#  Wrapper liviano de landmarks sintéticos (duck-type MediaPipe)
# ════════════════════════════════════════════════════════════════════════════

class _FakeLandmark:
    __slots__ = ("x", "y", "z")
    def __init__(self, x, y, z):
        self.x = x; self.y = y; self.z = z

def array_to_landmarks(pts: np.ndarray):
    """
    Convierte un array (N,3) a una lista de objetos con atributos x,y,z
    (compatible con _lm_to_np).
    """
    # Invertir el preprocesado de _lm_to_np para que quede en coords MediaPipe
    # Los landmarks sintéticos ya están en el espacio Open3D → los pasamos directo
    return [_FakeLandmark(float(p[0]), float(p[1]), float(p[2])) for p in pts]
