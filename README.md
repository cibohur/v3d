# PoseDance 3D — Entrega 1

Juego de detección de poses estilo Just Dance usando **MediaPipe** + **OpenCV**.
Sin necesidad de hardware especial: funciona con una o dos webcams / cámaras IP.

---

## Instalación

```bash
pip install -r requirements.txt
```

> Requiere Python 3.9+. Probado con mediapipe 0.10 y opencv-python 4.9.

---

## Ejecución rápida

```bash
# Una webcam local
python main.py

# Dos cámaras IP (DroidCam / IP Webcam)
python main.py --cam1 http://192.168.1.10:8080/video \
               --cam2 http://192.168.1.11:8080/video

# Ver poses disponibles
python main.py --list-poses

# Empezar con una pose concreta
python main.py --pose SQUAT

# Ocultar etiquetas de ángulos
python main.py --no-angles
```

---

## Controles

| Tecla | Acción |
|-------|--------|
| `Q` / `ESC` | Salir |
| `N` | Siguiente pose |
| `R` | Reiniciar (puntuación a 0) |

---

## Flujo de una ronda

```
COUNTDOWN (3s)  →  EVAL (1.5s)  →  RESULT (2s)  →  siguiente pose
```

1. Cuenta atrás de 3 segundos.
2. Ventana de evaluación: se mide el mejor ángulo del jugador.
3. Se muestra **PERFECT / GOOD / MISS** con su puntuación.
4. Pasa automáticamente a la siguiente pose.

---

## Estructura del proyecto

```
PoseDance3D/
├── main.py              ← punto de entrada + motor del juego
├── capture.py           ← abstracción de cámara (local / IP)
├── detection.py         ← wrapper MediaPipe Pose
├── pose_classifier.py   ← cálculo de ángulos y clasificación
├── poses.json           ← catálogo de poses objetivo
└── requirements.txt
```

---

## Añadir poses propias

Edita `poses.json`. Cada pose es un objeto con los ángulos articulares
que el jugador debe alcanzar (en grados):

```json
"JUMP_KICK": {
  "description": "Patada lateral",
  "right_knee": 150,
  "right_hip":  60
}
```

Articulaciones disponibles:
`left_elbow`, `right_elbow`, `left_shoulder`, `right_shoulder`,
`left_knee`, `right_knee`, `left_hip`, `right_hip`

---

## Umbrales de puntuación

| Rating  | Error medio | Puntos base |
|---------|-------------|-------------|
| PERFECT | < 10°       | 300 × combo |
| GOOD    | < 25°       | 100 × combo |
| MISS    | ≥ 25°       | 0           |

El multiplicador de combo sube 1 punto por cada 3 aciertos consecutivos.

---

## Entrega 2 (próximos pasos)

- [ ] Calibración estéreo entre las dos cámaras.
- [ ] Triangulación 3D de los landmarks.
- [ ] Gemelo digital en Open3D.
- [ ] Robot virtual que muestra la pose objetivo en 3D.
