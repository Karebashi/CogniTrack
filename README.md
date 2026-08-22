# CogniTrack: Real-Time Cognitive State & Engagement Tracker

> **Proyecto de Grado / Tesis:** Sistema no invasivo de visión por computador para la detección en tiempo real de sobrecarga cognitiva y desinterés en entornos de aprendizaje digital.

---

## 1. Descripción y Arquitectura

**CogniTrack** monitoriza y clasifica en tiempo real el estado mental y atencional del estudiante frente a su pantalla utilizando únicamente la cámara web estándar, bajo un paradigma de **privacidad total (procesamiento edge local, sin almacenamiento de video)**.

El sistema clasifica el comportamiento en tres estados fundamentales:
1. **Concentrado / Enfocado (`FOCUSED`):** Mirada alineada a pantalla, postura erguida/estable, frecuencia de parpadeo rítmica (12-25 blinks/min), PERCLOS bajo y ausencia de tensión en ceño.
2. **Sobrecarga Cognitiva / Confusión (`COGNITIVE_OVERLOAD`):** Tensión sostenida del entrecejo (AU4 - *Corrugator supercilii*), parpadeo alterado (taquipsiquia atencional o fijación excesiva) y micro-inclinaciones de cabeza.
3. **Aburrimiento / Distracción / Fatiga (`BOREDOM_DISTRACTION`):** Ojos entrecerrados / PERCLOS alto (>15%), parpadeos lentos prolongados, bostezos detectados (MAR elevado), desvío de mirada persistente fuera de pantalla y postura decaída.

```text
                                  +-----------------------+
                                  |    Webcam / Video     |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |  MediaPipe Face Mesh  | (478 Landmarks 3D)
                                  +-----------+-----------+
                                              |
                                              v
                              +-------------------------------+
                              |  Feature Extraction (Vectors) |
                              |  - EAR (Ojos)                 |
                              |  - MAR (Boca/Bostezos)        |
                              |  - AU4 Proxy (Entrecejo)      |
                              |  - solvePnP 3D (Pose/Gaze)    |
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  Baseline Calibrator (30s)    | (Normalización Z-score)
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  Temporal Aggregator (15-30s) | (PERCLOS, BPM, Bostezos)
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  Cognitive Classifier Engine  | (Heurística difusa + ML)
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  OpenCV HUD Dashboard (Local) |
                              +-------------------------------+
```

---

## 2. Instalación y Requisitos

### Requisitos de Sistema
- Python 3.10 o superior
- Webcam integrada o USB compatible con UVC

### Instalación de Dependencias
```bash
pip install -r requirements.txt
```

---

## 3. Uso y Modos de Ejecución

### 1. Ejecutable Independiente de Windows (.exe)
Puedes ejecutar directamente el binario compilado sin necesidad de consola de comandos:
- Archivo ejecutable: [`dist/CogniTrack/CogniTrack.exe`](file:///C:/Users/Usuario/.gemini/antigravity-ide/scratch/cognitrack/dist/CogniTrack/CogniTrack.exe)
- O haciendo doble clic en el archivo lanzador: [`run_cognitrack.bat`](file:///C:/Users/Usuario/.gemini/antigravity-ide/scratch/cognitrack/run_cognitrack.bat)

### 2. Ejecución desde Código Fuente (Python)
```bash
python main.py --source 0 --show-mesh
```

### Opciones de Línea de Comandos
```bash
python main.py \
  --source 0 \
  --calibration-time 20.0 \
  --window-size 15.0 \
  --show-mesh \
  --csv-log data/session_telemetry.csv
```

| Argumento | Tipo | Por Defecto | Descripción |
| :--- | :--- | :--- | :--- |
| `--source` | `str/int` | `0` | Índice de cámara (`0`) o ruta a archivo de video (`.mp4`) |
| `--calibration-time`| `float` | `20.0` | Duración en segundos de la calibración inicial de línea base |
| `--window-size` | `float` | `15.0` | Duración en segundos de la ventana deslizante de agregación |
| `--show-mesh` | `flag` | `False` | Renderiza la malla de landmarks sobre el rostro |
| `--privacy-mode` | `flag` | `False` | Oculta el video de la cámara mostrando únicamente la telemetría |
| `--csv-log` | `str` | `None` | Exporta la telemetría frame a frame y métricas agregadas a CSV |
| `--headless` | `flag` | `False` | Modo sin interfaz gráfica para benchmarks y pruebas por lotes |

---

## 4. Controles Interactivos en Vivo

Durante la ejecución de la ventana de visualización:
- **`q` o `ESC`**: Cerrar y salir de la aplicación.
- **`c`**: Forzar una nueva calibración de línea base (útil si el estudiante cambia de postura).
- **`l`**: Alternar la visualización de la malla facial (Landmarks Mesh ON/OFF).
- **`p`**: Alternar el **Modo Privacidad** (desactiva el renderizado de la cámara en pantalla).

---

## 5. Ejecución de la Suite de Pruebas

Para validar el extractor matemático y el pipeline sintético:
```bash
pytest tests/ -v
```
