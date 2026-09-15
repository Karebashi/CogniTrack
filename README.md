# CogniTrack: Asistente Personal de Estudio y Plataforma de Analítica Pedagógica

> **Proyecto de Grado / Tesis:** Sistema no invasivo de visión por computador e inteligencia artificial para la detección en tiempo real de sobrecarga cognitiva, fatiga y desinterés en entornos de aprendizaje digital.

---

## 1. Modos de Uso de la Aplicación

Al ingresar a CogniTrack, el usuario puede seleccionar o alternar fluidamente entre dos modalidades principales:

### 🎯 1. Modo Uso Propio / Asistente Personal de Estudio
- **Monitoreo Biométrico No Invasivo:** Detección en tiempo real de parpadeo (EAR/PERCLOS), bostezos (MAR), tensión muscular en ceño (AU4) y orientación de mirada/cabeza con MediaPipe Face Mesh.
- **Pausa Automática por Sobrecarga Cognitiva Continua:** Si el sistema detecta 2 minutos continuos de tensión en ceño y parpadeo anómalo (alto esfuerzo mental o confusión sostenida), pausa automáticamente la sesión y despliega el asistente interactivo **CogniPause**:
  - Guía de respiración 4-7-8 con cronómetro visual y barra pulsante.
  - Regla 20-20-20 para aliviar tensión muscular y fatiga ocular.
  - Técnicas de descomposición de problemas complejos y pausa activa de 5 minutos.
- **Reporte Analítico Longitudinal al Finalizar:** Al culminar la sesión de estudio (1 hora o cualquier duración), entrega un diagnóstico cronológico estructurado:
  > *«Tuviste tu mayor pico de concentración en los primeros 25 minutos. A partir del minuto 40 tus ojos mostraron fatiga (PERCLOS alto) y perdiste el foco el 35% del tiempo. Recomendación: Estudia en bloques de 30 min y toma pausas activas.»*
  - Curva temporal visual de atención vs. fatiga a lo largo de los minutos de sesión.
  - Recomendación adaptativa de técnica Pomodoro basada en su biometría real.

### 👨‍🏫 2. Modo Uso Externo / Analítica y Mejora Pedagógica para Docentes
Diseñado para que profesores y diseñadores instruccionales prueben materiales virtuales o clases grabadas con una cohorte piloto (ej. 15 estudiantes sincronizados):
- **Gráfica Temporal Agregada de la Clase:** Curva minuto a minuto con el porcentaje de la cohorte en estado de Concentración (🟢), Sobrecarga/Confusión (🟠) y Desinterés/Fatiga (🔴).
- **Detección Automática de Hitos Críticos Pedagógicos:**
  - *«En el minuto 12:30 (cuando se explicó la fórmula matemática), el 80% de los estudiantes entró en sobrecarga cognitiva (confusión).»* -> Sugerencia didáctica: Añadir analogías gráficas y dividir la fórmula en 3 pasos previos.
  - *«En el minuto 28:00, el 70% cayó en desinterés o fatiga atencional.»* -> Sugerencia didáctica: Introducir un sondeo interactivo o pregunta aplicada para reactivar la atención.
- **Exportación de Informe Pedagógico en CSV:** Genera archivos listos para Excel (`utf-8-sig`) con el análisis cronológico completo para rediseño curricular.

---

## 2. Arquitectura del Pipeline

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
                              |  Baseline Calibrator (15s)    | (Normalización Z-score)
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  Temporal Aggregator (15-30s) | (PERCLOS, BPM, Bostezos)
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  Cognitive Classifier Engine  | (Heurística difusa + XAI)
                              +---------------+---------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
                     v                                                 v
        +--------------------------+                     +---------------------------+
        | Overload Interceptor     |                     | Longitudinal & Pedagogic  |
        | - Auto-pausa 2 min       |                     | - Picos de foco & PERCLOS |
        | - Respiración 4-7-8      |                     | - Cohorte 15 alumnos      |
        +--------------------------+                     +---------------------------+
```

---

## 3. Instalación y Requisitos

### Requisitos de Sistema
- Python 3.10 o superior
- Webcam integrada o USB compatible con UVC

### Instalación de Dependencias
```bash
pip install -r requirements.txt
```

---

## 4. Ejecución del Sistema

### Interfaz Gráfica de Usuario (GUI)
```bash
python gui_main.py
```
O ejecutando el script por lotes en Windows:
```cmd
run_cognitrack.bat
```

### Ejecución en Modo Consola / Benchmarking
```bash
python main.py --source 0 --show-mesh
```

---

## 5. Pruebas Automatizadas

Para ejecutar la suite completa de 14 pruebas unitarias e integración:
```bash
python -m pytest
```
