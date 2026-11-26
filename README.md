<div align="center">

# 🧠 CogniTrack

**Sistema no invasivo de visión por computador e inteligencia artificial para monitorear sobrecarga cognitiva, fatiga y desinterés en entornos de aprendizaje digital.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/MediaPipe-0.10.14-0097A7?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe" />
  <img src="https://img.shields.io/badge/NumPy-1.23%2B-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/SciPy-1.9%2B-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/CustomTkinter-5.2%2B-1F6AA5?style=for-the-badge" alt="CustomTkinter" />
  <img src="https://img.shields.io/badge/Pillow-9.0%2B-3776AB?style=for-the-badge" alt="Pillow" />
  <img src="https://img.shields.io/badge/pytest-24%20tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p>
  <a href="#descripción-y-contexto">Descripción</a> •
  <a href="#vista-previa-visual">Vista Previa</a> •
  <a href="#instalación-y-uso">Instalación</a> •
  <a href="#estructura-del-proyecto">Estructura</a> •
  <a href="#características-y-resultados-clave">Resultados</a>
</p>

</div>

---

## Descripción y Contexto

**CogniTrack** es una plataforma de analítica cognitiva y asistencia al estudio desarrollada como proyecto de grado. Analiza en tiempo real el flujo de video de una cámara web estándar (o archivo de video) mediante 478 puntos clave faciales 3D de MediaPipe Face Mesh, sin hardware especializado ni sensores invasivos.

El sistema resuelve dos necesidades concretas en el aprendizaje virtual:

1. **Asistencia personal al estudiante:** monitorea parpadeo (`EAR` y `PERCLOS`), bostezos (`MAR`), tensión en el entrecejo (`AU4`), orientación de la cabeza (`solvePnP`) y dirección de la mirada para detectar cuándo el usuario está **Concentrado**, en **Sobrecarga Cognitiva** o en **Desinterés / Fatiga**, interviniendo con pausas activas y reportes longitudinales.
2. **Analítica pedagógica para docentes:** consolida sesiones de cohortes piloto (por ejemplo, 15 estudiantes) para detectar en qué minuto exacto de una clase virtual ocurre confusión masiva o pérdida de atención y emitir recomendaciones didácticas exportables a CSV.

> [!IMPORTANT]
> **Valor diferencial del pipeline:** CogniTrack calibra una línea base individual de 15 segundos usando **Mediana y MAD** (resistente a parpadeos y valores atípicos), diferencia entre **tomar apuntes en el escritorio** y distraerse mirando fuera de pantalla, y emplea acumuladores **Leaky Bucket** con histéresis para evitar falsas alarmas por gestos momentáneos.

---

## Vista Previa Visual

Actualmente el repositorio no incluye capturas de pantalla ni gráficos estáticos en una carpeta `assets/`. Para enriquecer la portada en GitHub, puedes guardar capturas reales de la aplicación en `assets/` y descomentar la siguiente tabla:

> Capturas recomendadas:
> - `assets/dashboard_principal.png`: ventana principal de `gui_main.py` mostrando el video con la malla facial, métricas en tiempo real y modo de privacidad.
> - `assets/cognipause_alerta.png`: diálogo modal **CogniPause** (respiración 4-7-8) o **CogniReactivation** tras disparar un interceptor.
> - `assets/analitica_docente.png`: panel **Analítica y Mejora Pedagógica para Docentes** con los hitos críticos de la cohorte.

<!--
<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="assets/dashboard_principal.png" alt="Dashboard principal de CogniTrack" width="420" />
        <br />
        <sub><b>Dashboard en Tiempo Real (GUI)</b></sub>
      </td>
      <td align="center">
        <img src="assets/cognipause_alerta.png" alt="Asistente CogniPause 4-7-8" width="420" />
        <br />
        <sub><b>Auto-pausa CogniPause (Respiración 4-7-8)</b></sub>
      </td>
    </tr>
    <tr>
      <td colspan="2" align="center">
        <img src="assets/analitica_docente.png" alt="Analítica pedagógica para docentes" width="640" />
        <br />
        <sub><b>Panel de Analítica Pedagógica por Cohorte</b></sub>
      </td>
    </tr>
  </table>
</div>
-->

---

## Stack Tecnológico

- **Lenguajes:**
  - **Python 3.10+** (verificado en entorno virtual con Python 3.11) y script por lotes **Batch** (`run_cognitrack.bat`) para Windows.
- **Librerías y Frameworks:**
  - **Visión por computador:** `opencv-python` (`>=4.8.0`), `mediapipe` (`0.10.14`) y `protobuf` (`>=4.25.3,<5`).
  - **Cálculo numérico y estadístico:** `numpy` (`>=1.23.0`) y `scipy` (`>=1.9.0`).
  - **Interfaz gráfica de escritorio:** `customtkinter` (`>=5.2.0`) y `pillow` (`>=9.0.0`).
- **Herramientas, Persistencia y Pruebas:**
  - **Exportación de datos:** archivos **CSV** (`utf-8-sig`) generados automáticamente en `reportes_cognitrack/`.
  - **Audio del sistema:** alertas acústicas no bloqueantes mediante `winsound` (Windows) y campana de terminal en otros sistemas.
  - **Testing automatizado:** `pytest` (`>=7.0.0`) con 24 pruebas unitarias e integración.

---

## Instalación y Uso

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/Karebashi/CogniTrack.git
   cd CogniTrack
   ```

2. **Crear y activar un entorno virtual:**
   ```bash
   # En Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # En Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar la interfaz gráfica de escritorio (GUI):**
   ```bash
   python gui_main.py
   ```
   En Windows también puedes iniciar directamente el lanzador automático (detecta `.venv` y recurre al modo consola si falla la GUI):
   ```bash
   .\run_cognitrack.bat
   ```
   > Dentro de la GUI puedes elegir una cámara física (`Cámara 0 (DSHOW)`, `Cámara 0 (Default)`, `Cámara 1`) o probar el flujo completo sin webcam mediante **Modo Simulación Demo**.

5. **Ejecutar en modo consola / HUD OpenCV o headless:**
   ```bash
   # Webcam con malla de landmarks superpuesta
   python main.py --source 0 --show-mesh

   # Video grabado con exportación de telemetría cruda a CSV y modo privacidad
   python main.py --source ruta/al/video.mp4 --privacy-mode --csv-log reportes_cognitrack/telemetria.csv

   # Ejecución sin ventana gráfica (benchmarking por lotes)
   python main.py --source ruta/al/video.mp4 --headless
   ```
   Controles en ventana OpenCV: `q` o `ESC` (salir y generar resumen), `c` (recalibrar línea base), `l` (mostrar/ocultar malla), `p` (activar/desactivar modo privacidad).

6. **Ejecutar la suite de pruebas:**
   ```bash
   python -m pytest
   ```

---

## Estructura del Proyecto

<details>
<summary>📂 <b>Ver estructura del proyecto</b></summary>

```text
CogniTrack/
├── cognitrack/
│   ├── __init__.py                        # Metadatos y versión del paquete (v1.0.0)
│   ├── config.py                          # Índices de MediaPipe (478 landmarks) y umbrales biométricos
│   ├── data_models.py                     # Esquemas tipados (CognitiveState, RawFrameFeatures, WindowFeatures)
│   ├── core/
│   │   ├── face_mesh_engine.py            # Motor MediaPipe Face Mesh con suavizado EMA y tolerancia a dropout
│   │   ├── feature_extractor.py           # Cálculo vectorizado de EAR, MAR, proxy AU4, pose 3D (solvePnP) y mirada
│   │   ├── calibrator.py                  # Calibración inicial (15s) con Mediana/MAD y adaptación de deriva
│   │   ├── temporal_aggregator.py         # Ventana deslizante (PERCLOS, parpadeos/min, bostezos, tensión AU4)
│   │   ├── classifier.py                  # Motor de inferencia heurístico + EWMA + histéresis + protocolo ML
│   │   ├── overload_interceptor.py        # Acumulador Leaky Bucket (120s) para sobrecarga cognitiva
│   │   ├── disengagement_interceptor.py   # Acumulador Leaky Bucket (90s) para fatiga/desinterés (respeta apuntes)
│   │   ├── session_manager.py             # Registro post-calibración, métricas consolidadas y exportación CSV
│   │   ├── longitudinal_analytics.py      # Diagnóstico cronológico por segmentos y recomendación Pomodoro
│   │   ├── pedagogical_analytics.py       # Analítica de cohorte piloto docente e hitos críticos de clase
│   │   └── sound_alert_manager.py         # Alertas acústicas asíncronas con control de enfriamiento
│   └── ui/
│       ├── gui_app.py                     # Aplicación principal CustomTkinter (arquitectura productor-consumidor)
│       ├── visualizer.py                  # Renderizado de HUD sobre OpenCV con soporte de modo privacidad
│       ├── cogni_pause_dialog.py          # Diálogo CogniPause (respiración 4-7-8 y pausa activa 20-20-20)
│       ├── cogni_reactivation_dialog.py   # Diálogo CogniReactivation ante fatiga o somnolencia prolongada
│       ├── session_summary_dialog.py      # Ventana de resumen de sesión y diagnóstico longitudinal
│       └── pedagogical_dashboard.py       # Panel interactivo para docentes con exportación CSV
├── tests/                                 # 24 pruebas unitarias e integración (calibración, pipeline y analítica)
├── reportes_cognitrack/                   # Directorio de salida para reportes CSV de sesiones
├── gui_main.py                            # Punto de entrada principal para la interfaz gráfica de escritorio
├── main.py                                # Punto de entrada CLI / OpenCV HUD con argumentos configurables
├── run_cognitrack.bat                     # Lanzador rápido para Windows con autodetección de .venv
├── requirements.txt                       # Dependencias del proyecto
└── README.md                              # Documentación principal del repositorio
```

</details>

---

## Características y Resultados Clave

- **Extracción biométrica multicriterio en tiempo real:** integra cierre ocular (`EAR`), apertura bucal (`MAR`), contracción del entrecejo (`AU4`), pose 3D de cabeza (`Pitch`, `Yaw`, `Roll`) y posición horizontal del iris (`468`/`473`).
- **Calibración personalizada y estabilidad temporal:** normaliza las métricas en *Z-scores* respecto a la línea base de cada usuario (adaptándose a anatomías distintas y uso de gafas) y aplica suavizado EWMA más histéresis (`min_dwell_frames=8`) para eliminar parpadeos de estado.
- **Distinción entre toma de apuntes y distracción:** identifica postura inclinada hacia el cuaderno (`is_note_taking`) con ojos abiertos y sin bostezos para no penalizar la escritura activa como desinterés.
- **Intervención automática con Leaky Bucket:**
  - **CogniPause** ante sobrecarga cognitiva sostenida (120 s acumulados) con cronómetro visual de respiración **4-7-8**, regla **20-20-20** y pausas configurables.
  - **CogniReactivation** ante fatiga o somnolencia prolongada (90 s acumulados) con estrategias de reactivación física y cognitiva.
- **Analítica longitudinal y modo docente:** genera diagnóstico narrativo por bloques temporales al cierre de cada sesión e incluye un módulo de cohorte piloto (15 estudiantes) para detectar picos de sobrecarga o abandono atencional en clases virtuales.
- **Privacidad y validación:** incluye **Modo Privacidad** para ocultar el video y mostrar únicamente telemetría, y cuenta con **24 pruebas automatizadas** (`pytest`) cubriendo extracción, calibración, interceptores, analítica y pipeline sintético.

---

<div align="center">
  Desarrollado por <a href="https://github.com/Karebashi">Michell Santiago Lopez Vargas</a> • <a href="https://www.linkedin.com/in/michell-santiago-lopez-vargas-274a1a371/">LinkedIn</a>
  <br />
  En colaboración con <b>Daniela Alejandra Romero Cortes</b> • <a href="https://www.linkedin.com/in/daniela-romero-98542a1ab/">LinkedIn</a>
</div>
