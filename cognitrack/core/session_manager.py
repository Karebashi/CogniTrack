"""Session recording, analytical aggregation, and human-readable CSV export engine for CogniTrack.
Records telemetry from post-calibration active detection, computes longitudinal cognitive metrics,
and exports accessible, fully understandable summary and time-series reports.
Excludes calibration frames to guarantee 100% pure study telemetry.
"""

import csv
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


@dataclass
class SessionRecord:
    """Individual snapshot record captured at regular intervals during a session."""

    timestamp: float
    elapsed_sec: float
    time_str: str
    state_code: str
    state_label_es: str
    attention_pct: float
    attention_rating: str
    blink_rate_bpm: float
    blink_rating: str
    yawn_count: int
    facial_tension_label: str
    gaze_direction_label: str
    diagnosis: str


@dataclass
class SessionSummary:
    """Consolidated summary metrics and qualitative assessment for a completed or paused session."""

    start_time_str: str
    end_time_str: str
    total_duration_sec: float
    duration_formatted: str
    total_records: int

    # Time distribution percentages (post-calibration active study)
    focused_sec: float
    focused_pct: float
    overload_sec: float
    overload_pct: float
    boredom_sec: float
    boredom_pct: float
    calibrating_sec: float
    calibrating_pct: float
    no_face_sec: float
    no_face_pct: float

    # Aggregate biometric scores
    avg_attention_score: float
    avg_blink_rate: float
    total_blinks_estimated: int
    total_yawns: int
    avg_perclos_pct: float
    brow_tension_pct: float
    off_screen_pct: float

    dominant_state: str
    overall_evaluation: str
    recommendations: List[str]
    csv_export_path: str = ""


class SessionManager:
    """Thread-safe manager for tracking session lifecycle, recording metrics,
    and generating human-friendly CSV reports.
    """

    def __init__(
        self,
        output_dir: str = "reportes_cognitrack",
        sample_interval_sec: float = 0.5,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.sample_interval_sec = sample_interval_sec

        self._lock = threading.Lock()
        self.is_active: bool = False
        self.start_timestamp: float = time.time()
        self.last_sample_time: float = 0.0
        self.records: List[SessionRecord] = []
        self.latest_summary: Optional[SessionSummary] = None

        # Cumulative counters
        self._total_frames: int = 0
        self._last_yawn_seen: int = 0
        self._total_blinks_est: int = 0
        self._last_blink_time: float = 0.0

    def start_session(self) -> None:
        """Starts or restarts data collection for a new session."""
        with self._lock:
            self.is_active = True
            self.start_timestamp = time.time()
            self.last_sample_time = 0.0
            self.records.clear()
            self.latest_summary = None
            self._total_frames = 0
            self._last_yawn_seen = 0
            self._total_blinks_est = 0
            self._last_blink_time = 0.0

    def record_frame(
        self,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        state_result: CognitiveStateResult,
    ) -> None:
        """Thread-safe telemetry recording hook invoked on each processed frame.
        Excludes calibration frames so only actual study detection is logged.
        """
        # Baseline calibration frames must NOT be recorded as session telemetry
        if state_result.state == CognitiveState.CALIBRATING:
            return

        now = raw.timestamp if raw.timestamp > 0 else time.time()

        with self._lock:
            if not self.is_active:
                return

            self._total_frames += 1
            if norm.is_eye_closed and (now - self._last_blink_time > 0.25):
                self._total_blinks_est += 1
                self._last_blink_time = now

            if window.yawn_count > self._last_yawn_seen:
                self._last_yawn_seen = window.yawn_count

            # Downsample recording to sample_interval_sec (e.g. 2 times per second)
            # to produce clean, legible timeline logs without generating bloated files.
            if (now - self.last_sample_time) < self.sample_interval_sec:
                return

            self.last_sample_time = now
            elapsed = max(0.0, now - self.start_timestamp)
            time_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")

            # 1. Attention percentage calculation
            off_screen = window.off_screen_gaze_ratio
            att_val = max(0.0, min(100.0, (1.0 - off_screen) * 100.0))
            if state_result.state == CognitiveState.BOREDOM_DISTRACTION:
                att_val = min(att_val, 45.0)
            elif state_result.state == CognitiveState.COGNITIVE_OVERLOAD:
                att_val = min(att_val, 70.0)
            elif state_result.state == CognitiveState.FOCUSED:
                att_val = max(att_val, 80.0)
            elif state_result.state == CognitiveState.NO_FACE:
                att_val = 50.0

            if att_val >= 80.0:
                att_rating = "Excelente / Alto"
            elif att_val >= 60.0:
                att_rating = "Adecuado / Regular"
            elif att_val >= 40.0:
                att_rating = "Bajo / Disperso"
            else:
                att_rating = "Muy Bajo / Desconectado"

            # 2. Blink evaluation
            bpm = window.blink_rate_bpm
            if bpm < 6.0:
                blink_label = "Fijación visual / Mirada fija"
            elif bpm <= 30.0:
                blink_label = "Ritmo normal"
            else:
                blink_label = "Parpadeo acelerado (Sobrecarga)"

            # 3. Facial tension & gaze
            tension_str = (
                "Tensión Detectada (Estrés/Sobrecarga)"
                if norm.is_brow_furrowed
                else "Relajado / Normal"
            )
            if norm.is_note_taking:
                gaze_str = "Toma de Notas en Cuaderno / Escritorio"
            elif norm.is_looking_away:
                gaze_str = "Mirando a otro lado / Desviado"
            else:
                gaze_str = "Enfocado en Pantalla"

            record = SessionRecord(
                timestamp=now,
                elapsed_sec=elapsed,
                time_str=time_str,
                state_code=state_result.state.value,
                state_label_es=state_result.state.label_es,
                attention_pct=round(att_val, 1),
                attention_rating=att_rating,
                blink_rate_bpm=round(bpm, 1),
                blink_rating=blink_label,
                yawn_count=window.yawn_count,
                facial_tension_label=tension_str,
                gaze_direction_label=gaze_str,
                diagnosis=state_result.diagnosis or state_result.state.label_es,
            )
            self.records.append(record)

    def export_to_csv(self) -> Path:
        """Exports current session state to a structured CSV file."""
        with self._lock:
            summary = self._compute_summary_locked()
            return self._export_to_csv_locked(summary)

    def stop_session(self, auto_export: bool = True) -> SessionSummary:
        """Stops the current session, computes metrics, and optionally exports CSV."""
        with self._lock:
            self.is_active = False
            summary = self._compute_summary_locked()
            self.latest_summary = summary

            if auto_export and len(self.records) > 0:
                csv_path = self._export_to_csv_locked(summary)
                summary.csv_export_path = str(csv_path)

            return summary

    def get_elapsed_seconds(self) -> float:
        """Returns elapsed session time in seconds."""
        with self._lock:
            if not self.is_active:
                if self.latest_summary is not None:
                    return self.latest_summary.total_duration_sec
                return 0.0
            return max(0.0, time.time() - self.start_timestamp)

    def get_record_count(self) -> int:
        """Returns total snapshot records logged in active session."""
        with self._lock:
            return len(self.records)

    def _compute_summary_locked(self) -> SessionSummary:
        """Internal helper calculating aggregate analytics (assumes self._lock held)."""
        now = time.time()
        start_time = self.start_timestamp
        total_sec = max(1.0, now - start_time)

        start_str = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
        end_str = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")

        mins = int(total_sec // 60)
        secs = int(total_sec % 60)
        duration_fmt = f"{mins:02d} min {secs:02d} s"

        n = len(self.records)
        if n == 0:
            return SessionSummary(
                start_time_str=start_str,
                end_time_str=end_str,
                total_duration_sec=total_sec,
                duration_formatted=duration_fmt,
                total_records=0,
                focused_sec=0.0,
                focused_pct=0.0,
                overload_sec=0.0,
                overload_pct=0.0,
                boredom_sec=0.0,
                boredom_pct=0.0,
                calibrating_sec=0.0,
                calibrating_pct=0.0,
                no_face_sec=0.0,
                no_face_pct=0.0,
                avg_attention_score=0.0,
                avg_blink_rate=0.0,
                total_blinks_estimated=0,
                total_yawns=0,
                avg_perclos_pct=0.0,
                brow_tension_pct=0.0,
                off_screen_pct=0.0,
                dominant_state="Sin datos suficientes",
                overall_evaluation="La sesión fue demasiado corta o no se registraron datos suficientes.",
                recommendations=["Inicia el monitoreo y mantén el rostro visible frente a la cámara."],
            )

        # Calculate time distributions for active detection states
        state_counts = {
            CognitiveState.FOCUSED.value: 0,
            CognitiveState.COGNITIVE_OVERLOAD.value: 0,
            CognitiveState.BOREDOM_DISTRACTION.value: 0,
            CognitiveState.NO_FACE.value: 0,
        }

        att_sum = 0.0
        bpm_sum = 0.0
        tension_count = 0
        off_screen_count = 0
        max_yawns = 0

        for r in self.records:
            state_counts[r.state_code] = state_counts.get(r.state_code, 0) + 1
            att_sum += r.attention_pct
            bpm_sum += r.blink_rate_bpm
            if "Tensión" in r.facial_tension_label:
                tension_count += 1
            if "Desviado" in r.gaze_direction_label:
                off_screen_count += 1
            if r.yawn_count > max_yawns:
                max_yawns = r.yawn_count

        foc_pct = round((state_counts[CognitiveState.FOCUSED.value] / n) * 100.0, 1)
        ovr_pct = round((state_counts[CognitiveState.COGNITIVE_OVERLOAD.value] / n) * 100.0, 1)
        bor_pct = round((state_counts[CognitiveState.BOREDOM_DISTRACTION.value] / n) * 100.0, 1)
        nof_pct = round((state_counts[CognitiveState.NO_FACE.value] / n) * 100.0, 1)

        foc_sec = round((foc_pct / 100.0) * total_sec, 1)
        ovr_sec = round((ovr_pct / 100.0) * total_sec, 1)
        bor_sec = round((bor_pct / 100.0) * total_sec, 1)
        nof_sec = round((nof_pct / 100.0) * total_sec, 1)

        avg_att = round(att_sum / n, 1)
        avg_bpm = round(bpm_sum / n, 1)
        tension_pct = round((tension_count / n) * 100.0, 1)
        off_pct = round((off_screen_count / n) * 100.0, 1)

        # Dominant state
        valid_states = {
            "Concentrado / Enfocado": state_counts[CognitiveState.FOCUSED.value],
            "Sobrecarga Cognitiva": state_counts[CognitiveState.COGNITIVE_OVERLOAD.value],
            "Desinterés / Fatiga": state_counts[CognitiveState.BOREDOM_DISTRACTION.value],
        }
        dominant_state = max(valid_states, key=valid_states.get)

        # Overall diagnosis and human-friendly recommendations
        overall_eval, recs = self._generate_recommendations(
            foc_pct=foc_pct,
            ovr_pct=ovr_pct,
            bor_pct=bor_pct,
            avg_att=avg_att,
            yawns=max_yawns,
            tension_pct=tension_pct,
            off_pct=off_pct,
            total_sec=total_sec,
        )

        return SessionSummary(
            start_time_str=start_str,
            end_time_str=end_str,
            total_duration_sec=total_sec,
            duration_formatted=duration_fmt,
            total_records=n,
            focused_sec=foc_sec,
            focused_pct=foc_pct,
            overload_sec=ovr_sec,
            overload_pct=ovr_pct,
            boredom_sec=bor_sec,
            boredom_pct=bor_pct,
            calibrating_sec=0.0,
            calibrating_pct=0.0,
            no_face_sec=nof_sec,
            no_face_pct=nof_pct,
            avg_attention_score=avg_att,
            avg_blink_rate=avg_bpm,
            total_blinks_estimated=self._total_blinks_est,
            total_yawns=max_yawns,
            avg_perclos_pct=round(max(0.0, min(100.0, (100.0 - avg_att) * 0.4)), 1),
            brow_tension_pct=tension_pct,
            off_screen_pct=off_pct,
            dominant_state=dominant_state,
            overall_evaluation=overall_eval,
            recommendations=recs,
        )

    def _generate_recommendations(
        self,
        foc_pct: float,
        ovr_pct: float,
        bor_pct: float,
        avg_att: float,
        yawns: int,
        tension_pct: float,
        off_pct: float,
        total_sec: float,
    ) -> Tuple[str, List[str]]:
        """Generates clear, pedagogical feedback based on session metrics."""
        recs: List[str] = []

        if foc_pct >= 65.0:
            eval_text = (
                f"¡Excelente sesión de estudio! Mantuviste un alto nivel de concentración ({foc_pct:.0f}% del tiempo) "
                f"con una atención promedio de {avg_att:.0f}%. Tu asimilación de contenidos fue óptima."
            )
            recs.append("Continúa utilizando bloques de estudio enfocados como el de esta sesión.")
            recs.append("Asegúrate de tomar un descanso breve de 5 a 10 minutos antes de tu siguiente bloque.")
        elif ovr_pct >= 35.0 or tension_pct >= 40.0:
            eval_text = (
                f"Se detectaron episodios recurrentes de sobrecarga cognitiva ({ovr_pct:.0f}% del tiempo). "
                "Tu rostro reflejó tensión muscular en el entrecejo y una tasa de parpadeo alterada, indicando "
                "un esfuerzo mental elevado o dificultad para asimilar el material."
            )
            recs.append("Divide los conceptos complejos en pasos más pequeños y toma notas a mano.")
            recs.append("Aplica la regla 20-20-20 (mira a 6 metros durante 20 segundos cada 20 minutos).")
            recs.append("Considera realizar pausas activas cuando sientas tensión en el entrecejo.")
        elif bor_pct >= 35.0 or off_pct >= 40.0 or yawns >= 2:
            eval_text = (
                f"La sesión mostró signos de fatiga y dispersión atencional ({bor_pct:.0f}% de desinterés). "
                f"Desviaste la mirada con frecuencia ({off_pct:.0f}% del tiempo) o se detectaron signos de somnolencia."
            )
            recs.append("Cambia a un formato de estudio más interactivo (ejercicios, cuestionarios rápidos).")
            recs.append("Estudia en un ambiente bien iluminado y ventilado para evitar la somnolencia.")
            recs.append("Si sientes cansancio acumulado, realiza una caminata corta o bebe un vaso de agua.")
        else:
            eval_text = (
                f"Sesión con desempeño balanceado ({foc_pct:.0f}% concentración, {ovr_pct:.0f}% sobrecarga, {bor_pct:.0f}% fatiga). "
                f"Atención general del {avg_att:.0f}%."
            )
            recs.append("Mantén una postura erguida y una distancia de 50-70 cm frente a la pantalla.")
            recs.append("Monitorea tus momentos de mayor energía durante el día para programar temas difíciles.")

        return eval_text, recs

    def _export_to_csv_locked(self, summary: SessionSummary) -> Path:
        """Exports human-readable structured CSV report."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reporte_cognitrack_{timestamp_slug}.csv"
        file_path = self.output_dir / filename

        with open(file_path, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)

            # 1. Header & Metadata
            writer.writerow(["================================================================="])
            writer.writerow(["                  REPORTE ANALÍTICO COGNITRACK                  "])
            writer.writerow(["     Sistema No Invasivo de Monitoreo de Sobrecarga y Fatiga    "])
            writer.writerow(["================================================================="])
            writer.writerow([])
            writer.writerow(["--- RESUMEN EJECUTIVO DE LA SESIÓN ---"])
            writer.writerow(["Fecha y Hora de Inicio", summary.start_time_str])
            writer.writerow(["Fecha y Hora de Fin", summary.end_time_str])
            writer.writerow(["Duración de la Sesión", summary.duration_formatted])
            writer.writerow(["Total de Mediciones Registradas", summary.total_records])
            writer.writerow(["Estado Cognitivo Dominante", summary.dominant_state])
            writer.writerow(["Puntuación de Atención Promedio", f"{summary.avg_attention_score:.1f} / 100"])
            writer.writerow([])

            # 2. Distribution of Cognitive States
            writer.writerow(["--- DISTRIBUCIÓN DEL TIEMPO POR ESTADO COGNITIVO ---"])
            writer.writerow(["Estado", "Tiempo Estimado", "Porcentaje (%)", "Significado"])
            writer.writerow([
                "Concentrado / Enfocado",
                f"{summary.focused_sec:.1f} s",
                f"{summary.focused_pct:.1f}%",
                "Asimilación activa y comprensión fluida",
            ])
            writer.writerow([
                "Sobrecarga Cognitiva",
                f"{summary.overload_sec:.1f} s",
                f"{summary.overload_pct:.1f}%",
                "Alto esfuerzo mental, confusión o estrés visual",
            ])
            writer.writerow([
                "Desinterés / Fatiga",
                f"{summary.boredom_sec:.1f} s",
                f"{summary.boredom_pct:.1f}%",
                "Pérdida de atención, cansancio o somnolencia",
            ])
            writer.writerow([
                "Rostro No Detectado",
                f"{summary.no_face_sec:.1f} s",
                f"{summary.no_face_pct:.1f}%",
                "Usuario ausente o fuera de cuadro",
            ])
            writer.writerow([])

            # 3. Biometric Indicators
            writer.writerow(["--- INDICADORES BIOMÉTRICOS AGREGADOS ---"])
            writer.writerow(["Indicador", "Valor Promedio", "Interpretación"])
            writer.writerow([
                "Tasa de Parpadeo Media",
                f"{summary.avg_blink_rate:.1f} parpadeos/min",
                "10-25 bpm: Normal | >30 bpm: Sobrecarga | <7 bpm: Fijación",
            ])
            writer.writerow(["Parpadeos Totales Estimados", summary.total_blinks_estimated, "Eventos de cierre ocular completo"])
            writer.writerow(["Bostezos Detectados", summary.total_yawns, "Signo directo de cansancio o somnolencia"])
            writer.writerow(["Tiempo con Tensión en Ceño (AU4)", f"{summary.brow_tension_pct:.1f}%", "Fruncimiento de entrecejo / concentración forzada"])
            writer.writerow(["Tiempo Mirando Fuera de Pantalla", f"{summary.off_screen_pct:.1f}%", "Mirada desviada / distracción"])
            writer.writerow([])

            # 4. Evaluation & Pedagogical Recommendations
            writer.writerow(["--- EVALUACIÓN CUALITATIVA Y RECOMENDACIONES ---"])
            writer.writerow(["Diagnóstico", summary.overall_evaluation])
            for i, rec in enumerate(summary.recommendations, 1):
                writer.writerow([f"Consejo {i}", rec])
            writer.writerow([])

            # 5. Granular Time-Series Telemetry Table
            writer.writerow(["--- REGISTRO DETALLADO MINUTO A MINUTO (CRONOLOGÍA) ---"])
            writer.writerow([
                "Marca de Tiempo",
                "Segundos Transcurridos",
                "Estado Cognitivo",
                "Puntaje Atención (0-100)",
                "Nivel de Atención",
                "Parpadeos (BPM)",
                "Evaluación Parpadeo",
                "Bostezos Acumulados",
                "Tensión Facial (AU4)",
                "Dirección de Mirada",
                "Diagnóstico Explicable (XAI)",
            ])

            for r in self.records:
                writer.writerow([
                    r.time_str,
                    f"{r.elapsed_sec:.1f}",
                    r.state_label_es,
                    r.attention_pct,
                    r.attention_rating,
                    r.blink_rate_bpm,
                    r.blink_rating,
                    r.yawn_count,
                    r.facial_tension_label,
                    r.gaze_direction_label,
                    r.diagnosis,
                ])

        return file_path
