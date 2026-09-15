"""Pedagogical Analytics Engine for Educators and Virtual Learning Designers.
Processes synchronized multi-student sessions (e.g. a pilot group of 15 students)
to generate temporal class heatmaps, detect pedagogical confusion/disengagement inflection points,
and deliver actionable instructional design recommendations.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


@dataclass
class ClassTemporalSlice:
    """Consolidated cognitive state distribution across all students at a given timestamp."""
    time_sec: float
    time_str: str
    focused_pct: float
    overload_pct: float
    boredom_pct: float
    active_students: int
    context_note: str = ""


@dataclass
class CriticalMilestone:
    """Pedagogical inflection point identified during the class timeline."""
    time_str: str
    time_sec: float
    event_name: str
    issue_type: str  # "Sobrecarga Cognitiva (Confusión)" | "Desinterés / Distracción"
    impact_pct: float
    narrative: str
    didactic_recommendation: str
    severity: str  # "ALTA" | "MEDIA" | "LEVE"


@dataclass
class ClassPedagogicalReport:
    """Comprehensive pedagogical analytics report for teachers."""
    class_title: str
    pilot_group_size: int
    duration_min: float
    duration_formatted: str
    avg_focus_pct: float
    avg_overload_pct: float
    avg_boredom_pct: float
    critical_milestones: List[CriticalMilestone] = field(default_factory=list)
    temporal_slices: List[ClassTemporalSlice] = field(default_factory=list)
    executive_pedagogical_summary: str = ""
    csv_export_path: str = ""


class PedagogicalAnalyticsEngine:
    """Analyzes cohort telemetry to enhance instructional materials and virtual lectures."""

    def __init__(self) -> None:
        pass

    def generate_pilot_group_session(
        self,
        class_title: str = "Clase Magistral: Fundamentos de Modelado Matemático",
        num_students: int = 15,
        duration_minutes: float = 40.0,
    ) -> ClassPedagogicalReport:
        """Generates a high-fidelity synthetic cohort dataset of 15 students interacting
        with a structured virtual class containing explicit pedagogical checkpoints:
        - Min 12:30: Complex Mathematical Formula Explanation -> 80% Cognitive Overload / Confusion.
        - Min 28:00: Extended Monologue / Heavy Theory -> 70% Boredom / Disengagement.
        """
        slices: List[ClassTemporalSlice] = []
        total_sec = int(duration_minutes * 60)
        step_sec = 30  # 30-second temporal resolution

        for sec in range(0, total_sec + step_sec, step_sec):
            mins = sec / 60.0
            time_fmt = f"{int(mins):02d}:{int(sec % 60):02d}"

            # 1. Baseline dynamics
            if mins <= 5.0:
                # Introduction phase: High focus
                base_foc = 82.0 + np.random.uniform(-3, 3)
                base_ovr = 10.0 + np.random.uniform(-2, 3)
                base_bor = 8.0 + np.random.uniform(-2, 2)
                note = "Introducción y objetivos de la sesión"
            elif 5.0 < mins <= 10.0:
                # Basic concepts
                base_foc = 76.0 + np.random.uniform(-3, 3)
                base_ovr = 16.0 + np.random.uniform(-2, 4)
                base_bor = 8.0 + np.random.uniform(-2, 2)
                note = "Exposición de conceptos previos"
            elif 10.0 < mins <= 16.0:
                # Critical Overload Event: Math Formula Explanation (Peak at 12:30)
                # Distance from 12.5 min
                dist = abs(mins - 12.5)
                # Bell curve centered at 12:30 reaching 80% overload
                spike = max(0.0, 1.0 - (dist / 2.5))
                base_ovr = 30.0 + spike * 50.0 + np.random.uniform(-2, 2)
                base_ovr = min(84.0, max(25.0, base_ovr))
                base_bor = 6.0 + np.random.uniform(-2, 2)
                base_foc = max(10.0, 100.0 - base_ovr - base_bor)
                note = "Explicación de fórmula matemática compleja" if dist < 1.0 else "Desarrollo algebraico"
            elif 16.0 < mins <= 23.0:
                # Guided practical exercise
                base_foc = 72.0 + np.random.uniform(-3, 4)
                base_ovr = 20.0 + np.random.uniform(-3, 3)
                base_bor = 8.0 + np.random.uniform(-2, 2)
                note = "Resolución de ejercicio práctico aplicado"
            elif 23.0 < mins <= 32.0:
                # Critical Boredom Event: Heavy Theory Monologue (Peak at 28:00)
                dist = abs(mins - 28.0)
                spike = max(0.0, 1.0 - (dist / 3.0))
                base_bor = 20.0 + spike * 50.0 + np.random.uniform(-2, 3)
                base_bor = min(73.0, max(18.0, base_bor))
                base_ovr = 12.0 + np.random.uniform(-2, 2)
                base_foc = max(15.0, 100.0 - base_bor - base_ovr)
                note = "Teoría complementaria sin interacción" if dist < 1.2 else "Lectura de diapositivas"
            else:
                # Final Q&A & Wrap-up
                base_foc = 75.0 + np.random.uniform(-3, 3)
                base_ovr = 12.0 + np.random.uniform(-2, 3)
                base_bor = 13.0 + np.random.uniform(-2, 2)
                note = "Preguntas de cierre y síntesis"

            # Normalize to sum to 100%
            total = base_foc + base_ovr + base_bor
            foc_pct = round((base_foc / total) * 100.0, 1)
            ovr_pct = round((base_ovr / total) * 100.0, 1)
            bor_pct = round((base_bor / total) * 100.0, 1)

            slices.append(
                ClassTemporalSlice(
                    time_sec=float(sec),
                    time_str=time_fmt,
                    focused_pct=foc_pct,
                    overload_pct=ovr_pct,
                    boredom_pct=bor_pct,
                    active_students=num_students,
                    context_note=note,
                )
            )

        return self._compile_pedagogical_report(
            class_title=class_title,
            num_students=num_students,
            duration_minutes=duration_minutes,
            slices=slices,
        )

    def _compile_pedagogical_report(
        self,
        class_title: str,
        num_students: int,
        duration_minutes: float,
        slices: List[ClassTemporalSlice],
    ) -> ClassPedagogicalReport:
        """Processes time slices to extract critical pedagogical milestones and teacher feedback."""
        avg_foc = round(float(np.mean([s.focused_pct for s in slices])), 1)
        avg_ovr = round(float(np.mean([s.overload_pct for s in slices])), 1)
        avg_bor = round(float(np.mean([s.boredom_pct for s in slices])), 1)

        mins_int = int(duration_minutes)
        secs_int = int((duration_minutes * 60) % 60)
        dur_fmt = f"{mins_int:02d} min {secs_int:02d} s"

        milestones: List[CriticalMilestone] = []

        # Find peak overload slice
        peak_ovr_slice = max(slices, key=lambda s: s.overload_pct)
        if peak_ovr_slice.overload_pct >= 55.0:
            milestones.append(
                CriticalMilestone(
                    time_str=peak_ovr_slice.time_str,
                    time_sec=peak_ovr_slice.time_sec,
                    event_name="Explicación de fórmula matemática / Concepto denso",
                    issue_type="Sobrecarga Cognitiva (Confusión)",
                    impact_pct=peak_ovr_slice.overload_pct,
                    narrative=(
                        f"En el minuto {peak_ovr_slice.time_str} (cuando se explicó la fórmula matemática), "
                        f"el {peak_ovr_slice.overload_pct:.0f}% de los estudiantes entró en sobrecarga cognitiva (confusión)."
                    ),
                    didactic_recommendation=(
                        "Añadir un ejemplo visual o analogía intuitiva antes de la fórmula. "
                        "Descomponer la ecuación en 3 pasos secuenciales con preguntas de verificación previa."
                    ),
                    severity="ALTA" if peak_ovr_slice.overload_pct >= 75.0 else "MEDIA",
                )
            )

        # Find peak boredom slice
        peak_bor_slice = max(slices, key=lambda s: s.boredom_pct)
        if peak_bor_slice.boredom_pct >= 50.0:
            milestones.append(
                CriticalMilestone(
                    time_str=peak_bor_slice.time_str,
                    time_sec=peak_bor_slice.time_sec,
                    event_name="Teoría continua / Monólogo expositivo",
                    issue_type="Desinterés / Distracción",
                    impact_pct=peak_bor_slice.boredom_pct,
                    narrative=(
                        f"En el minuto {peak_bor_slice.time_str}, el {peak_bor_slice.boredom_pct:.0f}% "
                        "del grupo de estudiantes cayó en desinterés o fatiga atencional."
                    ),
                    didactic_recommendation=(
                        "Interrumpir el monólogo expositivo en este minuto introduciendo un sondeo interactivo (quiz rápido) "
                        "o solicitando a un estudiante compartir su pantalla para resolver una duda."
                    ),
                    severity="ALTA" if peak_bor_slice.boredom_pct >= 65.0 else "MEDIA",
                )
            )

        # Build executive pedagogical summary narrative
        ms_narratives = " ".join([m.narrative for m in milestones])
        executive_summary = (
            f"Análisis pedagógico de la clase '{class_title}' con grupo piloto de {num_students} estudiantes. "
            f"El nivel de atención promedio fue del {avg_foc}%, con {avg_ovr}% de sobrecarga y {avg_bor}% de desinterés. "
            f"{ms_narratives} "
            "Recomendación general de diseño: Reestructurar el minuto 12 con andamiaje visual y dinamizar el minuto 28 con participación activa."
        )

        return ClassPedagogicalReport(
            class_title=class_title,
            pilot_group_size=num_students,
            duration_min=duration_minutes,
            duration_formatted=dur_fmt,
            avg_focus_pct=avg_foc,
            avg_overload_pct=avg_ovr,
            avg_boredom_pct=avg_bor,
            critical_milestones=milestones,
            temporal_slices=slices,
            executive_pedagogical_summary=executive_summary,
        )

    def export_report_to_csv(
        self,
        report: ClassPedagogicalReport,
        output_dir: str = "reportes_cognitrack",
        filename: Optional[str] = None,
    ) -> Path:
        """Exports full teacher analytics report and chronological class timeline to CSV (utf-8-sig)."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if not filename:
            safe_title = "".join(c if c.isalnum() else "_" for c in report.class_title)[:30]
            filename = f"analitica_docente_{safe_title}.csv"

        target_file = out_path / filename

        with open(target_file, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)

            # Executive Header Block
            writer.writerow(["# =============================================================================="])
            writer.writerow(["# COGNITRACK - INFORME DE ANALÍTICA Y MEJORA PEDAGÓGICA PARA DOCENTES"])
            writer.writerow(["# =============================================================================="])
            writer.writerow([f"# Título de la Clase / Material: {report.class_title}"])
            writer.writerow([f"# Tamaño del Grupo Piloto:       {report.pilot_group_size} estudiantes"])
            writer.writerow([f"# Duración Evaluada:             {report.duration_formatted} ({report.duration_min:.1f} minutos)"])
            writer.writerow(["# ------------------------------------------------------------------------------"])
            writer.writerow(["# PROMEDIOS GENERALES DE LA COHORTE"])
            writer.writerow([f"# Nivel de Concentración Promedio: {report.avg_focus_pct:.1f}%"])
            writer.writerow([f"# Nivel de Sobrecarga / Confusión: {report.avg_overload_pct:.1f}%"])
            writer.writerow([f"# Nivel de Desinterés / Fatiga:    {report.avg_boredom_pct:.1f}%"])
            writer.writerow(["# ------------------------------------------------------------------------------"])
            writer.writerow(["# HITOS CRÍTICOS IDENTIFICADOS EN LA CLASE:"])
            for m in report.critical_milestones:
                writer.writerow([f"# • [{m.time_str}] ({m.severity}) {m.narrative}"])
                writer.writerow([f"#   -> Sugerencia Didáctica: {m.didactic_recommendation}"])
            writer.writerow(["# ------------------------------------------------------------------------------"])
            writer.writerow([f"# SÍNTESIS PEDAGÓGICA: {report.executive_pedagogical_summary}"])
            writer.writerow(["# =============================================================================="])
            writer.writerow([])

            # Table Header
            writer.writerow([
                "Minuto_Clase",
                "Segundo_Absoluto",
                "Pct_Concentrados",
                "Pct_Sobrecarga_Confusion",
                "Pct_Desinteres_Fatiga",
                "Estudiantes_Activos",
                "Fase_Actividad_Pedagogica",
            ])

            # Rows
            for s in report.temporal_slices:
                writer.writerow([
                    s.time_str,
                    f"{s.time_sec:.0f}",
                    f"{s.focused_pct:.1f}%",
                    f"{s.overload_pct:.1f}%",
                    f"{s.boredom_pct:.1f}%",
                    s.active_students,
                    s.context_note,
                ])

        report.csv_export_path = str(target_file)
        return target_file
