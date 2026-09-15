"""Interactive Session Summary Dialog for CogniTrack.
Displays comprehensive tracking results, time breakdown, attention index,
biometrics, and longitudinal analytics narrative for personal study assistance.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import customtkinter as ctk

from cognitrack.core.longitudinal_analytics import (
    LongitudinalAnalyticsEngine,
    LongitudinalStudyReport,
)
from cognitrack.core.session_manager import SessionRecord, SessionSummary


class SessionSummaryWindow(ctk.CTkToplevel):
    """Modal dialog displaying final tracking state and longitudinal study assistant analysis."""

    def __init__(
        self,
        parent: ctk.CTk,
        summary: SessionSummary,
        records: Optional[List[SessionRecord]] = None,
        longitudinal_report: Optional[LongitudinalStudyReport] = None,
    ) -> None:
        super().__init__(parent)
        self.summary = summary
        self.parent = parent
        self.records = records or []

        # Generate or assign longitudinal report
        if longitudinal_report is not None:
            self.longitudinal_report = longitudinal_report
        else:
            engine = LongitudinalAnalyticsEngine()
            self.longitudinal_report = engine.analyze_session(
                records=self.records,
                total_duration_sec=self.summary.total_duration_sec,
                session_summary=self.summary,
            )

        self.title("CogniTrack - Asistente Personal de Estudio y Resumen Analítico")
        self.geometry("820x720")
        self.minsize(740, 620)

        # Make dialog float on top of main window
        self.attributes("-topmost", True)
        self.after(200, lambda: self.attributes("-topmost", False))
        self.focus_force()

        self._build_ui()

    def _build_ui(self) -> None:
        """Constructs modern dark-mode review dashboard."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Main scrollable container
        container = ctk.CTkScrollableFrame(self, fg_color="#18181b", corner_radius=0)
        container.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        container.grid_columnconfigure(0, weight=1)

        # 1. Header Banner
        header = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        header.grid_columnconfigure(1, weight=1)

        icon_lbl = ctk.CTkLabel(header, text="🎓", font=ctk.CTkFont(size=36))
        icon_lbl.grid(row=0, column=0, rowspan=2, padx=(16, 12), pady=12)

        title_lbl = ctk.CTkLabel(
            header,
            text="ASISTENTE PERSONAL DE ESTUDIO - REPORTE ANALÍTICO",
            font=ctk.CTkFont(family="Helvetica", size=17, weight="bold"),
            text_color="#38bdf8",
        )
        title_lbl.grid(row=0, column=1, sticky="w", padx=0, pady=(10, 0))

        info_text = (
            f"Duración Monitoreada: {self.summary.duration_formatted}  |  "
            f"Registros: {self.summary.total_records} muestras  |  "
            f"{self.summary.end_time_str}"
        )
        subtitle_lbl = ctk.CTkLabel(
            header,
            text=info_text,
            font=ctk.CTkFont(size=12),
            text_color="#a1a1aa",
        )
        subtitle_lbl.grid(row=1, column=1, sticky="w", padx=0, pady=(0, 10))

        # 2. Main KPI Grid (4 Cards)
        kpi_frame = ctk.CTkFrame(container, fg_color="transparent")
        kpi_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=4)
        kpi_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        # Card 1: Concentrado
        self._create_metric_card(
            parent=kpi_frame,
            col=0,
            title="CONCENTRADO",
            value=f"{self.summary.focused_pct:.0f}%",
            subtext=f"{self.summary.focused_sec:.0f} segs",
            accent_color="#22c55e",
            bg_color="#14532d",
        )

        # Card 2: Sobrecarga
        self._create_metric_card(
            parent=kpi_frame,
            col=1,
            title="SOBRECARGA",
            value=f"{self.summary.overload_pct:.0f}%",
            subtext=f"{self.summary.overload_sec:.0f} segs",
            accent_color="#f97316",
            bg_color="#7c2d12",
        )

        # Card 3: Desinterés / Fatiga
        self._create_metric_card(
            parent=kpi_frame,
            col=2,
            title="FATIGA / DESINTERÉS",
            value=f"{self.summary.boredom_pct:.0f}%",
            subtext=f"{self.summary.boredom_sec:.0f} segs",
            accent_color="#ef4444",
            bg_color="#7f1d1d",
        )

        # Card 4: Índice Global de Atención
        att_color = "#22c55e" if self.summary.avg_attention_score >= 75 else (
            "#f59e0b" if self.summary.avg_attention_score >= 50 else "#ef4444"
        )
        self._create_metric_card(
            parent=kpi_frame,
            col=3,
            title="ÍNDICE DE ATENCIÓN",
            value=f"{self.summary.avg_attention_score:.0f}%",
            subtext=f"Estado: {self.summary.dominant_state}",
            accent_color=att_color,
            bg_color="#1e293b",
        )

        # 3. Longitudinal Chronological Narrative Box (Student Assistant Insights)
        long_box = ctk.CTkFrame(container, fg_color="#1e293b", corner_radius=10, border_width=1, border_color="#38bdf8")
        long_box.grid(row=2, column=0, sticky="ew", padx=16, pady=8)
        long_box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            long_box,
            text="🧠 DIAGNÓSTICO CRONOLÓGICO DEL ASISTENTE DE ESTUDIO",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        narrative_card = ctk.CTkFrame(long_box, fg_color="#0f172a", corner_radius=8)
        narrative_card.grid(row=1, column=0, sticky="ew", padx=14, pady=6)
        narrative_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            narrative_card,
            text=f"«{self.longitudinal_report.narrative_summary}»",
            font=ctk.CTkFont(family="Helvetica", size=13, weight="bold"),
            text_color="#f8fafc",
            wraplength=740,
            justify="left",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=12)

        # 4. Timeline Progression Segments (if available)
        if self.longitudinal_report.timeline_segments:
            seg_frame = ctk.CTkFrame(long_box, fg_color="transparent")
            seg_frame.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 10))
            seg_frame.grid_columnconfigure(tuple(range(len(self.longitudinal_report.timeline_segments))), weight=1)

            for s_idx, seg in enumerate(self.longitudinal_report.timeline_segments[:6]):
                col_box = ctk.CTkFrame(seg_frame, fg_color="#1e1e24", corner_radius=6)
                col_box.grid(row=0, column=s_idx, sticky="nsew", padx=3, pady=2)
                col_box.grid_columnconfigure(0, weight=1)

                ctk.CTkLabel(col_box, text=seg.label, font=ctk.CTkFont(size=10, weight="bold"), text_color="#94a3b8").grid(row=0, column=0, pady=(4, 0))
                ctk.CTkLabel(col_box, text=f"{seg.avg_attention:.0f}%", font=ctk.CTkFont(size=13, weight="bold"), text_color="#38bdf8").grid(row=1, column=0)
                ctk.CTkLabel(col_box, text=f"PERCLOS: {seg.avg_perclos_pct:.0f}%", font=ctk.CTkFont(size=9), text_color="#cbd5e1").grid(row=2, column=0, pady=(0, 4))

        # 5. Distribution Bars Panel
        dist_frame = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        dist_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=8)
        dist_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            dist_frame,
            text="DISTRIBUCIÓN GLOBAL DEL TIEMPO EN SESIÓN",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#cbd5e1",
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=14, pady=(10, 6))

        # Focused row
        ctk.CTkLabel(dist_frame, text="🟢 Concentrado / Enfocado:", font=ctk.CTkFont(size=12)).grid(row=1, column=0, sticky="w", padx=14, pady=3)
        p_foc = ctk.CTkProgressBar(dist_frame, progress_color="#22c55e", fg_color="#3f3f46")
        p_foc.grid(row=1, column=1, sticky="ew", padx=8, pady=3)
        p_foc.set(self.summary.focused_pct / 100.0)
        ctk.CTkLabel(dist_frame, text=f"{self.summary.focused_pct:.1f}%", width=55, font=ctk.CTkFont(size=12, weight="bold")).grid(row=1, column=2, padx=10, pady=3)

        # Overload row
        ctk.CTkLabel(dist_frame, text="🟠 Sobrecarga Cognitiva (Confusión/Estrés):", font=ctk.CTkFont(size=12)).grid(row=2, column=0, sticky="w", padx=14, pady=3)
        p_ovr = ctk.CTkProgressBar(dist_frame, progress_color="#f97316", fg_color="#3f3f46")
        p_ovr.grid(row=2, column=1, sticky="ew", padx=8, pady=3)
        p_ovr.set(self.summary.overload_pct / 100.0)
        ctk.CTkLabel(dist_frame, text=f"{self.summary.overload_pct:.1f}%", width=55, font=ctk.CTkFont(size=12, weight="bold")).grid(row=2, column=2, padx=10, pady=3)

        # Boredom row
        ctk.CTkLabel(dist_frame, text="🔴 Desinterés / Fatiga / Distracción:", font=ctk.CTkFont(size=12)).grid(row=3, column=0, sticky="w", padx=14, pady=3)
        p_bor = ctk.CTkProgressBar(dist_frame, progress_color="#ef4444", fg_color="#3f3f46")
        p_bor.grid(row=3, column=1, sticky="ew", padx=8, pady=3)
        p_bor.set(self.summary.boredom_pct / 100.0)
        ctk.CTkLabel(dist_frame, text=f"{self.summary.boredom_pct:.1f}%", width=55, font=ctk.CTkFont(size=12, weight="bold")).grid(row=3, column=2, padx=10, pady=(3, 10))

        # 6. Biometrics and Ergonomics summary
        bio_frame = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        bio_frame.grid(row=4, column=0, sticky="ew", padx=16, pady=8)
        bio_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(
            bio_frame,
            text="BIOMETRÍA OCULAR Y POSTURAL",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#cbd5e1",
        ).grid(row=0, column=0, columnspan=4, sticky="w", padx=14, pady=(10, 6))

        self._create_bio_stat(bio_frame, 0, "👁️ Parpadeo Medio", f"{self.summary.avg_blink_rate:.1f} bpm", f"Total: ~{self.summary.total_blinks_estimated}")
        self._create_bio_stat(bio_frame, 1, "🥱 Bostezos", f"{self.summary.total_yawns}", "Detectados")
        self._create_bio_stat(bio_frame, 2, "⚡ Tensión Ceño (AU4)", f"{self.summary.brow_tension_pct:.0f}%", "del tiempo")
        self._create_bio_stat(bio_frame, 3, "👀 Mirada Desviada", f"{self.summary.off_screen_pct:.0f}%", "del tiempo")

        # 7. Recommendations list
        diag_frame = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        diag_frame.grid(row=5, column=0, sticky="ew", padx=16, pady=8)
        diag_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            diag_frame,
            text="💡 RECOMENDACIONES DE ESTUDIO Y ERGONOMÍA",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#facc15",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        for idx, rec in enumerate(self.summary.recommendations, 1):
            rec_lbl = ctk.CTkLabel(
                diag_frame,
                text=f"• {rec}",
                font=ctk.CTkFont(size=11),
                text_color="#e2e8f0",
                wraplength=740,
                justify="left",
            )
            rec_lbl.grid(row=idx, column=0, sticky="w", padx=16, pady=2)

        ctk.CTkLabel(diag_frame, text="").grid(row=len(self.summary.recommendations) + 1, column=0, pady=2)

        # 8. CSV Export Bar
        csv_bar = ctk.CTkFrame(container, fg_color="#182738", corner_radius=8)
        csv_bar.grid(row=6, column=0, sticky="ew", padx=16, pady=8)
        csv_bar.grid_columnconfigure(0, weight=1)

        csv_file_name = Path(self.summary.csv_export_path).name if self.summary.csv_export_path else "reporte_cognitrack.csv"
        ctk.CTkLabel(
            csv_bar,
            text=f"📁 Reporte CSV exportado: {csv_file_name}",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=6)

        # 9. Action Toolbar (Buttons)
        btn_bar = ctk.CTkFrame(container, fg_color="transparent")
        btn_bar.grid(row=7, column=0, sticky="ew", padx=16, pady=(8, 16))
        btn_bar.grid_columnconfigure((0, 1, 2, 3), weight=1)

        btn_open_csv = ctk.CTkButton(
            btn_bar,
            text="📄 Abrir CSV",
            command=self._open_csv_file,
            fg_color="#0284c7",
            hover_color="#0369a1",
            font=ctk.CTkFont(weight="bold"),
            height=36,
        )
        btn_open_csv.grid(row=0, column=0, padx=5, pady=4, sticky="ew")

        btn_open_folder = ctk.CTkButton(
            btn_bar,
            text="📁 Abrir Carpeta",
            command=self._open_report_folder,
            fg_color="#475569",
            hover_color="#334155",
            font=ctk.CTkFont(weight="bold"),
            height=36,
        )
        btn_open_folder.grid(row=0, column=1, padx=5, pady=4, sticky="ew")

        self.btn_copy = ctk.CTkButton(
            btn_bar,
            text="📋 Copiar Resumen",
            command=self._copy_summary_to_clipboard,
            fg_color="#475569",
            hover_color="#334155",
            font=ctk.CTkFont(weight="bold"),
            height=36,
        )
        self.btn_copy.grid(row=0, column=2, padx=5, pady=4, sticky="ew")

        btn_close = ctk.CTkButton(
            btn_bar,
            text="✓ Cerrar",
            command=self.destroy,
            fg_color="#10b981",
            hover_color="#059669",
            font=ctk.CTkFont(weight="bold"),
            height=36,
        )
        btn_close.grid(row=0, column=3, padx=5, pady=4, sticky="ew")

    def _create_metric_card(
        self,
        parent: ctk.CTkFrame,
        col: int,
        title: str,
        value: str,
        subtext: str,
        accent_color: str,
        bg_color: str,
    ) -> None:
        """Helper to create a stylized dashboard KPI card."""
        card = ctk.CTkFrame(parent, fg_color=bg_color, corner_radius=10)
        card.grid(row=0, column=col, sticky="nsew", padx=4, pady=4)
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#e2e8f0",
        ).grid(row=0, column=0, padx=8, pady=(8, 0))

        ctk.CTkLabel(
            card,
            text=value,
            font=ctk.CTkFont(family="Helvetica", size=22, weight="bold"),
            text_color=accent_color,
        ).grid(row=1, column=0, padx=8, pady=2)

        ctk.CTkLabel(
            card,
            text=subtext,
            font=ctk.CTkFont(size=10),
            text_color="#94a3b8",
        ).grid(row=2, column=0, padx=8, pady=(0, 8))

    def _create_bio_stat(
        self,
        parent: ctk.CTkFrame,
        col: int,
        title: str,
        val: str,
        sub: str,
    ) -> None:
        """Helper to create small biometrics column in grid."""
        cell = ctk.CTkFrame(parent, fg_color="#1e1e24", corner_radius=6)
        cell.grid(row=1, column=col, sticky="nsew", padx=6, pady=(0, 10))
        cell.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(cell, text=title, font=ctk.CTkFont(size=11), text_color="#a1a1aa").grid(row=0, column=0, padx=4, pady=(6, 0))
        ctk.CTkLabel(cell, text=val, font=ctk.CTkFont(size=15, weight="bold"), text_color="#f8fafc").grid(row=1, column=0, padx=4, pady=1)
        ctk.CTkLabel(cell, text=sub, font=ctk.CTkFont(size=10), text_color="#64748b").grid(row=2, column=0, padx=4, pady=(0, 6))

    def _open_csv_file(self) -> None:
        """Opens the exported CSV file in the default system viewer."""
        if self.summary.csv_export_path and os.path.exists(self.summary.csv_export_path):
            try:
                if sys.platform == "win32":
                    os.startfile(self.summary.csv_export_path)
                elif sys.platform == "darwin":
                    subprocess.run(["open", self.summary.csv_export_path], check=False)
                else:
                    subprocess.run(["xdg-open", self.summary.csv_export_path], check=False)
            except Exception as e:
                print(f"[ERROR] Could not open CSV file: {e}", file=sys.stderr)

    def _open_report_folder(self) -> None:
        """Opens the report folder in Windows Explorer."""
        folder = Path(self.summary.csv_export_path).parent if self.summary.csv_export_path else Path("reportes_cognitrack")
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(folder))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(folder)], check=False)
            else:
                subprocess.run(["xdg-open", str(folder)], check=False)
        except Exception as e:
            print(f"[ERROR] Could not open reports folder: {e}", file=sys.stderr)

    def _copy_summary_to_clipboard(self) -> None:
        """Copies plain-text executive summary with narrative to OS clipboard."""
        lines = [
            "=" * 60,
            "COGNITRACK - ASISTENTE PERSONAL DE ESTUDIO",
            "=" * 60,
            f"Duración: {self.summary.duration_formatted} ({self.summary.start_time_str} - {self.summary.end_time_str})",
            f"Índice de Atención Promedio: {self.summary.avg_attention_score:.1f}%",
            f"Estado Predominante: {self.summary.dominant_state}",
            "",
            "DIAGNÓSTICO CRONOLÓGICO DEL ASISTENTE:",
            f"«{self.longitudinal_report.narrative_summary}»",
            "",
            "DISTRIBUCIÓN DEL TIEMPO:",
            f"  • Concentrado: {self.summary.focused_pct:.1f}% ({self.summary.focused_sec:.0f}s)",
            f"  • Sobrecarga: {self.summary.overload_pct:.1f}% ({self.summary.overload_sec:.0f}s)",
            f"  • Fatiga/Desinterés: {self.summary.boredom_pct:.1f}% ({self.summary.boredom_sec:.0f}s)",
            "=" * 60,
        ]
        text = "\n".join(lines)
        self.clipboard_clear()
        self.clipboard_append(text)

        self.btn_copy.configure(text="✅ ¡Copiado!", fg_color="#10b981")
        self.after(2000, lambda: self.btn_copy.configure(text="📋 Copiar Resumen", fg_color="#475569"))
