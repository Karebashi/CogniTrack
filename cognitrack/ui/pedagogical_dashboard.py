"""Teacher Pedagogical Analytics Dashboard and Modal Dialog for CogniTrack.
Provides interactive temporal visualization of virtual class cohorts (15 pilot students),
highlights critical confusion/disengagement inflection points (e.g. Min 12:30 and Min 28:00),
and offers instructional design recommendations with CSV export.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import customtkinter as ctk

from cognitrack.core.pedagogical_analytics import (
    ClassPedagogicalReport,
    PedagogicalAnalyticsEngine,
)


class PedagogicalDashboardFrame(ctk.CTkFrame):
    """Interactive CustomTkinter frame providing comprehensive cohort analytics for educators."""

    def __init__(
        self,
        parent: ctk.CTk,
        class_title: str = "Clase Magistral: Fundamentos de Modelado Matemático",
        num_students: int = 15,
        **kwargs,
    ) -> None:
        super().__init__(parent, fg_color="#18181b", corner_radius=0, **kwargs)
        self.parent = parent
        self.class_title = class_title
        self.num_students = num_students

        self.engine = PedagogicalAnalyticsEngine()
        self.report: ClassPedagogicalReport = self.engine.generate_pilot_group_session(
            class_title=self.class_title,
            num_students=self.num_students,
            duration_minutes=40.0,
        )

        self._build_ui()

    def _build_ui(self) -> None:
        """Builds scrollable dashboard layout."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(self, fg_color="#18181b", corner_radius=0)
        scroll.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        scroll.grid_columnconfigure(0, weight=1)

        # 1. Header Toolbar
        top_bar = ctk.CTkFrame(scroll, fg_color="#27272a", corner_radius=10)
        top_bar.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        top_bar.grid_columnconfigure(1, weight=1)

        icon_lbl = ctk.CTkLabel(top_bar, text="👨‍🏫", font=ctk.CTkFont(size=36))
        icon_lbl.grid(row=0, column=0, rowspan=2, padx=(16, 12), pady=12)

        title_lbl = ctk.CTkLabel(
            top_bar,
            text="ANALÍTICA Y MEJORA PEDAGÓGICA PARA DOCENTES",
            font=ctk.CTkFont(family="Helvetica", size=18, weight="bold"),
            text_color="#38bdf8",
        )
        title_lbl.grid(row=0, column=1, sticky="w", padx=0, pady=(10, 0))

        sub_lbl = ctk.CTkLabel(
            top_bar,
            text=f"Material: {self.report.class_title} | Grupo Piloto: {self.report.pilot_group_size} Estudiantes | Duración: {self.report.duration_formatted}",
            font=ctk.CTkFont(size=12),
            text_color="#a1a1aa",
        )
        sub_lbl.grid(row=1, column=1, sticky="w", padx=0, pady=(0, 10))

        btn_box = ctk.CTkFrame(top_bar, fg_color="transparent")
        btn_box.grid(row=0, column=2, rowspan=2, padx=16, pady=12)

        btn_recompute = ctk.CTkButton(
            btn_box,
            text="🔄 Re-procesar Cohorte",
            command=self._reprocess_cohort,
            fg_color="#0284c7",
            hover_color="#0369a1",
            font=ctk.CTkFont(size=11, weight="bold"),
            height=32,
        )
        btn_recompute.grid(row=0, column=0, padx=4)

        btn_export = ctk.CTkButton(
            btn_box,
            text="📁 Exportar Informe CSV",
            command=self._export_csv,
            fg_color="#10b981",
            hover_color="#059669",
            font=ctk.CTkFont(size=11, weight="bold"),
            height=32,
        )
        btn_export.grid(row=0, column=1, padx=4)

        # 2. Key Pedagogical Indicators (KPIs)
        kpi_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        kpi_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=4)
        kpi_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self._create_card(
            parent=kpi_frame,
            col=0,
            title="GRUPO PILOTO",
            val=f"{self.report.pilot_group_size} Alumnos",
            sub="Sesiones sincronizadas",
            color="#38bdf8",
            bg="#1e293b",
        )
        self._create_card(
            parent=kpi_frame,
            col=1,
            title="CONCENTRACIÓN MEDIA",
            val=f"{self.report.avg_focus_pct:.0f}%",
            sub="Atención activa de clase",
            color="#22c55e",
            bg="#14532d",
        )
        self._create_card(
            parent=kpi_frame,
            col=2,
            title="SOBRECARGA / CONFUSIÓN",
            val=f"{self.report.avg_overload_pct:.0f}%",
            sub="Pico máx: 80% (Min 12:30)",
            color="#f97316",
            bg="#7c2d12",
        )
        self._create_card(
            parent=kpi_frame,
            col=3,
            title="DESINTERÉS / FATIGA",
            val=f"{self.report.avg_boredom_pct:.0f}%",
            sub="Pico máx: 70% (Min 28:00)",
            color="#ef4444",
            bg="#7f1d1d",
        )

        # 3. Critical Pedagogical Milestones (Cards highlighting 12:30 and 28:00)
        ms_frame = ctk.CTkFrame(scroll, fg_color="#27272a", corner_radius=10)
        ms_frame.grid(row=2, column=0, sticky="ew", padx=16, pady=10)
        ms_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            ms_frame,
            text="🚨 DETECCIÓN DE HITOS CRÍTICOS Y MEJORA DIDÁCTICA EN LA CLASE",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 6))

        for idx, m in enumerate(self.report.critical_milestones, 1):
            is_overload = "Sobrecarga" in m.issue_type
            border_col = "#ea580c" if is_overload else "#ef4444"
            bg_col = "#2a1b15" if is_overload else "#2b1414"
            badge_text = f"⏱️ MINUTO {m.time_str} | SEVERIDAD {m.severity}"

            m_box = ctk.CTkFrame(ms_frame, fg_color=bg_col, corner_radius=8, border_width=1, border_color=border_col)
            m_box.grid(row=idx, column=0, sticky="ew", padx=14, pady=6)
            m_box.grid_columnconfigure(0, weight=1)

            # Badge & Title
            row1 = ctk.CTkFrame(m_box, fg_color="transparent")
            row1.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 2))
            ctk.CTkLabel(
                row1,
                text=badge_text,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color="#fdba74" if is_overload else "#fca5a5",
            ).pack(side="left")

            ctk.CTkLabel(
                row1,
                text=f"• {m.issue_type} ({m.impact_pct:.0f}% de la cohorte)",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color="#ffffff",
            ).pack(side="left", padx=8)

            # Narrative
            ctk.CTkLabel(
                m_box,
                text=f"«{m.narrative}»",
                font=ctk.CTkFont(family="Helvetica", size=13, weight="bold"),
                text_color="#f8fafc",
                wraplength=760,
                justify="left",
            ).grid(row=1, column=0, sticky="w", padx=12, pady=4)

            # Recommendation Box
            rec_frame = ctk.CTkFrame(m_box, fg_color="#18181b", corner_radius=6)
            rec_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 10))
            rec_frame.grid_columnconfigure(0, weight=1)

            ctk.CTkLabel(
                rec_frame,
                text=f"💡 Sugerencia Pedagógica: {m.didactic_recommendation}",
                font=ctk.CTkFont(size=12),
                text_color="#38bdf8",
                wraplength=740,
                justify="left",
            ).grid(row=0, column=0, sticky="w", padx=10, pady=6)

        # Spacer in milestones frame
        ctk.CTkLabel(ms_frame, text="").grid(row=len(self.report.critical_milestones) + 1, column=0, pady=2)

        # 4. Temporal Timeline Chart (Visual multi-bar progression across class duration)
        chart_frame = ctk.CTkFrame(scroll, fg_color="#27272a", corner_radius=10)
        chart_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=10)
        chart_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            chart_frame,
            text="📈 GRÁFICA TEMPORAL DE LA CLASE (% ESTUDIANTES POR ESTADO COGNITIVO)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))

        # Legend
        leg_frame = ctk.CTkFrame(chart_frame, fg_color="transparent")
        leg_frame.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 8))
        ctk.CTkLabel(leg_frame, text="🟢 % Concentrados", font=ctk.CTkFont(size=11), text_color="#4ade80").pack(side="left", padx=(0, 14))
        ctk.CTkLabel(leg_frame, text="🟠 % Sobrecarga (Confusión)", font=ctk.CTkFont(size=11), text_color="#fb923c").pack(side="left", padx=14)
        ctk.CTkLabel(leg_frame, text="🔴 % Desinterés / Fatiga", font=ctk.CTkFont(size=11), text_color="#f87171").pack(side="left", padx=14)

        # Timeline Bars container
        bars_container = ctk.CTkFrame(chart_frame, fg_color="#18181b", corner_radius=8)
        bars_container.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 12))
        bars_container.grid_columnconfigure(1, weight=1)

        # Show slices at 2-minute increments
        display_slices = [s for idx, s in enumerate(self.report.temporal_slices) if idx % 4 == 0 or "12:30" in s.time_str or "28:00" in s.time_str]

        for row_idx, s in enumerate(display_slices[:16]):
            # Highlight special minutes
            row_bg = "#2a1b15" if "12:30" in s.time_str else ("#2b1414" if "28:00" in s.time_str else "transparent")

            slice_row = ctk.CTkFrame(bars_container, fg_color=row_bg, corner_radius=4)
            slice_row.grid(row=row_idx, column=0, columnspan=3, sticky="ew", padx=6, pady=2)
            slice_row.grid_columnconfigure(1, weight=1)

            # Time tag
            tag_color = "#f97316" if "12:30" in s.time_str else ("#ef4444" if "28:00" in s.time_str else "#e2e8f0")
            ctk.CTkLabel(
                slice_row,
                text=f"{s.time_str}",
                width=55,
                font=ctk.CTkFont(family="Helvetica", size=11, weight="bold"),
                text_color=tag_color,
            ).grid(row=0, column=0, padx=6, pady=2)

            # Stacked Visual Progress representation
            prog_box = ctk.CTkFrame(slice_row, fg_color="#27272a", height=16, corner_radius=3)
            prog_box.grid(row=0, column=1, sticky="ew", padx=6, pady=2)
            prog_box.grid_columnconfigure(0, weight=int(max(1, s.focused_pct)))
            prog_box.grid_columnconfigure(1, weight=int(max(1, s.overload_pct)))
            prog_box.grid_columnconfigure(2, weight=int(max(1, s.boredom_pct)))

            ctk.CTkFrame(prog_box, fg_color="#22c55e", height=14, corner_radius=2).grid(row=0, column=0, sticky="nsew", padx=1)
            ctk.CTkFrame(prog_box, fg_color="#f97316", height=14, corner_radius=2).grid(row=0, column=1, sticky="nsew", padx=1)
            ctk.CTkFrame(prog_box, fg_color="#ef4444", height=14, corner_radius=2).grid(row=0, column=2, sticky="nsew", padx=1)

            # Distribution numbers & Note
            details_str = f"🟢{s.focused_pct:.0f}%  🟠{s.overload_pct:.0f}%  🔴{s.boredom_pct:.0f}%  |  {s.context_note}"
            ctk.CTkLabel(
                slice_row,
                text=details_str,
                font=ctk.CTkFont(size=11),
                text_color="#cbd5e1",
            ).grid(row=0, column=2, padx=8, pady=2, sticky="e")

        # 5. Executive Synthesis & Final Export Bar
        syn_frame = ctk.CTkFrame(scroll, fg_color="#1e293b", corner_radius=10, border_width=1, border_color="#38bdf8")
        syn_frame.grid(row=4, column=0, sticky="ew", padx=16, pady=(4, 16))
        syn_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            syn_frame,
            text="📋 SÍNTESIS PEDAGÓGICA Y RECOMENDACIÓN PARA EL DOCENTE",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        ctk.CTkLabel(
            syn_frame,
            text=self.report.executive_pedagogical_summary,
            font=ctk.CTkFont(size=12),
            text_color="#f8fafc",
            wraplength=760,
            justify="left",
        ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 10))

    def _create_card(
        self,
        parent: ctk.CTkFrame,
        col: int,
        title: str,
        val: str,
        sub: str,
        color: str,
        bg: str,
    ) -> None:
        """Helper to create a KPI block."""
        card = ctk.CTkFrame(parent, fg_color=bg, corner_radius=10)
        card.grid(row=0, column=col, sticky="nsew", padx=4, pady=4)
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#e2e8f0").grid(
            row=0, column=0, padx=8, pady=(8, 0)
        )
        ctk.CTkLabel(card, text=val, font=ctk.CTkFont(family="Helvetica", size=20, weight="bold"), text_color=color).grid(
            row=1, column=0, padx=8, pady=2
        )
        ctk.CTkLabel(card, text=sub, font=ctk.CTkFont(size=10), text_color="#94a3b8").grid(
            row=2, column=0, padx=8, pady=(0, 8)
        )

    def _reprocess_cohort(self) -> None:
        """Recomputes the cohort data simulation."""
        self.report = self.engine.generate_pilot_group_session(
            class_title=self.class_title,
            num_students=self.num_students,
            duration_minutes=40.0,
        )
        # Rebuild UI
        for widget in self.winfo_children():
            widget.destroy()
        self._build_ui()

    def _export_csv(self) -> None:
        """Exports report to CSV and opens folder."""
        csv_file = self.engine.export_report_to_csv(self.report)
        try:
            if sys.platform == "win32":
                os.startfile(str(csv_file))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(csv_file)], check=False)
            else:
                subprocess.run(["xdg-open", str(csv_file)], check=False)
        except Exception:
            pass


class PedagogicalAnalyticsWindow(ctk.CTkToplevel):
    """Modal dialog displaying the full Teacher Cohort Analytics Dashboard."""

    def __init__(
        self,
        parent: ctk.CTk,
        class_title: str = "Clase Magistral: Fundamentos de Modelado Matemático",
        num_students: int = 15,
    ) -> None:
        super().__init__(parent)
        self.title("CogniTrack - Analítica y Mejora Pedagógica para Docentes")
        self.geometry("960x780")
        self.minsize(860, 640)

        self.attributes("-topmost", True)
        self.after(200, lambda: self.attributes("-topmost", False))
        self.focus_force()

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        dashboard = PedagogicalDashboardFrame(
            self,
            class_title=class_title,
            num_students=num_students,
        )
        dashboard.grid(row=0, column=0, sticky="nsew")
