"""CogniReactivation: Proactive Disengagement and Fatigue Alert Dialog for CogniTrack.
Triggered when prolonged disinterest, distracted gaze, yawning, or drooping eyes
are detected for over 90 seconds. Delivers motivational and physical reactivation guidance.
"""

import time
from typing import Callable, List, Optional
import customtkinter as ctk


class CogniReactivationDialog(ctk.CTkToplevel):
    """Interactive modal dialog prompting student reactivation upon prolonged disinterest."""

    def __init__(
        self,
        parent: ctk.CTk,
        duration_sec: float = 90.0,
        triggers: Optional[List[str]] = None,
        on_resume_callback: Optional[Callable[[], None]] = None,
        on_take_break_callback: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.parent = parent
        self.duration_sec = duration_sec
        self.triggers = triggers or ["Signos de desinterés o fatiga sostenida."]
        self.on_resume_callback = on_resume_callback
        self.on_take_break_callback = on_take_break_callback

        self.title("CogniTrack - Alerta de Desinterés y Reactivación Atencional")
        self.geometry("720x600")
        self.minsize(660, 520)

        # Make modal and float on top
        self.attributes("-topmost", True)
        self.focus_force()

        # Timer state
        self.break_time_remaining = 0.0
        self.is_break_running = False

        self._build_ui()

    def _build_ui(self) -> None:
        """Constructs modern energy-boosting dialog."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        container = ctk.CTkScrollableFrame(self, fg_color="#18181b", corner_radius=0)
        container.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        container.grid_columnconfigure(0, weight=1)

        # 1. Header Banner
        header = ctk.CTkFrame(container, fg_color="#7f1d1d", corner_radius=10, border_width=1, border_color="#ef4444")
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        header.grid_columnconfigure(1, weight=1)

        icon_lbl = ctk.CTkLabel(header, text="🥱", font=ctk.CTkFont(size=36))
        icon_lbl.grid(row=0, column=0, rowspan=2, padx=(16, 12), pady=12)

        title_lbl = ctk.CTkLabel(
            header,
            text="¡ALERTA DE DESINTERÉS Y FATIGA PROLONGADA!",
            font=ctk.CTkFont(family="Helvetica", size=17, weight="bold"),
            text_color="#fca5a5",
        )
        title_lbl.grid(row=0, column=1, sticky="w", padx=0, pady=(10, 0))

        mins_str = f"{int(self.duration_sec // 60)} min {int(self.duration_sec % 60)} s"
        sub_text = (
            f"El sistema ha identificado más de {mins_str} con signos continuos de distracción, "
            "mirada fuera de pantalla o somnolencia atencional."
        )
        sub_lbl = ctk.CTkLabel(
            header,
            text=sub_text,
            font=ctk.CTkFont(size=12),
            text_color="#fee2e2",
            wraplength=520,
            justify="left",
        )
        sub_lbl.grid(row=1, column=1, sticky="w", padx=0, pady=(0, 10))

        # 2. Reactivation Guide Cards
        tips_card = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        tips_card.grid(row=1, column=0, sticky="ew", padx=16, pady=6)
        tips_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            tips_card,
            text="⚡ TÉCNICAS DE REACTIVACIÓN INMEDIATA:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#facc15",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 6))

        reactivation_tips = [
            ("🚶 Estiramiento Físico Rápido", "Ponte de pie, estira los brazos hacia arriba y rota suavemente los hombros para reactivar la circulación."),
            ("💧 Hidratación y Oxigenación", "Toma un vaso de agua fresca y realiza 3 respiraciones profundas para oxigenar tu cerebro."),
            ("📝 Cambio a Metodología Activa", "Evita la lectura pasiva: toma notas a mano, dibuja un diagrama o resuelve un ejercicio de autoevaluación."),
            ("💡 Iluminación y Ergonomía", "Verifica que la habitación esté bien iluminada y ajusta la altura de tu pantalla para evitar encorvarte."),
        ]

        for idx, (title, desc) in enumerate(reactivation_tips, 1):
            row_frame = ctk.CTkFrame(tips_card, fg_color="#1e1e24", corner_radius=6)
            row_frame.grid(row=idx, column=0, sticky="ew", padx=14, pady=3)
            row_frame.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(row_frame, text=title, font=ctk.CTkFont(size=12, weight="bold"), text_color="#f8fafc").grid(
                row=0, column=0, padx=10, pady=(6, 2), sticky="w"
            )
            ctk.CTkLabel(
                row_frame,
                text=desc,
                font=ctk.CTkFont(size=11),
                text_color="#94a3b8",
                wraplength=600,
                justify="left",
            ).grid(row=1, column=0, padx=10, pady=(0, 6), sticky="w")

        ctk.CTkLabel(tips_card, text="").grid(row=len(reactivation_tips) + 1, column=0, pady=2)

        # 3. Micro-break Timer Display
        self.break_frame = ctk.CTkFrame(container, fg_color="#1e293b", corner_radius=8)
        self.break_frame.grid(row=2, column=0, sticky="ew", padx=16, pady=6)
        self.break_frame.grid_columnconfigure(0, weight=1)

        self.lbl_timer = ctk.CTkLabel(
            self.break_frame,
            text="⏸️ Puedes tomar una micro-pausa de 2 minutos para despejar tu mente o continuar ahora.",
            font=ctk.CTkFont(size=12),
            text_color="#93c5fd",
        )
        self.lbl_timer.grid(row=0, column=0, padx=14, pady=8)

        # 4. Buttons Bar
        btn_bar = ctk.CTkFrame(container, fg_color="transparent")
        btn_bar.grid(row=3, column=0, sticky="ew", padx=16, pady=(10, 16))
        btn_bar.grid_columnconfigure((0, 1), weight=1)

        self.btn_micro_break = ctk.CTkButton(
            btn_bar,
            text="⏳ Micro-Pausa de 2 Min",
            command=self._start_2min_break,
            fg_color="#0284c7",
            hover_color="#0369a1",
            font=ctk.CTkFont(weight="bold"),
            height=38,
        )
        self.btn_micro_break.grid(row=0, column=0, padx=6, pady=4, sticky="ew")

        self.btn_resume = ctk.CTkButton(
            btn_bar,
            text="▶ ¡Listo! Continuar Enfocado",
            command=self._on_resume,
            fg_color="#10b981",
            hover_color="#059669",
            font=ctk.CTkFont(weight="bold"),
            height=38,
        )
        self.btn_resume.grid(row=0, column=1, padx=6, pady=4, sticky="ew")

    def _start_2min_break(self) -> None:
        """Starts a 2-minute micro-break countdown."""
        self.break_time_remaining = 120.0
        self.is_break_running = True
        self.btn_micro_break.configure(state="disabled", text="⏳ Pausa en Progreso")
        if self.on_take_break_callback is not None:
            self.on_take_break_callback(120)
        self._timer_tick()

    def _timer_tick(self) -> None:
        if not self.is_break_running:
            return

        self.break_time_remaining -= 1.0
        if self.break_time_remaining <= 0:
            self.lbl_timer.configure(
                text="✅ ¡Micro-pausa completada! Tu energía está renovada.",
                text_color="#4ade80",
            )
            self.is_break_running = False
        else:
            mins = int(self.break_time_remaining // 60)
            secs = int(self.break_time_remaining % 60)
            self.lbl_timer.configure(
                text=f"⏱️ Tiempo restante de descanso: {mins:02d}:{secs:02d} | Levántate y estírate...",
                text_color="#38bdf8",
            )
            self.after(1000, self._timer_tick)

    def _on_resume(self) -> None:
        self.is_break_running = False
        if self.on_resume_callback is not None:
            self.on_resume_callback()
        self.destroy()
