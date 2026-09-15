"""CogniPause: Smart Auto-Pause and Cognitive Decompression Dialog for CogniTrack.
Automatically triggered when continuous cognitive overload (2 minutes of sustained tension
and altered blinks) is detected. Offers guided 4-7-8 breathing, visual relaxation,
and pedagogical processing advice.
"""

import time
from typing import Callable, List, Optional
import customtkinter as ctk


class CogniPauseDialog(ctk.CTkToplevel):
    """Modal interactive decompression dialog for cognitive overload auto-pauses."""

    def __init__(
        self,
        parent: ctk.CTk,
        duration_sec: float = 120.0,
        triggers: Optional[List[str]] = None,
        on_resume_callback: Optional[Callable[[], None]] = None,
        on_take_break_callback: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.parent = parent
        self.duration_sec = duration_sec
        self.triggers = triggers or ["Tensión continua en entrecejo (AU4) y parpadeo anómalo."]
        self.on_resume_callback = on_resume_callback
        self.on_take_break_callback = on_take_break_callback

        self.title("CogniTrack - Pausa Automática por Sobrecarga Cognitiva")
        self.geometry("740x640")
        self.minsize(680, 580)

        # Make modal and on top
        self.attributes("-topmost", True)
        self.focus_force()

        # Breathing cycle state: (Phase name, Duration sec, target progress)
        self.breathing_phases = [
            ("Inhala profundamente por la nariz (4s)...", 4.0, "#38bdf8"),
            ("Retén el aire con calma (7s)...", 7.0, "#a855f7"),
            ("Exhala lentamente por la boca (8s)...", 8.0, "#22c55e"),
        ]
        self.current_phase_idx = 0
        self.phase_start_time = time.time()
        self.is_breathing_active = True

        # Break timer state
        self.break_time_remaining_sec = 0
        self.is_break_running = False

        self._build_ui()
        self._breathing_tick()

    def _build_ui(self) -> None:
        """Constructs modern decompression dashboard."""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        container = ctk.CTkScrollableFrame(self, fg_color="#18181b", corner_radius=0)
        container.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        container.grid_columnconfigure(0, weight=1)

        # 1. Header Banner
        header = ctk.CTkFrame(container, fg_color="#7c2d12", corner_radius=10, border_width=1, border_color="#ea580c")
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        header.grid_columnconfigure(1, weight=1)

        icon_lbl = ctk.CTkLabel(header, text="⏸️", font=ctk.CTkFont(size=36))
        icon_lbl.grid(row=0, column=0, rowspan=2, padx=(16, 12), pady=12)

        title_lbl = ctk.CTkLabel(
            header,
            text="PAUSA AUTOMÁTICA POR SOBRECARGA COGNITIVA",
            font=ctk.CTkFont(family="Helvetica", size=17, weight="bold"),
            text_color="#fdba74",
        )
        title_lbl.grid(row=0, column=1, sticky="w", padx=0, pady=(10, 0))

        mins_detected = max(1, int(self.duration_sec // 60))
        subtitle_text = (
            f"El sistema pausó tu sesión automáticamente tras detectar {mins_detected} minutos "
            "continuos de alta tensión mental y parpadeo anómalo."
        )
        sub_lbl = ctk.CTkLabel(
            header,
            text=subtitle_text,
            font=ctk.CTkFont(size=12),
            text_color="#fed7aa",
            wraplength=540,
            justify="left",
        )
        sub_lbl.grid(row=1, column=1, sticky="w", padx=0, pady=(0, 10))

        # 2. Interactive Breathing Guide Box (Técnica 4-7-8)
        breath_card = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        breath_card.grid(row=1, column=0, sticky="ew", padx=16, pady=6)
        breath_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            breath_card,
            text="🫁 ASISTENTE DE RESPIRACIÓN Y DESCOMPRESIÓN (TÉCNICA 4-7-8)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        self.lbl_breath_phase = ctk.CTkLabel(
            breath_card,
            text="Inhala profundamente por la nariz (4s)...",
            font=ctk.CTkFont(family="Helvetica", size=15, weight="bold"),
            text_color="#38bdf8",
        )
        self.lbl_breath_phase.grid(row=1, column=0, padx=14, pady=(4, 2))

        self.progress_breath = ctk.CTkProgressBar(breath_card, height=12, progress_color="#38bdf8", fg_color="#3f3f46")
        self.progress_breath.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 10))
        self.progress_breath.set(0.0)

        # 3. Actionable Pedagogical Advice for Processing Better
        tips_card = ctk.CTkFrame(container, fg_color="#27272a", corner_radius=10)
        tips_card.grid(row=2, column=0, sticky="ew", padx=16, pady=6)
        tips_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            tips_card,
            text="💡 CONSEJOS PARA PROCESAR MEJOR EL CONTENIDO:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#facc15",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 6))

        tips = [
            ("🧩 Descomposición en Partes", "Si estás frente a un concepto o fórmula compleja, divide el problema en 2 o 3 pasos más simples."),
            ("👁️ Regla 20-20-20", "Mira un punto a más de 6 metros de distancia durante 20 segundos para relajar los músculos ciliares oculares."),
            ("📝 Esquematización Activa", "Escribe una pequeña síntesis o dibuja un esquema con tus propias palabras en vez de releer de forma pasiva."),
            ("💧 Hidratación y Postura", "Bebe un sorbo de agua y estira suavemente el cuello y la espalda para liberar la tensión acumulada."),
        ]

        for idx, (title, desc) in enumerate(tips, 1):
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
                wraplength=620,
                justify="left",
            ).grid(row=1, column=0, padx=10, pady=(0, 6), sticky="w")

        # Spacer
        ctk.CTkLabel(tips_card, text="").grid(row=len(tips) + 1, column=0, pady=2)

        # 4. Break Countdown (if 5-min break chosen)
        self.break_frame = ctk.CTkFrame(container, fg_color="#1e293b", corner_radius=8)
        self.break_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=6)
        self.break_frame.grid_columnconfigure(0, weight=1)
        self.lbl_break_timer = ctk.CTkLabel(
            self.break_frame,
            text="⏸️ Pausa activa disponible. Puedes tomar 5 minutos de descanso o continuar cuando desees.",
            font=ctk.CTkFont(size=12),
            text_color="#93c5fd",
        )
        self.lbl_break_timer.grid(row=0, column=0, padx=14, pady=8)

        # 5. Buttons Toolbar
        btn_bar = ctk.CTkFrame(container, fg_color="transparent")
        btn_bar.grid(row=4, column=0, sticky="ew", padx=16, pady=(10, 16))
        btn_bar.grid_columnconfigure((0, 1), weight=1)

        self.btn_take_break = ctk.CTkButton(
            btn_bar,
            text="⏳ Tomar Pausa Activa de 5 Min",
            command=self._start_5min_break,
            fg_color="#0284c7",
            hover_color="#0369a1",
            font=ctk.CTkFont(weight="bold"),
            height=38,
        )
        self.btn_take_break.grid(row=0, column=0, padx=6, pady=4, sticky="ew")

        self.btn_resume = ctk.CTkButton(
            btn_bar,
            text="▶ Reanudar Estudio Ahora",
            command=self._on_resume,
            fg_color="#10b981",
            hover_color="#059669",
            font=ctk.CTkFont(weight="bold"),
            height=38,
        )
        self.btn_resume.grid(row=0, column=1, padx=6, pady=4, sticky="ew")

    def _breathing_tick(self) -> None:
        """Cycles through the 4-7-8 breathing technique with smooth bar updates."""
        if not self.is_breathing_active:
            return

        now = time.time()
        name, duration, color = self.breathing_phases[self.current_phase_idx]
        elapsed = now - self.phase_start_time

        if elapsed >= duration:
            self.current_phase_idx = (self.current_phase_idx + 1) % len(self.breathing_phases)
            self.phase_start_time = now
            name, duration, color = self.breathing_phases[self.current_phase_idx]
            elapsed = 0.0

        progress = min(1.0, elapsed / duration)
        self.lbl_breath_phase.configure(text=name, text_color=color)
        self.progress_breath.configure(progress_color=color)
        self.progress_breath.set(progress)

        if self.is_break_running:
            self.break_time_remaining_sec -= 0.1
            if self.break_time_remaining_sec <= 0:
                self.lbl_break_timer.configure(
                    text="✅ ¡Pausa activa completada! Tu mente está lista para continuar.",
                    text_color="#4ade80",
                )
                self.is_break_running = False
            else:
                mins = int(self.break_time_remaining_sec // 60)
                secs = int(self.break_time_remaining_sec % 60)
                self.lbl_break_timer.configure(
                    text=f"⏱️ Tiempo de pausa restante: {mins:02d}:{secs:02d} | Desconéctate y relájate...",
                    text_color="#38bdf8",
                )

        self.after(100, self._breathing_tick)

    def _start_5min_break(self) -> None:
        """Starts a 5-minute guided break timer."""
        self.break_time_remaining_sec = 300.0
        self.is_break_running = True
        self.btn_take_break.configure(state="disabled", text="⏳ Pausa en Progreso")
        if self.on_take_break_callback is not None:
            self.on_take_break_callback(300)

    def _on_resume(self) -> None:
        """Dismisses the modal and calls parent resume hook."""
        self.is_breathing_active = False
        if self.on_resume_callback is not None:
            self.on_resume_callback()
        self.destroy()
