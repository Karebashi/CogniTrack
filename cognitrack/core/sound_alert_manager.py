"""Acoustic Alert and Audio Chime Manager for CogniTrack.
Provides non-blocking, thread-safe acoustic notifications for cognitive overload
and disengagement/fatiga alerts using native standard library audio subsystems.
"""

import sys
import threading
import time
from typing import Optional


class SoundAlertManager:
    """Manages non-blocking acoustic cues and audio alarms."""

    def __init__(self, enabled: bool = True, min_interval_seconds: float = 4.0) -> None:
        self.enabled: bool = enabled
        self.min_interval_seconds: float = min_interval_seconds
        self._last_play_time: float = 0.0
        self._lock = threading.Lock()

    def set_enabled(self, enabled: bool) -> None:
        """Enables or mutes sound notifications."""
        self.enabled = enabled

    def play_overload_alert(self) -> None:
        """Plays urgent, distinct two-tone cognitive overload alert (non-blocking)."""
        if not self.enabled:
            return

        with self._lock:
            now = time.time()
            if now - self._last_play_time < self.min_interval_seconds:
                return
            self._last_play_time = now

        threading.Thread(target=self._play_overload_sequence, daemon=True).start()

    def play_boredom_alert(self) -> None:
        """Plays gentle wake-up attention chime for prolonged disengagement (non-blocking)."""
        if not self.enabled:
            return

        with self._lock:
            now = time.time()
            if now - self._last_play_time < self.min_interval_seconds:
                return
            self._last_play_time = now

        threading.Thread(target=self._play_boredom_sequence, daemon=True).start()

    def play_success_chime(self) -> None:
        """Plays pleasant success completion chime (non-blocking)."""
        if not self.enabled:
            return
        threading.Thread(target=self._play_success_sequence, daemon=True).start()

    def _play_overload_sequence(self) -> None:
        """Acoustic sequence for Cognitive Overload: Warning dual tone (540Hz -> 720Hz)."""
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(540, 140)
                time.sleep(0.04)
                winsound.Beep(720, 180)
            else:
                # Terminal bell fallback
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass

    def _play_boredom_sequence(self) -> None:
        """Acoustic sequence for Disengagement / Boredom: Gentle wake-up (440Hz -> 587Hz -> 880Hz)."""
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(440, 100)
                time.sleep(0.03)
                winsound.Beep(587, 100)
                time.sleep(0.03)
                winsound.Beep(880, 150)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass

    def _play_success_sequence(self) -> None:
        """Acoustic sequence for task / break completion."""
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(587, 120)
                time.sleep(0.03)
                winsound.Beep(880, 160)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass
