"""Non-blocking sound alerts for overload and fatigue notifications."""

import sys
import threading
import time
from typing import Optional


class SoundAlertManager:
    def __init__(self, enabled: bool = True, min_interval_seconds: float = 4.0) -> None:
        self.enabled: bool = enabled
        self.min_interval_seconds: float = min_interval_seconds
        self._last_play_time: float = 0.0
        self._lock = threading.Lock()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def play_overload_alert(self) -> None:
        if not self.enabled:
            return

        with self._lock:
            now = time.time()
            if now - self._last_play_time < self.min_interval_seconds:
                return
            self._last_play_time = now

        threading.Thread(target=self._play_overload_sequence, daemon=True).start()

    def play_boredom_alert(self) -> None:
        if not self.enabled:
            return

        with self._lock:
            now = time.time()
            if now - self._last_play_time < self.min_interval_seconds:
                return
            self._last_play_time = now

        threading.Thread(target=self._play_boredom_sequence, daemon=True).start()

    def play_success_chime(self) -> None:
        if not self.enabled:
            return
        threading.Thread(target=self._play_success_sequence, daemon=True).start()

    def _play_overload_sequence(self) -> None:
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(540, 140)
                time.sleep(0.04)
                winsound.Beep(720, 180)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass

    def _play_boredom_sequence(self) -> None:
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
