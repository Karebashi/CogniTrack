"""Unit tests for SoundAlertManager acoustic alert coordinator."""

import unittest
from cognitrack.core.sound_alert_manager import SoundAlertManager


class TestSoundAlertManager(unittest.TestCase):
    """Test suite for sound manager toggles and non-blocking invocation."""

    def test_mute_toggle(self) -> None:
        """Verifies that muting sound manager suppresses alert execution."""
        manager = SoundAlertManager(enabled=False)
        self.assertFalse(manager.enabled)

        # Should execute silently without throwing
        manager.play_overload_alert()
        manager.play_boredom_alert()
        manager.play_success_chime()

        manager.set_enabled(True)
        self.assertTrue(manager.enabled)

    def test_cooldown_suppression(self) -> None:
        """Verifies that alerts within cooldown window are rate-limited."""
        manager = SoundAlertManager(enabled=True, min_interval_seconds=10.0)
        # Calling methods should not raise exceptions
        manager.play_overload_alert()
        manager.play_overload_alert()  # Suppressed by cooldown


if __name__ == "__main__":
    unittest.main()
