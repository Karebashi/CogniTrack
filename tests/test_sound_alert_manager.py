import unittest
from cognitrack.core.sound_alert_manager import SoundAlertManager


class TestSoundAlertManager(unittest.TestCase):
    def test_mute_toggle(self) -> None:
        manager = SoundAlertManager(enabled=False)
        self.assertFalse(manager.enabled)

        manager.play_overload_alert()
        manager.play_boredom_alert()
        manager.play_success_chime()

        manager.set_enabled(True)
        self.assertTrue(manager.enabled)

    def test_cooldown_suppression(self) -> None:
        manager = SoundAlertManager(enabled=True, min_interval_seconds=10.0)
        manager.play_overload_alert()
        manager.play_overload_alert()


if __name__ == "__main__":
    unittest.main()
