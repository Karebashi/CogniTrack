"""Unit tests for PedagogicalAnalyticsEngine and multi-student virtual class analytics."""

import os
import shutil
import tempfile
import unittest
from cognitrack.core.pedagogical_analytics import PedagogicalAnalyticsEngine


class TestPedagogicalAnalytics(unittest.TestCase):
    """Test suite for cohort analytics, milestone detection, and teacher CSV report generation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="cognitrack_pedagogical_test_")
        self.engine = PedagogicalAnalyticsEngine()

    def tearDown(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_pilot_group_simulation_and_milestones(self) -> None:
        """Verifies 15-student cohort generation, 12:30 overload milestone, and 28:00 boredom milestone."""
        report = self.engine.generate_pilot_group_session(
            class_title="Clase de Prueba: Cálculo y Álgebra",
            num_students=15,
            duration_minutes=40.0,
        )

        self.assertEqual(report.pilot_group_size, 15)
        self.assertGreater(len(report.temporal_slices), 0)
        self.assertGreater(len(report.critical_milestones), 0)

        # Check for formula overload milestone (approx min 12:30, >= 75% overload)
        overload_ms = [m for m in report.critical_milestones if "Sobrecarga" in m.issue_type]
        self.assertTrue(len(overload_ms) > 0)
        ovr = overload_ms[0]
        self.assertIn("12:30", ovr.time_str)
        self.assertGreaterEqual(ovr.impact_pct, 70.0)
        self.assertIn("fórmula matemática", ovr.narrative.lower())

        # Check for boredom milestone (approx min 28:00, >= 60% boredom)
        boredom_ms = [m for m in report.critical_milestones if "Desinterés" in m.issue_type]
        self.assertTrue(len(boredom_ms) > 0)
        bor = boredom_ms[0]
        self.assertIn("28:00", bor.time_str)
        self.assertGreaterEqual(bor.impact_pct, 60.0)

        # Check executive summary narrative
        self.assertIn("12:30", report.executive_pedagogical_summary)
        self.assertIn("28:00", report.executive_pedagogical_summary)

    def test_csv_export_for_teachers(self) -> None:
        """Verifies CSV generation with readable headers and Spanish content."""
        report = self.engine.generate_pilot_group_session(
            class_title="Física Mecánica Virtual",
            num_students=15,
            duration_minutes=35.0,
        )
        csv_path = self.engine.export_report_to_csv(report=report, output_dir=self.temp_dir)
        self.assertTrue(csv_path.exists())

        with open(csv_path, mode="r", encoding="utf-8-sig") as f:
            content = f.read()

        self.assertIn("COGNITRACK - INFORME DE ANALÍTICA Y MEJORA PEDAGÓGICA PARA DOCENTES", content)
        self.assertIn("Tamaño del Grupo Piloto:       15 estudiantes", content)
        self.assertIn("HITOS CRÍTICOS IDENTIFICADOS EN LA CLASE:", content)
        self.assertIn("Minuto_Clase", content)
        self.assertIn("Pct_Concentrados", content)
        self.assertIn("Pct_Sobrecarga_Confusion", content)
        self.assertIn("Pct_Desinteres_Fatiga", content)


if __name__ == "__main__":
    unittest.main()
