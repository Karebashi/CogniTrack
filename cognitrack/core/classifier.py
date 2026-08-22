"""Cognitive state inference engine for CogniTrack.
Implements expert heuristic scoring, probability calibration, and explainability triggers.
Supports pluggable machine learning classifiers (e.g. Random Forest / XGBoost).
"""

from typing import Dict, List, Optional, Protocol, Tuple
import numpy as np

from cognitrack.config import (
    AU4_SUSTAINED_RATIO_OVERLOAD,
    BLINK_RATE_HIGH_THRESHOLD_BPM,
    BLINK_RATE_LOW_THRESHOLD_BPM,
    OFFSCREEN_GAZE_RATIO_THRESHOLD,
    PERCLOS_FATIGUE_THRESHOLD,
)
from cognitrack.data_models import (
    CognitiveState,
    CognitiveStateResult,
    NormalizedFrameFeatures,
    RawFrameFeatures,
    WindowFeatures,
)


class MLClassifierProtocol(Protocol):
    """Interface for optional supervised ML classifiers trained on academic datasets."""
    def predict_proba(self, feature_vector: np.ndarray) -> np.ndarray:
        ...


class CognitiveClassifier:
    """Combines instant frame cues and temporal window metrics to infer cognitive state."""

    def __init__(self, ml_model: Optional[MLClassifierProtocol] = None) -> None:
        self.ml_model = ml_model

    def classify(
        self,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        is_calibrated: bool,
        is_calibrating: bool,
    ) -> CognitiveStateResult:
        """Infers user mental state with confidence score and human-readable trigger factors.

        Args:
            raw: Raw frame features.
            norm: Normalized frame features.
            window: Aggregated temporal window features.
            is_calibrated: Boolean flag indicating if baseline is ready.
            is_calibrating: Boolean flag indicating active calibration.

        Returns:
            CognitiveStateResult with predicted state, probabilities, and triggers.
        """
        now = raw.timestamp

        # Case 1: No Face Detected
        if not raw.face_detected:
            return CognitiveStateResult(
                state=CognitiveState.NO_FACE,
                confidence=1.0,
                state_probabilities={
                    CognitiveState.NO_FACE.value: 1.0,
                    CognitiveState.FOCUSED.value: 0.0,
                    CognitiveState.COGNITIVE_OVERLOAD.value: 0.0,
                    CognitiveState.BOREDOM_DISTRACTION.value: 0.0,
                },
                triggers=["Usuario ausente o rostro fuera del campo de visión."],
                diagnosis="Rostro no detectado por la cámara.",
                timestamp=now,
                window_features=window,
            )

        # Case 2: In Calibration Phase
        if is_calibrating or not is_calibrated:
            return CognitiveStateResult(
                state=CognitiveState.CALIBRATING,
                confidence=1.0,
                state_probabilities={
                    CognitiveState.CALIBRATING.value: 1.0,
                    CognitiveState.FOCUSED.value: 0.0,
                    CognitiveState.COGNITIVE_OVERLOAD.value: 0.0,
                    CognitiveState.BOREDOM_DISTRACTION.value: 0.0,
                },
                triggers=["Calibrando perfil morfológico de reposo..."],
                diagnosis="Mirando a la pantalla en posición natural.",
                timestamp=now,
                window_features=window,
            )

        # Case 3: If an external trained ML model is provided, use it
        if self.ml_model is not None:
            return self._classify_with_ml(raw, norm, window, now)

        # Case 4: Rule-based Expert Heuristic Classifier with Fuzzy Evidence Accumulation
        return self._classify_heuristic(raw, norm, window, now)

    def _classify_heuristic(
        self,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        timestamp: float,
    ) -> CognitiveStateResult:
        """Evaluates biometric evidence rules to calculate continuous confidence scores."""
        score_focused = 1.0
        score_overload = 0.0
        score_boredom = 0.0

        triggers_overload: List[str] = []
        triggers_boredom: List[str] = []
        triggers_focused: List[str] = []

        # ----------------------------------------------------------------------
        # 1. EVALUATE SOBRECARGA COGNITIVA / CONFUSIÓN (Mental Effort & Strain)
        # ----------------------------------------------------------------------
        # Evidence 1.1: Sustained Brow Furrowing (AU4 tension)
        if window.au4_tension_ratio >= AU4_SUSTAINED_RATIO_OVERLOAD:
            score_overload += 2.5 * (window.au4_tension_ratio / AU4_SUSTAINED_RATIO_OVERLOAD)
            triggers_overload.append(
                f"Tensión intercejas sostenida AU4 ({window.au4_tension_ratio*100:.0f}% de la ventana)"
            )
        elif norm.is_brow_furrowed:
            score_overload += 1.0
            triggers_overload.append("Fruncimiento de entrecejo momentáneo")

        # Evidence 1.2: Altered Blink Rate (Rapid visual search or high cognitive strain)
        if window.blink_rate_bpm >= BLINK_RATE_HIGH_THRESHOLD_BPM:
            score_overload += 1.8
            triggers_overload.append(
                f"Tasa de parpadeo elevada ({window.blink_rate_bpm:.1f} blinks/min) [Búsqueda/Ansiedad]"
            )
        elif 0 < window.blink_rate_bpm <= BLINK_RATE_LOW_THRESHOLD_BPM and window.samples_count >= 60:
            score_overload += 1.2
            triggers_overload.append(
                f"Parpadeo inhibido por alta fijación visual ({window.blink_rate_bpm:.1f} blinks/min)"
            )

        # Evidence 1.3: Micro-head Movements & Head Tilts (Confusion / Problem Solving)
        if window.head_roll_std >= 6.0 or window.head_pitch_std >= 8.0:
            score_overload += 1.3
            triggers_overload.append("Micro-inclinaciones de cabeza recurrentes (Gesto de confusión)")

        # ----------------------------------------------------------------------
        # 2. EVALUATE ABURRIMIENTO / DISTRACCIÓN / FATIGA (Disengagement)
        # ----------------------------------------------------------------------
        # Evidence 2.1: PERCLOS / Drooping Eyelids
        if window.perclos >= PERCLOS_FATIGUE_THRESHOLD:
            score_boredom += 3.0 * (window.perclos / PERCLOS_FATIGUE_THRESHOLD)
            triggers_boredom.append(
                f"PERCLOS elevado ({window.perclos*100:.1f}% de cierre ocular sostenido)"
            )

        # Evidence 2.2: Slow Eyelid Closures
        if window.mean_blink_duration_ms >= 280.0:
            score_boredom += 1.5
            triggers_boredom.append(
                f"Parpadeos prolongados lentos ({window.mean_blink_duration_ms:.0f} ms)"
            )

        # Evidence 2.3: Yawns
        if window.yawn_count > 0:
            score_boredom += 3.5 * window.yawn_count
            triggers_boredom.append(f"Detección de bostezos ({window.yawn_count} en ventana)")

        # Evidence 2.4: Off-screen Gaze & Looking Away
        if window.off_screen_gaze_ratio >= OFFSCREEN_GAZE_RATIO_THRESHOLD:
            score_boredom += 2.8 * (window.off_screen_gaze_ratio / OFFSCREEN_GAZE_RATIO_THRESHOLD)
            triggers_boredom.append(
                f"Mirada desatendida fuera de pantalla ({window.off_screen_gaze_ratio*100:.0f}% tiempo)"
            )

        # Evidence 2.5: Slouching Posture (Significant head pitch drop)
        if window.mean_pitch_delta <= -12.0:
            score_boredom += 1.4
            triggers_boredom.append("Postura decaída / Inclinación de cabeza hacia abajo")

        # ----------------------------------------------------------------------
        # 3. EVALUATE CONCENTRADO / ENFOCADO (Attentive Baseline)
        # ----------------------------------------------------------------------
        if (
            window.off_screen_gaze_ratio < 0.20
            and window.perclos < 0.10
            and window.au4_tension_ratio < 0.25
            and window.yawn_count == 0
        ):
            score_focused += 2.5
            if 8.0 <= window.blink_rate_bpm <= 30.0 or window.samples_count < 40:
                score_focused += 1.5
            triggers_focused.append("Mirada alineada, postura neutral y parpadeo rítmico regular.")

        # Softmax / Probability Calibration
        raw_scores = np.array([score_focused, score_overload, score_boredom], dtype=np.float64)
        exp_scores = np.exp(raw_scores / 1.5)
        probs = exp_scores / np.sum(exp_scores)

        p_focused, p_overload, p_boredom = float(probs[0]), float(probs[1]), float(probs[2])

        state_probs = {
            CognitiveState.FOCUSED.value: round(p_focused, 3),
            CognitiveState.COGNITIVE_OVERLOAD.value: round(p_overload, 3),
            CognitiveState.BOREDOM_DISTRACTION.value: round(p_boredom, 3),
        }

        # Select winner
        max_idx = int(np.argmax(probs))
        if max_idx == 1:
            predicted_state = CognitiveState.COGNITIVE_OVERLOAD
            confidence = p_overload
            triggers = triggers_overload or ["Tensión cognitiva detectada."]
            diagnosis = "Sobrecarga cognitiva: Alto esfuerzo mental o confusión activa."
        elif max_idx == 2:
            predicted_state = CognitiveState.BOREDOM_DISTRACTION
            confidence = p_boredom
            triggers = triggers_boredom or ["Signos de desinterés o fatiga."]
            diagnosis = "Desinterés / Fatiga: Pérdida de atención o somnolencia."
        else:
            predicted_state = CognitiveState.FOCUSED
            confidence = p_focused
            triggers = triggers_focused or ["Patrón biométrico dentro de rangos normales de atención."]
            diagnosis = "Concentrado: Estado óptimo de asimilación y foco."

        return CognitiveStateResult(
            state=predicted_state,
            confidence=confidence,
            state_probabilities=state_probs,
            triggers=triggers,
            diagnosis=diagnosis,
            timestamp=timestamp,
            window_features=window,
        )

    def _classify_with_ml(
        self,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        timestamp: float,
    ) -> CognitiveStateResult:
        """Inference with pretrained ML tabular model."""
        feat_vec = np.array([[
            window.blink_rate_bpm,
            window.mean_blink_duration_ms,
            window.perclos,
            float(window.yawn_count),
            window.au4_tension_ratio,
            window.head_yaw_std,
            window.head_pitch_std,
            window.off_screen_gaze_ratio,
            window.mean_pitch_delta,
            norm.ear_z,
            norm.mar_z,
            norm.au4_z,
        ]], dtype=np.float64)

        probabilities = self.ml_model.predict_proba(feat_vec)[0]
        # Assumed class order: [FOCUSED, COGNITIVE_OVERLOAD, BOREDOM_DISTRACTION]
        class_map = [
            CognitiveState.FOCUSED,
            CognitiveState.COGNITIVE_OVERLOAD,
            CognitiveState.BOREDOM_DISTRACTION,
        ]
        best_idx = int(np.argmax(probabilities))
        predicted_state = class_map[best_idx]
        confidence = float(probabilities[best_idx])

        state_probs = {
            cls.value: round(float(prob), 3) for cls, prob in zip(class_map, probabilities)
        }

        return CognitiveStateResult(
            state=predicted_state,
            confidence=confidence,
            state_probabilities=state_probs,
            triggers=[f"Inferencia del clasificador estadístico (confianza: {confidence*100:.1f}%)"],
            diagnosis=f"Estado predicho: {predicted_state.label_es}",
            timestamp=timestamp,
            window_features=window,
        )
