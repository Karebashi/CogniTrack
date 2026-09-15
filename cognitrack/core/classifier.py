"""Cognitive state inference engine for CogniTrack.
Implements expert heuristic scoring, probability calibration, temporal EWMA smoothing,
and state transition hysteresis to prevent rapid flickering and state instability.
Supports distinction between desk note-taking / writing and true disengagement.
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
    """Combines instant frame cues, temporal window metrics, and hysteresis state machine."""

    def __init__(
        self,
        ml_model: Optional[MLClassifierProtocol] = None,
        prob_smoothing_alpha: float = 0.25,
        hysteresis_threshold: float = 0.55,
        min_dwell_frames: int = 8,
    ) -> None:
        self.ml_model = ml_model
        self.prob_smoothing_alpha = prob_smoothing_alpha
        self.hysteresis_threshold = hysteresis_threshold
        self.min_dwell_frames = min_dwell_frames

        # State tracking and hysteresis buffers
        # Classes: [FOCUSED, COGNITIVE_OVERLOAD, BOREDOM_DISTRACTION]
        self._smoothed_probs: np.ndarray = np.array([0.90, 0.05, 0.05], dtype=np.float64)
        self.current_confirmed_state: CognitiveState = CognitiveState.FOCUSED
        self._candidate_state: Optional[CognitiveState] = None
        self._candidate_dwell_count: int = 0

    def reset(self) -> None:
        """Resets temporal smoothing and hysteresis buffers."""
        self._smoothed_probs = np.array([0.90, 0.05, 0.05], dtype=np.float64)
        self.current_confirmed_state = CognitiveState.FOCUSED
        self._candidate_state = None
        self._candidate_dwell_count = 0

    def classify(
        self,
        raw: RawFrameFeatures,
        norm: NormalizedFrameFeatures,
        window: WindowFeatures,
        is_calibrated: bool,
        is_calibrating: bool,
    ) -> CognitiveStateResult:
        """Infers user mental state with confidence score, smoothed probabilities, and hysteresis stability.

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
            self._candidate_dwell_count = 0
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
            self.reset()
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

        # Case 3: ML Model if provided
        if self.ml_model is not None:
            return self._classify_with_ml(raw, norm, window, now)

        # Case 4: Rule-based Heuristic with Temporal Smoothing & Hysteresis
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
            score_boredom += 3.2 * (window.perclos / PERCLOS_FATIGUE_THRESHOLD)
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

        # Evidence 2.4: Off-screen Gaze & Looking Away (sideways/ceiling)
        if window.off_screen_gaze_ratio >= OFFSCREEN_GAZE_RATIO_THRESHOLD:
            score_boredom += 2.8 * (window.off_screen_gaze_ratio / OFFSCREEN_GAZE_RATIO_THRESHOLD)
            triggers_boredom.append(
                f"Mirada desatendida fuera de pantalla ({window.off_screen_gaze_ratio*100:.0f}% tiempo)"
            )

        # Evidence 2.5: Slouching Posture (Only if NOT note-taking and accompanied by fatigue/yawns)
        if window.mean_pitch_delta <= -16.0 and not norm.is_note_taking and window.perclos > 0.10:
            score_boredom += 1.4
            triggers_boredom.append("Postura decaída / Inclinación de cabeza con fatiga")

        # ----------------------------------------------------------------------
        # 3. EVALUATE CONCENTRADO / ENFOCADO / TOMA DE NOTAS EN CUADERNO
        # ----------------------------------------------------------------------
        # Case A: Active Note-Taking / Reading in Notebook on Desk
        if (
            norm.is_note_taking or window.note_taking_ratio >= 0.30
        ) and window.perclos < 0.12 and window.yawn_count == 0:
            score_focused += 3.5
            triggers_focused.append("Atención focalizada en cuaderno/escritorio (Toma de notas activa).")
        # Case B: Standard Screen-Focused Attention
        elif (
            window.off_screen_gaze_ratio < 0.20
            and window.perclos < 0.10
            and window.au4_tension_ratio < 0.25
            and window.yawn_count == 0
        ):
            score_focused += 2.5
            if 8.0 <= window.blink_rate_bpm <= 30.0 or window.samples_count < 40:
                score_focused += 1.5
            triggers_focused.append("Mirada alineada, postura neutral y parpadeo regular.")

        # Softmax Instantaneous Probabilities
        raw_scores = np.array([score_focused, score_overload, score_boredom], dtype=np.float64)
        exp_scores = np.exp(raw_scores / 1.5)
        instant_probs = exp_scores / np.sum(exp_scores)

        # Temporal Exponential Smoothing (EWMA) to avoid jitter
        alpha = self.prob_smoothing_alpha
        self._smoothed_probs = alpha * instant_probs + (1.0 - alpha) * self._smoothed_probs
        self._smoothed_probs /= np.sum(self._smoothed_probs)

        p_focused = float(self._smoothed_probs[0])
        p_overload = float(self._smoothed_probs[1])
        p_boredom = float(self._smoothed_probs[2])

        state_probs = {
            CognitiveState.FOCUSED.value: round(p_focused, 3),
            CognitiveState.COGNITIVE_OVERLOAD.value: round(p_overload, 3),
            CognitiveState.BOREDOM_DISTRACTION.value: round(p_boredom, 3),
        }

        # Determine Leading Candidate State
        state_map = [
            CognitiveState.FOCUSED,
            CognitiveState.COGNITIVE_OVERLOAD,
            CognitiveState.BOREDOM_DISTRACTION,
        ]
        candidate_idx = int(np.argmax(self._smoothed_probs))
        candidate_state = state_map[candidate_idx]
        candidate_prob = float(self._smoothed_probs[candidate_idx])

        # State Transition Hysteresis: Require sustained dominance before switching
        if candidate_state == self.current_confirmed_state:
            self._candidate_dwell_count = 0
        else:
            if candidate_state == self._candidate_state:
                self._candidate_dwell_count += 1
            else:
                self._candidate_state = candidate_state
                self._candidate_dwell_count = 1

            # Check if transition threshold and dwell time are satisfied
            if (
                candidate_prob >= self.hysteresis_threshold
                and self._candidate_dwell_count >= self.min_dwell_frames
            ):
                self.current_confirmed_state = candidate_state
                self._candidate_dwell_count = 0

        # Build triggers and diagnosis based on confirmed state
        confirmed_state = self.current_confirmed_state
        if confirmed_state == CognitiveState.COGNITIVE_OVERLOAD:
            confidence = p_overload
            triggers = triggers_overload or ["Tensión cognitiva detectada."]
            diagnosis = "Sobrecarga cognitiva: Alto esfuerzo mental o confusión activa."
        elif confirmed_state == CognitiveState.BOREDOM_DISTRACTION:
            confidence = p_boredom
            triggers = triggers_boredom or ["Signos de desinterés o fatiga."]
            diagnosis = "Desinterés / Fatiga: Pérdida de atención o somnolencia."
        else:
            confidence = p_focused
            if norm.is_note_taking or window.note_taking_ratio >= 0.30:
                triggers = triggers_focused or ["Toma de notas en escritorio."]
                diagnosis = "Concentrado: Toma de notas activa o lectura de apuntes en cuaderno."
            else:
                triggers = triggers_focused or ["Patrón biométrico dentro de rangos normales de atención."]
                diagnosis = "Concentrado: Estado óptimo de asimilación y foco."

        return CognitiveStateResult(
            state=confirmed_state,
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
