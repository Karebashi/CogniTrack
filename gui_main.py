"""Graphical Desktop Application Launcher for CogniTrack with clean console logging."""

import os
import sys
import warnings

# Suppress benign TensorFlow Lite / MediaPipe C++ info & warning messages
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_LOGGING_MIN_SEVERITY"] = "3"
warnings.filterwarnings("ignore")

from cognitrack.ui.gui_app import run_gui

if __name__ == "__main__":
    run_gui()
