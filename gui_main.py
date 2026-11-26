"""Desktop GUI launcher for CogniTrack."""

import os
import subprocess
import sys
import warnings

if sys.prefix == sys.base_prefix:
    _venv_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Scripts", "python.exe")
    if os.path.exists(_venv_py) and os.path.abspath(sys.executable) != os.path.abspath(_venv_py):
        sys.exit(subprocess.call([_venv_py] + sys.argv))

# Suppress benign TensorFlow Lite / MediaPipe C++ logs
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ABSL_LOGGING_MIN_SEVERITY"] = "3"
warnings.filterwarnings("ignore")

from cognitrack.ui.gui_app import run_gui

if __name__ == "__main__":
    run_gui()
