# config.py
# ==========================================================
# 1. HARDWARE SETTINGS
# ==========================================================
# Camera URLs (Update these if your IP changes)
URL_LEFT = "http://192.168.0.196:81/stream"
URL_RIGHT = "http://192.168.0.197:81/stream"

# Resolution (Must match Calibration & ESP32 settings)
WIDTH = 640
HEIGHT = 480

# If Red/Blue colors are inverted in depth map, toggle this
SWAP_CAMERAS = True 

# ==========================================================
# 2. FILES & PATHS
# ==========================================================
CALIB_FILE = 'stereo_calibration.npz'

# ==========================================================
# 3. TUNING PARAMETERS
# ==========================================================
# Stereo Matcher Settings
NUM_DISPARITIES = 16 * 16
BLOCK_SIZE = 5

# Liveness Thresholds (Meters)
# Real faces usually protrude > 1.5cm relative to cheeks
MAX_CHEEK_DEPTH_DIFF = 0.10  # 10 cm max valid face depth
REAL_DEPTH_THRESHOLD = 0.015 

# Face Recognition
MATCH_THRESHOLD = 0.40  # Lower = Stricter security