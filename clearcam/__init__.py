"""ClearCam: a light virtual camera with background replacement."""

import os

# OpenCV reads this once, when it loads, so it must be set before any import of
# cv2. Without it, starting a webcam can take many seconds.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

__version__ = "1.0.1"
