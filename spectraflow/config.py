"""Global configuration constants for SpectraFlow."""

import os

# Maximum video frames to process; None = unlimited
MAX_FRAMES = None

# Frame processing
DOWNSAMPLE_H = 720          # Resize each frame to this height before processing
DOWNSAMPLE_W = 1280         # Resize each frame to this width before processing
QUANT_BITS = 5              # Bits per channel after quantization (5 → 32 levels)
MAX_POINTS = 6000           # Max unique color points rendered per frame
OUTPUT_POINTS = MAX_POINTS * 2  # Union buffer for enter+exit colors during transitions

# Rendering
RENDER_FPS = 165            # Target display frame rate
POINT_SCALE = 1.0           # Global point size multiplier
MIN_DOT_SIZE = 3.0          # Minimum dot diameter (pixels)
MAX_DOT_SIZE = 16.0         # Maximum dot diameter (pixels)
DOT_ALPHA = 1               # Opacity of every dot (0–1)
MIN_RENDER_VALUE = 0.2      # Hide dots with normalized size below this value

# Camera
CANVAS_SIZE = (1280, 720)   # Window resolution
BASE_CAMERA_DISTANCE = 2.0  # Reference camera distance for dot sizing
ZOOM_SIZE_EXP = 1.0         # 1.0 = linear with inverse distance
ZOOM_SIZE_MIN = 0.6         # Lower clamp for zoom-based size factor
ZOOM_SIZE_MAX = 4.0         # Upper clamp for zoom-based size factor

# Optional synced video preview window
SHOW_VIDEO_WINDOW = True
VIDEO_WINDOW_NAME = "SpectraFlow Video (Synced)"
VIDEO_PREVIEW_MAX_WIDTH = 720
EMBED_VIDEO_IN_CLOUD_WINDOW = True  # Put video panel in same Qt window as cloud

# Playback controls/audio
SHOW_CLOUD_PLAYBAR = True          # Embed seek slider in cloud window (Qt backend)
ENABLE_VIDEO_AUDIO = True          # Play video audio when preview window is shown
AUDIO_VOLUME = 100                 # 0..100
AUDIO_VIDEO_OFFSET_MS = -220       # Negative delays audio; positive advances audio
ENABLE_AUDIO_TRANSCODE_FALLBACK = True  # Extract WAV if direct MP4 audio fails

# Optional OKLab gamut outline
SHOW_GHOST_BOUNDS = True
GHOST_BOUNDS_COLOR = (1.0, 1.0, 1.0, 0.16)
GHOST_BOUNDS_WIDTH = 1.0
SHOW_TRANSPARENT_BOUNDS_BOX = False
TRANSPARENT_BOUNDS_BOX_COLOR = (0.85, 0.9, 1.0, 0.09)

# Pipeline
QUEUE_DEPTH = 8             # Number of pre-processed frames to buffer
NUM_WORKERS = max(1, (os.cpu_count() or 2) - 1)  # Thread-pool workers

# Color-space selection
COLOR_SPACE_OPTIONS = ("OKLab", "RGB", "HSV", "HSL", "CIELab", "YCbCr")
DEFAULT_COLOR_SPACE = "OKLab"

# Cylindrical space scaling (helps visually match OKLab extents)
HSL_SPACE_SCALE = 0.65
HSV_SPACE_SCALE = 0.65
