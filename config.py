"""
Configuration settings for the Smart Attendance System.
"""
import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset directory for storing face images
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Attendance records directory
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")

# Trained encodings file
ENCODINGS_FILE = os.path.join(BASE_DIR, "models", "face_encodings.pkl")

# Models directory
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Number of images to capture per person during data collection
IMAGES_PER_PERSON = 30

# Face recognition tolerance (lower = more strict)
RECOGNITION_TOLERANCE = 0.45

# Minimum confidence percentage to mark attendance
MIN_CONFIDENCE = 50.0

# Duplicate attendance window in minutes (prevent re-marking within this period)
DUPLICATE_WINDOW_MINUTES = 60

# Camera index (0 = default webcam)
CAMERA_INDEX = 0

# Frame resize factor for faster processing
FRAME_RESIZE_FACTOR = 0.25

# Flask settings
SECRET_KEY = "smart-attendance-system-secret-key-2026"
DEBUG = True
HOST = "0.0.0.0"
PORT = 5000

# Create directories if they don't exist
for directory in [DATASET_DIR, ATTENDANCE_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)
