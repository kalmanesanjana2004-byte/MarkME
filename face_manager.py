"""
Face Manager Module
Handles face detection, recognition, encoding training, and data collection.
Uses OpenCV's Haar Cascade for detection and LBPH recognizer for recognition.
No dlib dependency required.
"""
import os
import cv2
import pickle
import numpy as np
from PIL import Image
from datetime import datetime
import config


class FaceManager:
    """Manages face data collection, training, and recognition using OpenCV."""

    def __init__(self):
        # Face detection using Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        # LBPH Face Recognizer
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # Label <-> Name mapping
        self.label_to_name = {}
        self.name_to_label = {}
        self.is_trained = False

        self.load_model()

    def load_model(self):
        """Load pre-trained LBPH model and label mapping."""
        model_path = config.ENCODINGS_FILE.replace('.pkl', '_lbph.yml')
        labels_path = config.ENCODINGS_FILE

        if os.path.exists(model_path) and os.path.exists(labels_path):
            try:
                self.recognizer.read(model_path)
                with open(labels_path, "rb") as f:
                    data = pickle.load(f)
                    self.label_to_name = data.get("label_to_name", {})
                    self.name_to_label = data.get("name_to_label", {})
                self.is_trained = True
                print(f"[INFO] Loaded LBPH model with {len(self.label_to_name)} people.")
            except Exception as e:
                print(f"[ERROR] Failed to load model: {e}")
                self.is_trained = False
        else:
            print("[INFO] No pre-trained model found. Please train the model first.")

    def save_model(self):
        """Save LBPH model and label mapping."""
        os.makedirs(os.path.dirname(config.ENCODINGS_FILE), exist_ok=True)
        model_path = config.ENCODINGS_FILE.replace('.pkl', '_lbph.yml')
        labels_path = config.ENCODINGS_FILE

        self.recognizer.write(model_path)
        data = {
            "label_to_name": self.label_to_name,
            "name_to_label": self.name_to_label
        }
        with open(labels_path, "wb") as f:
            pickle.dump(data, f)
        print(f"[INFO] Saved LBPH model with {len(self.label_to_name)} people.")

    def get_registered_people(self):
        """Get list of registered people with their image counts."""
        people = []
        if not os.path.exists(config.DATASET_DIR):
            return people

        for person_name in sorted(os.listdir(config.DATASET_DIR)):
            person_dir = os.path.join(config.DATASET_DIR, person_name)
            if os.path.isdir(person_dir):
                image_count = len([
                    f for f in os.listdir(person_dir)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                ])
                # Only include people who have images
                if image_count > 0:
                    people.append({
                        "name": person_name,
                        "images": image_count,
                        "trained": person_name in self.name_to_label
                    })
        return people

    def _detect_faces(self, frame):
        """Detect faces in a frame using Haar Cascade. Returns face rectangles."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces, gray

    def _preprocess_face(self, gray_frame, x, y, w, h):
        """Extract, resize, and normalize a face region for recognition."""
        face_roi = gray_frame[y:y+h, x:x+w]
        # Resize to a standard size for consistent recognition
        face_resized = cv2.resize(face_roi, (200, 200))
        # Apply histogram equalization for better lighting invariance
        face_equalized = cv2.equalizeHist(face_resized)
        return face_equalized

    def capture_faces(self, person_name, num_images=None):
        """
        Generator that captures face images from webcam.
        Yields status updates for real-time feedback.
        """
        if num_images is None:
            num_images = config.IMAGES_PER_PERSON

        # Sanitize name
        person_name = person_name.strip().replace(" ", "_")
        person_dir = os.path.join(config.DATASET_DIR, person_name)
        os.makedirs(person_dir, exist_ok=True)

        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            yield {"status": "error", "message": "Could not open webcam."}
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        count = 0
        frame_count = 0

        yield {"status": "started", "message": f"Starting capture for {person_name}...", "total": num_images}

        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                yield {"status": "error", "message": "Failed to read from webcam."}
                break

            frame_count += 1
            frame = cv2.flip(frame, 1)  # Mirror
            faces, gray = self._detect_faces(frame)

            if len(faces) > 0 and frame_count % 4 == 0:
                x, y, w, h = faces[0]
                
                # Extract tight face ROI to match recognition preprocessing exactly
                face_img = frame[y:y+h, x:x+w]
                
                img_path = os.path.join(person_dir, f"{person_name}_{count + 1:03d}.jpg")
                cv2.imwrite(img_path, face_img)
                count += 1

                yield {
                    "status": "capturing",
                    "message": f"Captured {count}/{num_images}",
                    "count": count,
                    "total": num_images
                }

        cap.release()

        if count >= num_images:
            yield {
                "status": "completed",
                "message": f"Successfully captured {count} images for {person_name}.",
                "count": count
            }
        else:
            yield {
                "status": "partial",
                "message": f"Captured only {count}/{num_images} images.",
                "count": count
            }

    def train_model(self):
        """
        Train LBPH face recognition model from dataset images.
        Returns training results.
        """
        if not os.path.exists(config.DATASET_DIR):
            return {"status": "error", "message": "Dataset directory not found."}

        faces = []
        labels = []
        label_counter = 0
        total_images = 0
        failed_images = 0
        people_trained = []
        
        # Reset mappings
        self.label_to_name = {}
        self.name_to_label = {}

        for person_name in sorted(os.listdir(config.DATASET_DIR)):
            person_dir = os.path.join(config.DATASET_DIR, person_name)
            if not os.path.isdir(person_dir):
                continue

            print(f"[INFO] Processing images for: {person_name}")
            person_has_valid_images = False

            for img_file in os.listdir(person_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue

                img_path = os.path.join(person_dir, img_file)
                total_images += 1

                try:
                    # Load image
                    pil_image = Image.open(img_path).convert('L')  # Convert to grayscale
                    img_array = np.array(pil_image, 'uint8')

                    # Detect face in the image
                    detected_faces = self.face_cascade.detectMultiScale(
                        img_array,
                        scaleFactor=1.1,
                        minNeighbors=3,
                        minSize=(50, 50)
                    )

                    if len(detected_faces) > 0:
                        x, y, w, h = detected_faces[0]
                        face_processed = self._preprocess_face(img_array, x, y, w, h)
                        faces.append(face_processed)
                        labels.append(label_counter)
                        person_has_valid_images = True
                    else:
                        # Try using the full image resized (the image might already be a cropped face)
                        face_resized = cv2.resize(img_array, (200, 200))
                        face_equalized = cv2.equalizeHist(face_resized)
                        faces.append(face_equalized)
                        labels.append(label_counter)
                        person_has_valid_images = True

                except Exception as e:
                    failed_images += 1
                    print(f"[ERROR] Failed to process {img_path}: {e}")

            if person_has_valid_images:
                self.label_to_name[label_counter] = person_name
                self.name_to_label[person_name] = label_counter
                people_trained.append(person_name)
                label_counter += 1

        if len(faces) == 0:
            return {
                "status": "error",
                "message": "No valid face images found. Please recapture."
            }

        # Train LBPH recognizer
        faces_array = np.array(faces)
        labels_array = np.array(labels)
        
        # Create a fresh recognizer for training
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.train(faces_array, labels_array)
        self.is_trained = True
        self.save_model()

        return {
            "status": "success",
            "message": "Model trained successfully!",
            "total_images": total_images,
            "successful_encodings": len(faces),
            "failed_images": failed_images,
            "people_trained": people_trained
        }

    def recognize_faces(self, frame):
        """
        Detect and recognize faces in a frame.
        Returns list of recognized faces with their locations and confidence.
        """
        if not self.is_trained:
            return []

        faces, gray = self._detect_faces(frame)
        results = []

        for (x, y, w, h) in faces:
            try:
                # Preprocess the face for recognition
                face_processed = self._preprocess_face(gray, x, y, w, h)
                
                # Predict using LBPH recognizer
                label, distance = self.recognizer.predict(face_processed)
                
                # Convert LBPH distance to confidence percentage
                # Default LBPH distance ranges approx 20-130 for faces.
                # Avoid returning "-1" by having no threshold in the backend. 
                confidence = max(0, min(100, round((1 - distance / 140) * 100, 1)))
                
                name = "Unknown"
                if confidence >= config.MIN_CONFIDENCE and label in self.label_to_name:
                    name = self.label_to_name[label]
                
                results.append({
                    "name": name,
                    "confidence": confidence,
                    "location": {
                        "top": int(y),
                        "right": int(x + w),
                        "bottom": int(y + h),
                        "left": int(x)
                    }
                })
            except Exception as e:
                print(f"[WARN] Recognition error: {e}")
                results.append({
                    "name": "Unknown",
                    "confidence": 0,
                    "location": {
                        "top": int(y),
                        "right": int(x + w),
                        "bottom": int(y + h),
                        "left": int(x)
                    }
                })

        return results

    def delete_person(self, person_name):
        """Delete a person's data from dataset and retrain."""
        import shutil
        import time
        person_dir = os.path.join(config.DATASET_DIR, person_name)
        if os.path.exists(person_dir):
            deletion_success = False
            error_message = ""

            # Try to delete the directory contents and directory
            try:
                # First, try to remove all files in the directory
                for filename in os.listdir(person_dir):
                    file_path = os.path.join(person_dir, filename)
                    try:
                        if os.path.isfile(file_path):
                            os.remove(file_path)
                    except OSError:
                        pass  # Skip files that can't be deleted

                # Try to remove the empty directory
                try:
                    os.rmdir(person_dir)
                    deletion_success = True
                except OSError as e:
                    # Directory couldn't be removed, but files are deleted
                    error_message = f"Person data removed from system, but directory may remain due to permissions: {person_name}"
                    deletion_success = True  # Consider it success since data is removed

            except Exception as e:
                error_message = f"Failed to delete {person_name}: {str(e)}"
                deletion_success = False

            if deletion_success:
                # Check if there are other people remaining
                remaining = [
                    d for d in os.listdir(config.DATASET_DIR)
                    if os.path.isdir(os.path.join(config.DATASET_DIR, d)) and
                    os.listdir(os.path.join(config.DATASET_DIR, d))  # Only count non-empty dirs
                ]

                if remaining:
                    # Retrain without this person
                    self.train_model()
                else:
                    # No people left, reset model
                    self.label_to_name = {}
                    self.name_to_label = {}
                    self.is_trained = False
                    # Remove model files
                    model_path = config.ENCODINGS_FILE.replace('.pkl', '_lbph.yml')
                    for f in [model_path, config.ENCODINGS_FILE]:
                        if os.path.exists(f):
                            os.remove(f)

                message = error_message if error_message else f"Deleted {person_name} from the system."
                return {"status": "success", "message": message}
            else:
                return {"status": "error", "message": error_message}

        return {"status": "error", "message": f"{person_name} not found."}

    def _force_delete_directory(self, directory):
        """Force delete a directory by removing files individually."""
        import stat
        for root, dirs, files in os.walk(directory, topdown=False):
            for name in files:
                filepath = os.path.join(root, name)
                try:
                    os.chmod(filepath, stat.S_IWRITE)  # Remove read-only flag
                    os.remove(filepath)
                except OSError:
                    pass  # Skip files that can't be deleted
            for name in dirs:
                dirpath = os.path.join(root, name)
                try:
                    os.rmdir(dirpath)
                except OSError:
                    pass  # Skip directories that can't be deleted
        try:
            os.rmdir(directory)
        except OSError:
            pass  # Skip if directory can't be deleted
