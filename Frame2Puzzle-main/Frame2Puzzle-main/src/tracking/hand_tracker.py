import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:
    """Class to manage MediaPipe Hand Tracking detection and landmark processing (21 Landmarks)."""

    HAND_CONNECTIONS = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),  # Thumb
        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),  # Index Finger
        (5, 9),
        (9, 10),
        (10, 11),
        (11, 12),  # Middle Finger
        (9, 13),
        (13, 14),
        (14, 15),
        (15, 16),  # Ring Finger
        (13, 17),
        (17, 18),
        (18, 19),
        (19, 20),
        (0, 17),  # Palm & Pinky Finger
    ]

    FINGERTIP_IDS = [4, 8, 12, 16, 20]

    def __init__(
        self,
        model_path="hand_landmarker.task",
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ):
        # Ensure model file exists; try to download common MediaPipe-hosted locations if missing.
        import os
        import urllib.request

        def try_download(url, dest):
            try:
                print(f"Attempting to download model from: {url}")
                urllib.request.urlretrieve(url, dest)
                size = os.path.getsize(dest)
                if size > 1024:
                    print(f"Downloaded model ({size} bytes) to {dest}")
                    return True
                else:
                    print("Downloaded file too small, likely invalid. Removing.")
                    os.remove(dest)
            except Exception as e:
                print(f"Download failed from {url}: {e}")
            return False

        if not os.path.exists(model_path):
            print(f"Model not found at '{model_path}'. Trying to auto-download common MediaPipe assets...")
            candidates = [
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker.task",
                "https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task",
            ]
            downloaded = False
            for url in candidates:
                if try_download(url, model_path):
                    downloaded = True
                    break

            if not downloaded:
                try:
                    user_url = input(
                        "hand_landmarker.task not found. Paste a direct URL to download the model (or press Enter to abort): "
                    ).strip()
                except Exception:
                    user_url = ""

                if user_url:
                    if not try_download(user_url, model_path):
                        raise FileNotFoundError(
                            f"Failed to download model from provided URL: {user_url}"
                        )
                else:
                    raise FileNotFoundError(f"Unable to open file at {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.last_results = None

    def process_frame(self, frame):
        """Processes the input BGR image frame and detects hand landmarks."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(time.time() * 1000)
        self.last_results = self.detector.detect_for_video(
            mp_image, timestamp_ms
        )
        return self.last_results

    def get_hand_points(self, frame, results=None):
        """Returns a list of 21 landmark pixel coordinates for each detected hand."""
        if results is None:
            results = self.last_results

        if not results or not results.hand_landmarks:
            return []

        h, w, _ = frame.shape
        hands_points = []

        for landmarks in results.hand_landmarks:
            points = []
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                points.append((cx, cy))
            hands_points.append(points)

        return hands_points

    def draw_landmarks(self, frame, results=None):
        """Draws minimal, aesthetic hand skeleton overlay with translucent lines and subtle joint dots."""
        if results is None:
            results = self.last_results

        if not results or not results.hand_landmarks:
            return frame

        h, w, _ = frame.shape
        overlay = frame.copy()

        # Color palette (BGR) — soft, muted tones
        line_color = (180, 170, 140)       # Warm silver for skeleton lines
        joint_color = (200, 195, 160)      # Subtle joint dots
        tip_color = (210, 200, 0)          # Teal accent for fingertips
        tip_glow_color = (140, 130, 0)     # Dimmer glow ring around tips

        for hand_idx, landmarks in enumerate(results.hand_landmarks):
            points = []
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                points.append((cx, cy))

            # 1. Skeleton connection lines (thin, drawn on overlay for transparency)
            for p1_idx, p2_idx in self.HAND_CONNECTIONS:
                cv2.line(overlay, points[p1_idx], points[p2_idx], line_color, 1, cv2.LINE_AA)

            # 2. Joint dots — tiny circles for non-tip landmarks
            for idx, (cx, cy) in enumerate(points):
                if idx in self.FINGERTIP_IDS:
                    # Fingertip: outer glow ring + solid inner dot
                    cv2.circle(overlay, (cx, cy), 6, tip_glow_color, 1, cv2.LINE_AA)
                    cv2.circle(overlay, (cx, cy), 3, tip_color, -1, cv2.LINE_AA)
                elif idx == 0:
                    # Wrist: slightly larger dot
                    cv2.circle(overlay, (cx, cy), 3, joint_color, -1, cv2.LINE_AA)
                else:
                    # Regular joint: small dot
                    cv2.circle(overlay, (cx, cy), 2, joint_color, -1, cv2.LINE_AA)

        # Blend overlay onto frame for translucent skeleton effect
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        return frame

    def close(self):
        """Closes the underlying MediaPipe detector resource."""
        if self.detector:
            self.detector.close()
