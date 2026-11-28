import cv2
import time
from src.tracking.hand_tracker import HandTracker
from src.tracking.gesture_recognizer import GestureRecognizer
from src.game.capture_manager import CaptureManager
from src.game.puzzle_manager import PuzzleManager


def main():
    # 1. Camera Initialization
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Unable to access camera.")
        return

    # Camera Hardware Optimization: MJPG Format & Maximum FPS
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FPS, 60)

    window_name = "Frame2Puzzle - Interactive Hand Gesture Game"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # 2. Initialize Hand Tracker, Gesture Recognizer, Capture Manager, & Puzzle Manager
    print("Initializing Hand Tracker, Gesture Recognizer, Capture Manager, & Puzzle Manager...")
    tracker = HandTracker(model_path="hand_landmarker.task", num_hands=2)
    recognizer = GestureRecognizer(grab_spread_threshold_px=55)
    capture_mgr = CaptureManager(countdown_seconds=3.0, gesture_hold_seconds=1.2)
    puzzle_mgr = PuzzleManager(rows=3, cols=3)

    STATE_PUZZLE_GAME = "PUZZLE_GAME"

    # Track previous frame's grab state for drag start/release detection
    was_grab = False
    prev_time = time.time()

    print("\n=======================================================")
    print("   Frame2Puzzle - Modern Glassmorphism Gesture Game")
    print("=======================================================")
    print("Instructions:")
    print("1. Hold 2-FINGER GESTURE stably for 1.2 seconds to capture.")
    print("2. Once held for 1.2s, the 3-second countdown starts!")
    print("3. Show GRAB gesture (or press SPACE) to start Puzzle Game.")
    print("4. In Puzzle Mode: GRAB a tile to drag, release to swap!")
    print("5. Timer and Move counter track your performance.")
    print("6. Press 'r' to Retake/Restart, 'q'/ESC to exit.")
    print("=======================================================\n")

    while True:
        success, frame = cap.read()
        if not success:
            print("Error: Failed to read frame from camera.")
            break

        # Horizontal flip for natural mirror view
        frame = cv2.flip(frame, 1)

        # Store clean unannotated raw frame for full-frame puzzle capture
        raw_frame = frame.copy()

        # 3. Hand Landmark Detection & Point Extraction
        results = tracker.process_frame(frame)
        hands_pts = tracker.get_hand_points(frame, results)

        # Detect Single-Hand Gestures (TWO_FINGERS, OPEN_PALM, GRAB)
        is_two_fingers_detected = False
        any_open_palm = False
        any_grab = False
        grab_centers = []

        for idx, pts in enumerate(hands_pts):
            gesture_name, info = recognizer.detect_single_hand_gesture(pts)

            if gesture_name == GestureRecognizer.GESTURE_TWO_FINGERS:
                is_two_fingers_detected = True
            elif gesture_name == GestureRecognizer.GESTURE_OPEN_PALM:
                any_open_palm = True
            elif gesture_name == GestureRecognizer.GESTURE_GRAB:
                any_grab = True
                grab_centers.append(info["grab_center"])

        # 4. State Machine (STREAMING -> COUNTDOWN -> CAPTURED -> PUZZLE_GAME)
        if capture_mgr.state == CaptureManager.STATE_STREAMING:
            # Require holding 2-finger gesture continuously for 1.2 seconds
            hold_complete = capture_mgr.update_gesture_hold(is_two_fingers_detected)
            if hold_complete:
                capture_mgr.start_countdown()

        elif capture_mgr.state == CaptureManager.STATE_COUNTDOWN:
            is_finished = capture_mgr.update_countdown()
            if is_finished:
                capture_mgr.trigger_capture(raw_frame)

        elif capture_mgr.state == CaptureManager.STATE_CAPTURED:
            if any_open_palm:
                capture_mgr.retake()
            elif any_grab:
                print("\n[GAME STATE] GRAB gesture detected! Generating 3x3 Puzzle...")
                puzzle_mgr.generate_puzzle(capture_mgr.captured_image)
                capture_mgr.state = STATE_PUZZLE_GAME

        elif capture_mgr.state == STATE_PUZZLE_GAME:
            # Drag Interaction Logic (Keyboard-only restart)
            if any_grab and grab_centers:
                cursor_x, cursor_y = grab_centers[0]

                if not was_grab:
                    # Grab just started this frame -> pick up tile
                    puzzle_mgr.handle_grab_start(cursor_x, cursor_y)
                else:
                    # Grab continuing -> update drag position
                    puzzle_mgr.handle_grab_move(cursor_x, cursor_y)
            elif was_grab and not any_grab:
                # Grab just released this frame -> drop tile and snap/swap
                puzzle_mgr.handle_grab_release()

        # Update grab state for next frame transition detection
        was_grab = any_grab

        # 5. Visual Rendering & Overlays
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        if capture_mgr.state == STATE_PUZZLE_GAME:
            frame = puzzle_mgr.render_puzzle(frame, fps=fps)

        # Draw hand landmarks
        frame = tracker.draw_landmarks(frame, results)

        # Render GRAB Cursor (modern glowing cyan/teal ring)
        if grab_centers:
            overlay_grab = frame.copy()
            for cx, cy in grab_centers:
                # Outer glow ring
                cv2.circle(overlay_grab, (cx, cy), 16, (210, 190, 0), 2, cv2.LINE_AA)
                # Inner solid dot
                cv2.circle(overlay_grab, (cx, cy), 5, (230, 220, 0), -1, cv2.LINE_AA)
                # Center white highlight
                cv2.circle(overlay_grab, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay_grab, 0.85, frame, 0.15, 0, frame)

        # Render UI Countdown / Flash / Banner / Hold progress
        if capture_mgr.state != STATE_PUZZLE_GAME:
            frame = capture_mgr.draw_ui(frame)

        # Display Frame
        cv2.imshow(window_name, frame)

        # Keyboard Shortcuts: SPACE (Start Puzzle), 'r' (Retake), 'q'/ESC (Quit)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == ord("r"):
            capture_mgr.retake()
            was_grab = False
        elif key == 32:  # Spacebar
            if capture_mgr.state == CaptureManager.STATE_CAPTURED:
                puzzle_mgr.generate_puzzle(capture_mgr.captured_image)
                capture_mgr.state = STATE_PUZZLE_GAME

    # Cleanup resources
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
