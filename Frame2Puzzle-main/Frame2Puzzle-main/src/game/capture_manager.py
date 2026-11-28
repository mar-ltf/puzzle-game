import time
import math
import cv2
import numpy as np


class CaptureManager:
    """Manages the in-memory photo capture state machine (Gesture Hold -> Countdown -> Shutter Flash -> RAM Store)."""

    STATE_STREAMING = "STREAMING"
    STATE_COUNTDOWN = "COUNTDOWN"
    STATE_CAPTURED = "CAPTURED"

    # Modern color palette (BGR)
    _CLR_BG = (18, 18, 22)
    _CLR_PANEL = (28, 28, 35)
    _CLR_ACCENT = (210, 190, 0)       # Teal/Cyan
    _CLR_ACCENT_BRIGHT = (230, 220, 0)
    _CLR_SUCCESS = (130, 230, 80)     # Soft mint
    _CLR_WHITE = (255, 255, 255)
    _CLR_TEXT_SEC = (160, 160, 165)
    _CLR_TEXT_DIM = (100, 100, 105)
    _CLR_ORANGE = (60, 170, 255)      # Warm amber

    def __init__(self, countdown_seconds=3.0, gesture_hold_seconds=1.2):
        self.countdown_seconds = countdown_seconds
        self.gesture_hold_seconds = gesture_hold_seconds

        self.state = self.STATE_STREAMING
        self.countdown_start_time = 0
        self.remaining_time = countdown_seconds

        # Gesture hold tracking
        self.gesture_hold_start_time = 0
        self.current_hold_progress = 0.0  # 0.0 to 1.0

        # In-memory captured image stored as NumPy ndarray (RAM)
        self.captured_image = None
        self.flash_start_time = 0
        self.flash_duration = 0.35  # Shutter flash effect duration in seconds

        # Animation tick for streaming idle state
        self._anim_tick = 0

    def update_gesture_hold(self, is_two_fingers_detected):
        """Tracks continuous gesture hold for 1.2 seconds before starting countdown."""
        if self.state != self.STATE_STREAMING:
            self.gesture_hold_start_time = 0
            self.current_hold_progress = 0.0
            return False

        if is_two_fingers_detected:
            if self.gesture_hold_start_time == 0:
                self.gesture_hold_start_time = time.time()

            elapsed = time.time() - self.gesture_hold_start_time
            self.current_hold_progress = min(1.0, elapsed / self.gesture_hold_seconds)

            if elapsed >= self.gesture_hold_seconds:
                self.gesture_hold_start_time = 0
                self.current_hold_progress = 0.0
                return True  # Hold duration reached!
        else:
            self.gesture_hold_start_time = 0
            self.current_hold_progress = 0.0

        return False

    def start_countdown(self):
        """Starts the 3-second countdown timer."""
        if self.state != self.STATE_COUNTDOWN:
            self.state = self.STATE_COUNTDOWN
            self.countdown_start_time = time.time()

    def cancel_countdown(self):
        """Cancels the countdown if explicitly requested."""
        self.state = self.STATE_STREAMING
        self.remaining_time = self.countdown_seconds

    def update_countdown(self):
        """Updates remaining countdown time. Returns True when countdown reaches 0 seconds."""
        if self.state != self.STATE_COUNTDOWN:
            return False

        elapsed = time.time() - self.countdown_start_time
        self.remaining_time = max(0.0, self.countdown_seconds - elapsed)

        if self.remaining_time <= 0:
            return True
        return False

    def trigger_capture(self, raw_frame):
        """Captures the full raw camera frame into memory (RAM) without writing to disk."""
        self.state = self.STATE_CAPTURED
        self.flash_start_time = time.time()
        self.captured_image = raw_frame.copy()
        print("\n[FULL FRAME CAPTURE] Photo captured and stored in memory (RAM)!")

    def retake(self):
        """Resets back to streaming state and clears previously captured RAM image."""
        self.state = self.STATE_STREAMING
        self.remaining_time = self.countdown_seconds
        self.captured_image = None
        self.gesture_hold_start_time = 0
        self.current_hold_progress = 0.0

    # ------------------------------------------------------------------ #
    #                    RENDERING HELPERS                                #
    # ------------------------------------------------------------------ #

    def _draw_glass_panel(self, frame, x1, y1, x2, y2, opacity=0.55, tint=None):
        """Draws a frosted-glass panel by blurring and tinting a region of the frame."""
        if tint is None:
            tint = self._CLR_PANEL

        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 <= x1 or y2 <= y1:
            return

        roi = frame[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(roi, (21, 21), 0)
        tint_layer = np.full_like(roi, tint, dtype=np.uint8)
        cv2.addWeighted(blurred, 1.0 - opacity, tint_layer, opacity, 0, frame[y1:y2, x1:x2])

    def _draw_ring_progress(self, frame, cx, cy, radius, progress, ring_color, bg_color=(40, 40, 45), thickness=5):
        """Draws a modern circular progress ring with anti-aliased arcs."""
        # Background ring
        cv2.circle(frame, (cx, cy), radius, bg_color, thickness, cv2.LINE_AA)
        # Progress arc
        if progress > 0:
            angle = int(360 * progress)
            cv2.ellipse(frame, (cx, cy), (radius, radius), 0, -90, -90 + angle, ring_color, thickness, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    #                    MAIN UI DRAW                                    #
    # ------------------------------------------------------------------ #

    def draw_ui(self, display_frame):
        """Renders modern UI overlays for all pre-puzzle states."""
        h, w = display_frame.shape[:2]
        self._anim_tick += 1

        # ── Top HUD Panel (glassmorphism) ──
        hud_h = 68
        self._draw_glass_panel(display_frame, 0, 0, w, hud_h, opacity=0.6)
        cv2.line(display_frame, (0, hud_h), (w, hud_h), self._CLR_ACCENT, 1)

        # App title (left)
        cv2.putText(display_frame, "FRAME2PUZZLE", (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, self._CLR_WHITE, 1, cv2.LINE_AA)

        # State indicator (left, second line)
        if self.state == self.STATE_STREAMING:
            state_label = "STREAMING"
            state_color = self._CLR_ACCENT
        elif self.state == self.STATE_COUNTDOWN:
            state_label = "COUNTDOWN"
            state_color = self._CLR_ORANGE
        else:
            state_label = "CAPTURED"
            state_color = self._CLR_SUCCESS

        # Status dot + label
        cv2.circle(display_frame, (24, 50), 4, state_color, -1, cv2.LINE_AA)
        cv2.putText(display_frame, state_label, (36, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, state_color, 1, cv2.LINE_AA)

        # ── Bottom Status Bar (glassmorphism) ──
        bot_h = 40
        bot_y = h - bot_h
        self._draw_glass_panel(display_frame, 0, bot_y, w, h, opacity=0.6)
        cv2.line(display_frame, (0, bot_y), (w, bot_y), (50, 50, 55), 1)

        # ── State-specific content ──

        # ============================
        # STREAMING STATE
        # ============================
        if self.state == self.STATE_STREAMING:
            if self.current_hold_progress > 0:
                # ── Gesture Hold Progress ──
                pct = int(self.current_hold_progress * 100)
                cx, cy = w // 2, h // 2

                # Frosted circle background
                circle_region_r = 72
                mask_y1 = max(0, cy - circle_region_r - 10)
                mask_y2 = min(h, cy + circle_region_r + 10)
                mask_x1 = max(0, cx - circle_region_r - 10)
                mask_x2 = min(w, cx + circle_region_r + 10)
                self._draw_glass_panel(display_frame, mask_x1, mask_y1, mask_x2, mask_y2, opacity=0.5)

                # Progress ring
                self._draw_ring_progress(display_frame, cx, cy, 58, self.current_hold_progress, self._CLR_ACCENT, thickness=4)

                # Inner circle
                overlay = display_frame.copy()
                cv2.circle(overlay, (cx, cy), 45, (20, 20, 25), -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)

                # Percentage text
                (tw, th), _ = cv2.getTextSize(f"{pct}%", cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cv2.putText(display_frame, f"{pct}%", (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, self._CLR_ACCENT_BRIGHT, 2, cv2.LINE_AA)

                # Label below ring
                label = "Holding gesture..."
                (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.putText(display_frame, label, (cx - lw // 2, cy + 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, self._CLR_TEXT_SEC, 1, cv2.LINE_AA)

                # Bottom bar: progress text
                cv2.putText(display_frame, f"Hold steady... {pct}%", (16, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_ACCENT, 1, cv2.LINE_AA)
            else:
                # ── Idle Streaming: Clean view ──
                pass

                # Bottom bar
                cv2.putText(display_frame, "Waiting for gesture input...", (16, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_TEXT_DIM, 1, cv2.LINE_AA)

        # ============================
        # COUNTDOWN STATE
        # ============================
        elif self.state == self.STATE_COUNTDOWN:
            count_num = int(np.ceil(self.remaining_time))
            if count_num < 1:
                count_num = 1

            cx, cy = w // 2, h // 2
            text_str = str(count_num)

            # 1. Background depth: blur camera feed slightly
            bg_blurred = cv2.GaussianBlur(display_frame, (25, 25), 0)
            dark_layer = np.full_like(display_frame, self._CLR_BG, dtype=np.uint8)
            cv2.addWeighted(bg_blurred, 0.35, dark_layer, 0.65, 0, display_frame)

            # 2. Central Glassmorphic Card Container
            card_r = 85
            cx1, cy1 = cx - card_r, cy - card_r
            cx2, cy2 = cx + card_r, cy + card_r
            self._draw_glass_panel(display_frame, cx1, cy1, cx2, cy2, opacity=0.55)

            # Smooth animated pulse for countdown ring & accent
            sub_sec_phase = self.remaining_time - math.floor(self.remaining_time)

            # 3. Outer Progress Ring (fills as countdown progresses)
            countdown_progress = 1.0 - (self.remaining_time / self.countdown_seconds)
            self._draw_ring_progress(display_frame, cx, cy, 68, countdown_progress, self._CLR_ACCENT, thickness=4)

            # 4. Countdown Number (glowing teal/cyan)
            font_scale = 2.4
            thickness = 4
            (tw, th), _ = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

            # Soft glow behind number
            glow_color = (
                int(self._CLR_ACCENT[0] * 0.4),
                int(self._CLR_ACCENT[1] * 0.4),
                int(self._CLR_ACCENT[2] * 0.4),
            )
            cv2.putText(display_frame, text_str, (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, glow_color, thickness + 4, cv2.LINE_AA)
            cv2.putText(display_frame, text_str, (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, self._CLR_WHITE, thickness, cv2.LINE_AA)

            # 5. Glass Pill Badge below container: "Get Ready"
            badge_y = cy + card_r + 28
            badge_w = 120
            self._draw_glass_panel(display_frame, cx - badge_w // 2, badge_y - 16, cx + badge_w // 2, badge_y + 12, opacity=0.6)
            cv2.rectangle(display_frame, (cx - badge_w // 2, badge_y - 16), (cx + badge_w // 2, badge_y + 12), self._CLR_ACCENT, 1)
            cv2.circle(display_frame, (cx - badge_w // 2 + 14, badge_y - 2), 3, self._CLR_ACCENT, -1, cv2.LINE_AA)

            cv2.putText(display_frame, "GET READY", (cx - badge_w // 2 + 24, badge_y + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_WHITE, 1, cv2.LINE_AA)

            # Bottom bar hint
            cv2.putText(display_frame, f"Capturing in {count_num}...", (16, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_ACCENT, 1, cv2.LINE_AA)

        # ============================
        # CAPTURED STATE
        # ============================
        elif self.state == self.STATE_CAPTURED:
            # Shutter flash effect
            if time.time() - self.flash_start_time < self.flash_duration:
                flash_overlay = np.full_like(display_frame, 255)
                alpha = 1.0 - ((time.time() - self.flash_start_time) / self.flash_duration)
                cv2.addWeighted(flash_overlay, alpha, display_frame, 1 - alpha, 0, display_frame)
                return display_frame

            # ── Modern Captured Photo Preview Card ──
            if self.captured_image is not None:
                preview_img = self.captured_image
                ph, pw = preview_img.shape[:2]
                max_size = 240
                scale = min(max_size / pw, max_size / ph)
                nw, nh = int(pw * scale), int(ph * scale)
                resized = cv2.resize(preview_img, (nw, nh))

                margin = 24
                px1 = w - nw - margin
                py1 = hud_h + 20
                px2 = px1 + nw
                py2 = py1 + nh

                # Drop shadow
                soff = 8
                cv2.rectangle(display_frame, (px1 + soff, py1 + soff), (px2 + soff, py2 + soff), (8, 8, 10), -1)

                # Preview image frame
                display_frame[py1:py2, px1:px2] = resized

                # Sleek mint border
                cv2.rectangle(display_frame, (px1, py1), (px2, py2), self._CLR_SUCCESS, 2)

                # Glass pill badge label above preview
                self._draw_glass_panel(display_frame, px1, py1 - 28, px1 + 115, py1 - 4, opacity=0.7)
                cv2.rectangle(display_frame, (px1, py1 - 28), (px1 + 115, py1 - 4), self._CLR_SUCCESS, 1)
                cv2.circle(display_frame, (px1 + 12, py1 - 16), 3, self._CLR_SUCCESS, -1, cv2.LINE_AA)
                cv2.putText(display_frame, "Photo Preview", (px1 + 22, py1 - 11),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, self._CLR_WHITE, 1, cv2.LINE_AA)

            # ── Action Cards (left side) ──
            card_x = 24
            card_y = hud_h + 30

            # Card 1: Start Puzzle
            card_w, card_h = 260, 65
            self._draw_glass_panel(display_frame, card_x, card_y, card_x + card_w, card_y + card_h, opacity=0.5)
            cv2.rectangle(display_frame, (card_x, card_y), (card_x + card_w, card_y + card_h), self._CLR_ACCENT, 1)

            # Pulse animation on the start card
            pulse = (math.sin(self._anim_tick * 0.06) + 1) / 2
            pulse_color = (
                int(self._CLR_ACCENT[0] * (0.6 + 0.4 * pulse)),
                int(self._CLR_ACCENT[1] * (0.6 + 0.4 * pulse)),
                int(self._CLR_ACCENT[2] * (0.6 + 0.4 * pulse)),
            )

            cv2.putText(display_frame, "Start Puzzle", (card_x + 14, card_y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, pulse_color, 1, cv2.LINE_AA)
            cv2.putText(display_frame, "GRAB gesture  |  SPACE key", (card_x + 14, card_y + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, self._CLR_TEXT_DIM, 1, cv2.LINE_AA)

            # Card 2: Retake
            card_y2 = card_y + card_h + 12
            self._draw_glass_panel(display_frame, card_x, card_y2, card_x + card_w, card_y2 + card_h, opacity=0.5)
            cv2.rectangle(display_frame, (card_x, card_y2), (card_x + card_w, card_y2 + card_h), (50, 50, 55), 1)

            cv2.putText(display_frame, "Retake Photo", (card_x + 14, card_y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self._CLR_TEXT_SEC, 1, cv2.LINE_AA)
            cv2.putText(display_frame, "OPEN PALM gesture  |  R key", (card_x + 14, card_y2 + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, self._CLR_TEXT_DIM, 1, cv2.LINE_AA)

            # Bottom bar
            cv2.putText(display_frame, "Photo ready. Choose an action.", (16, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_SUCCESS, 1, cv2.LINE_AA)

        # Bottom bar: keyboard shortcut hint (right side, all states)
        shortcut = "[Q] Quit  [R] Retake"
        (sw, _), _ = cv2.getTextSize(shortcut, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.putText(display_frame, shortcut, (w - sw - 16, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, self._CLR_TEXT_DIM, 1, cv2.LINE_AA)

        return display_frame
