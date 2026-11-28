import random
import math
import time
import cv2
import numpy as np


class PuzzlePiece:
    """Represents an individual puzzle piece slice."""

    def __init__(self, piece_id, correct_row, correct_col, image_slice):
        self.piece_id = piece_id
        self.correct_row = correct_row
        self.correct_col = correct_col

        self.current_row = correct_row
        self.current_col = correct_col

        self.image_slice = image_slice
        self.is_placed = False

        # Screen bounding box coordinates (x1, y1, x2, y2)
        self.bounds = (0, 0, 0, 0)


class PuzzleManager:
    """Manages puzzle generation, shuffling, grid rendering, drag interaction, timer, score, and animations."""

    def __init__(self, rows=3, cols=3):
        self.rows = rows
        self.cols = cols
        self.num_pieces = rows * cols

        self.pieces = []
        self.grid_slots = []  # Target grid slot positions on screen
        self.is_generated = False
        self.is_solved = False

        # Board layout dimensions on screen
        self.board_x = 0
        self.board_y = 0
        self.board_w = 0
        self.board_h = 0
        self.cell_w = 0
        self.cell_h = 0

        # --- Phase 6: Drag Interaction State ---
        self.dragged_piece = None       # Currently grabbed PuzzlePiece reference
        self.drag_cursor_x = 0          # Current grab cursor X on screen
        self.drag_cursor_y = 0          # Current grab cursor Y on screen
        self.drag_origin_row = -1       # Row where the piece was picked up from
        self.drag_origin_col = -1       # Col where the piece was picked up from
        self.hover_slot = (-1, -1)      # Grid slot (row, col) currently hovered by drag cursor

        # --- Phase 7: Timer & Score ---
        self.start_time = None
        self.elapsed_time = 0.0
        self.final_time = 0.0
        self.move_count = 0

        # --- Phase 7: Animation State ---
        self.swap_flash_alpha = 0.0     # White flash overlay on swap (decays per frame)
        self.solved_anim_tick = 0       # Frame counter for solved celebration pulse

    # ------------------------------------------------------------------ #
    #                    PUZZLE GENERATION & SHUFFLE                      #
    # ------------------------------------------------------------------ #

    def generate_puzzle(self, image):
        """Splits the input image into grid pieces and shuffles their initial grid positions."""
        img_h, img_w = image.shape[:2]

        self.pieces = []
        piece_h = img_h // self.rows
        piece_w = img_w // self.cols

        # 1. Slice image into pieces
        piece_id = 0
        for r in range(self.rows):
            for c in range(self.cols):
                y1, y2 = r * piece_h, (r + 1) * piece_h
                x1, x2 = c * piece_w, (c + 1) * piece_w

                slice_img = image[y1:y2, x1:x2].copy()
                piece = PuzzlePiece(piece_id, r, c, slice_img)
                self.pieces.append(piece)
                piece_id += 1

        # 2. Shuffle piece positions
        self.shuffle_puzzle()
        self.is_generated = True
        self.is_solved = False

        # Reset drag state on new puzzle
        self.dragged_piece = None
        self.hover_slot = (-1, -1)

        # Reset timer & score
        self.start_time = time.time()
        self.elapsed_time = 0.0
        self.final_time = 0.0
        self.move_count = 0

        # Reset animations
        self.swap_flash_alpha = 0.0
        self.solved_anim_tick = 0

        print(f"\n[PUZZLE ENGINE] Puzzle successfully generated ({self.rows}x{self.cols} = {self.num_pieces} pieces) and shuffled!")

    def shuffle_puzzle(self):
        """Shuffles the current grid positions of all puzzle pieces."""
        grid_positions = [(r, c) for r in range(self.rows) for c in range(self.cols)]

        # Ensure initial state is shuffled (not already solved)
        while True:
            shuffled_positions = grid_positions.copy()
            random.shuffle(shuffled_positions)

            # Check if at least some pieces are moved
            mismatches = sum(
                1 for i, pos in enumerate(shuffled_positions)
                if pos != (self.pieces[i].correct_row, self.pieces[i].correct_col)
            )
            if mismatches >= (self.num_pieces // 2):
                break

        for i, piece in enumerate(self.pieces):
            piece.current_row, piece.current_col = shuffled_positions[i]
            piece.is_placed = (piece.current_row == piece.correct_row) and (piece.current_col == piece.correct_col)

    # ------------------------------------------------------------------ #
    #                     TIMER & SCORE                                   #
    # ------------------------------------------------------------------ #

    def update_timer(self):
        """Updates the elapsed time if the puzzle is not yet solved."""
        if self.start_time is not None and not self.is_solved:
            self.elapsed_time = time.time() - self.start_time

    def get_time_str(self, t=None):
        """Formats a time value (seconds) as MM:SS string."""
        if t is None:
            t = self.elapsed_time
        minutes = int(t) // 60
        seconds = int(t) % 60
        return f"{minutes:02d}:{seconds:02d}"

    # ------------------------------------------------------------------ #
    #                         BOARD LAYOUT                                #
    # ------------------------------------------------------------------ #

    def calculate_board_layout(self, frame_w, frame_h):
        """Calculates board grid coordinates and cell dimensions on screen."""
        margin_top = 110
        margin_bottom = 55
        available_h = frame_h - margin_top - margin_bottom
        available_w = frame_w - 60

        cell_size = min(available_w // self.cols, available_h // self.rows)
        self.cell_w = cell_size
        self.cell_h = cell_size

        self.board_w = self.cell_w * self.cols
        self.board_h = self.cell_h * self.rows
        self.board_x = (frame_w - self.board_w) // 2
        self.board_y = margin_top + (available_h - self.board_h) // 2

        # Update target grid slot bounds
        self.grid_slots = []
        for r in range(self.rows):
            row_slots = []
            for c in range(self.cols):
                sx1 = self.board_x + c * self.cell_w
                sy1 = self.board_y + r * self.cell_h
                sx2 = sx1 + self.cell_w
                sy2 = sy1 + self.cell_h
                row_slots.append((sx1, sy1, sx2, sy2))
            self.grid_slots.append(row_slots)

    def check_solved(self):
        """Evaluates whether all pieces are placed in their correct target grid slots."""
        solved_count = 0
        for piece in self.pieces:
            if piece.current_row == piece.correct_row and piece.current_col == piece.correct_col:
                piece.is_placed = True
                solved_count += 1
            else:
                piece.is_placed = False

        self.is_solved = (solved_count == self.num_pieces)
        return self.is_solved, solved_count

    # ------------------------------------------------------------------ #
    #               PHASE 6: DRAG, SNAP & COLLISION SWAP                 #
    # ------------------------------------------------------------------ #

    def _get_piece_at_grid(self, row, col):
        """Returns the PuzzlePiece currently occupying the given grid slot, or None."""
        for piece in self.pieces:
            if piece.current_row == row and piece.current_col == col:
                return piece
        return None

    def _get_piece_at_screen(self, sx, sy):
        """Returns the PuzzlePiece whose on-screen bounding box contains the point (sx, sy)."""
        for piece in self.pieces:
            x1, y1, x2, y2 = piece.bounds
            if x1 <= sx <= x2 and y1 <= sy <= y2:
                return piece
        return None

    def _screen_to_grid(self, sx, sy):
        """Converts screen coordinates to the nearest grid slot (row, col). Returns (-1,-1) if off-grid."""
        if not self.grid_slots:
            return -1, -1

        for r in range(self.rows):
            for c in range(self.cols):
                gx1, gy1, gx2, gy2 = self.grid_slots[r][c]
                if gx1 <= sx <= gx2 and gy1 <= sy <= gy2:
                    return r, c
        return -1, -1

    def handle_grab_start(self, cursor_x, cursor_y):
        """Called when a GRAB gesture begins. Picks up the tile under the cursor.

        Args:
            cursor_x: Grab center X in screen coordinates.
            cursor_y: Grab center Y in screen coordinates.
        """
        if self.is_solved or self.dragged_piece is not None:
            return

        target_piece = self._get_piece_at_screen(cursor_x, cursor_y)
        if target_piece is None:
            return

        self.dragged_piece = target_piece
        self.drag_origin_row = target_piece.current_row
        self.drag_origin_col = target_piece.current_col
        self.drag_cursor_x = cursor_x
        self.drag_cursor_y = cursor_y

        print(f"[DRAG] Picked up piece #{target_piece.piece_id + 1} from grid ({target_piece.current_row},{target_piece.current_col})")

    def handle_grab_move(self, cursor_x, cursor_y):
        """Called every frame while GRAB is held. Updates the dragged tile position.

        Args:
            cursor_x: Current grab center X in screen coordinates.
            cursor_y: Current grab center Y in screen coordinates.
        """
        if self.dragged_piece is None:
            return

        self.drag_cursor_x = cursor_x
        self.drag_cursor_y = cursor_y

        # Determine which grid slot the cursor is currently hovering over
        self.hover_slot = self._screen_to_grid(cursor_x, cursor_y)

    def handle_grab_release(self):
        """Called when the GRAB gesture ends. Snaps the tile to the nearest grid slot and swaps if occupied.

        Returns:
            True if a swap was performed, False otherwise.
        """
        if self.dragged_piece is None:
            return False

        piece = self.dragged_piece
        target_row, target_col = self._screen_to_grid(self.drag_cursor_x, self.drag_cursor_y)

        did_swap = False

        # Valid drop target: within grid bounds
        if target_row >= 0 and target_col >= 0:
            # Check if different from origin slot
            if target_row != self.drag_origin_row or target_col != self.drag_origin_col:
                # Collision Check: find the piece occupying the target slot
                occupant = self._get_piece_at_grid(target_row, target_col)

                if occupant is not None:
                    # SWAP: move occupant to the dragged piece's origin slot
                    occupant.current_row = self.drag_origin_row
                    occupant.current_col = self.drag_origin_col
                    print(f"[SWAP] Piece #{occupant.piece_id + 1} moved to ({self.drag_origin_row},{self.drag_origin_col})")

                # Snap dragged piece to target slot
                piece.current_row = target_row
                piece.current_col = target_col
                did_swap = True

                # Phase 7: Increment move counter and trigger swap flash
                self.move_count += 1
                self.swap_flash_alpha = 0.5

                print(f"[SNAP] Piece #{piece.piece_id + 1} placed at ({target_row},{target_col}) | Move #{self.move_count}")
            else:
                # Dropped on origin — snap back, no swap
                print(f"[SNAP] Piece #{piece.piece_id + 1} returned to origin ({self.drag_origin_row},{self.drag_origin_col})")
        else:
            # Off-grid drop — snap back to origin
            print(f"[SNAP] Off-grid drop. Piece #{piece.piece_id + 1} returned to origin.")

        # Reset drag state
        self.dragged_piece = None
        self.hover_slot = (-1, -1)
        self.drag_origin_row = -1
        self.drag_origin_col = -1

        # Re-evaluate solved state after potential swap
        self.check_solved()
        if self.is_solved:
            self.final_time = self.elapsed_time
            print(f"\n[PUZZLE ENGINE] *** PUZZLE SOLVED! Time: {self.get_time_str(self.final_time)} | Moves: {self.move_count} ***")

        return did_swap

    # ------------------------------------------------------------------ #
    #                    RENDERING HELPERS                                #
    # ------------------------------------------------------------------ #

    # Modern color palette (BGR format)
    _CLR_BG_DARK = (18, 18, 22)
    _CLR_PANEL = (30, 30, 38)
    _CLR_ACCENT = (210, 190, 0)       # Teal/Cyan accent
    _CLR_ACCENT_DIM = (120, 110, 0)
    _CLR_SUCCESS = (130, 230, 80)     # Soft mint green
    _CLR_SUCCESS_DIM = (60, 100, 40)
    _CLR_WHITE = (255, 255, 255)
    _CLR_TEXT_SEC = (160, 160, 165)
    _CLR_TEXT_DIM = (100, 100, 105)
    _CLR_ORANGE = (60, 160, 255)      # Warm amber for hover
    _CLR_BORDER = (60, 60, 68)
    _PIECE_GAP = 0                    # Seamless puzzle pieces without gaps

    def _draw_glass_panel(self, frame, x1, y1, x2, y2, opacity=0.55, tint=None):
        """Draws a frosted-glass panel by blurring and tinting a region of the frame."""
        if tint is None:
            tint = self._CLR_PANEL

        # Clamp to frame bounds
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 <= x1 or y2 <= y1:
            return

        roi = frame[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(roi, (21, 21), 0)
        tint_layer = np.full_like(roi, tint, dtype=np.uint8)
        cv2.addWeighted(blurred, 1.0 - opacity, tint_layer, opacity, 0, frame[y1:y2, x1:x2])

    # ------------------------------------------------------------------ #
    #                           RENDERING                                #
    # ------------------------------------------------------------------ #

    def render_puzzle(self, display_frame, fps=0):
        """Renders the full puzzle UI with modern glassmorphism aesthetic."""
        if not self.is_generated:
            return display_frame

        # Update timer each frame
        self.update_timer()

        h, w = display_frame.shape[:2]
        self.calculate_board_layout(w, h)
        gap = self._PIECE_GAP

        # ── 0. Background: blur camera feed for depth ──
        bg_blurred = cv2.GaussianBlur(display_frame, (31, 31), 0)
        dark_layer = np.full_like(display_frame, self._CLR_BG_DARK, dtype=np.uint8)
        cv2.addWeighted(bg_blurred, 0.25, dark_layer, 0.75, 0, display_frame)

        # ── 1. Board Shadow + Background ──
        shadow_off = 8
        cv2.rectangle(
            display_frame,
            (self.board_x - 2 + shadow_off, self.board_y - 2 + shadow_off),
            (self.board_x + self.board_w + 2 + shadow_off, self.board_y + self.board_h + 2 + shadow_off),
            (10, 10, 10), -1,
        )
        # Board fill
        cv2.rectangle(
            display_frame,
            (self.board_x - 2, self.board_y - 2),
            (self.board_x + self.board_w + 2, self.board_y + self.board_h + 2),
            (35, 35, 40), -1,
        )

        # Board border (animated pulse when solved)
        if self.is_solved:
            self.solved_anim_tick += 1
            pulse = (math.sin(self.solved_anim_tick * 0.08) + 1) / 2
            b_color = (
                int(130 * (1 - pulse) + 60 * pulse),
                int(230 * (1 - pulse) + 215 * pulse),
                int(80 * (1 - pulse) + 255 * pulse),
            )
        else:
            b_color = self._CLR_BORDER
        cv2.rectangle(
            display_frame,
            (self.board_x - 2, self.board_y - 2),
            (self.board_x + self.board_w + 2, self.board_y + self.board_h + 2),
            b_color, 2,
        )

        # ── 2. Hover highlight (when dragging) ──
        if self.dragged_piece is not None and self.hover_slot != (-1, -1):
            hr, hc = self.hover_slot
            hx1, hy1, hx2, hy2 = self.grid_slots[hr][hc]
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), self._CLR_ORANGE, -1)
            cv2.addWeighted(overlay, 0.2, display_frame, 0.8, 0, display_frame)

        # ── 3. Render stationary pieces (seamless borderless) ──
        for piece in self.pieces:
            if piece is self.dragged_piece:
                continue

            r, c = piece.current_row, piece.current_col
            sx1, sy1, sx2, sy2 = self.grid_slots[r][c]

            px1, py1 = sx1, sy1
            px2, py2 = sx2, sy2
            pw, ph_cell = px2 - px1, py2 - py1

            if pw <= 0 or ph_cell <= 0:
                continue

            piece_img = cv2.resize(piece.image_slice, (pw, ph_cell))
            display_frame[py1:py2, px1:px2] = piece_img

            # Store screen bounding box for interaction
            piece.bounds = (sx1, sy1, sx2, sy2)

            # Correct placement: soft green tint overlay
            if piece.is_placed and not self.is_solved:
                tint_roi = display_frame[py1:py2, px1:px2].copy()
                green_tint = np.zeros_like(tint_roi)
                green_tint[:, :] = (0, 50, 0)
                cv2.addWeighted(tint_roi, 0.85, green_tint, 0.15, 0, display_frame[py1:py2, px1:px2])

        # ── 4. Render dragged piece (floating on top layer) ──
        if self.dragged_piece is not None:
            dp = self.dragged_piece
            pw_drag = self.cell_w
            ph_drag = self.cell_h
            piece_img = cv2.resize(dp.image_slice, (pw_drag, ph_drag))

            half_w = pw_drag // 2
            half_h = ph_drag // 2
            dx1 = self.drag_cursor_x - half_w
            dy1 = self.drag_cursor_y - half_h
            dx2 = dx1 + pw_drag
            dy2 = dy1 + ph_drag

            src_x1 = max(0, -dx1)
            src_y1 = max(0, -dy1)
            src_x2 = pw_drag - max(0, dx2 - w)
            src_y2 = ph_drag - max(0, dy2 - h)
            dst_x1 = max(0, dx1)
            dst_y1 = max(0, dy1)
            dst_x2 = min(w, dx2)
            dst_y2 = min(h, dy2)

            if dst_x2 > dst_x1 and dst_y2 > dst_y1:
                # Shadow
                soff = 10
                cv2.rectangle(display_frame, (dst_x1 + soff, dst_y1 + soff), (dst_x2 + soff, dst_y2 + soff), (8, 8, 8), -1)

                # Piece image
                display_frame[dst_y1:dst_y2, dst_x1:dst_x2] = piece_img[src_y1:src_y2, src_x1:src_x2]

                # Active border highlight for grabbed tile
                cv2.rectangle(display_frame, (dst_x1, dst_y1), (dst_x2, dst_y2), self._CLR_ACCENT, 2)

            # Origin slot placeholder
            or_x1, or_y1, or_x2, or_y2 = self.grid_slots[self.drag_origin_row][self.drag_origin_col]
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (or_x1, or_y1), (or_x2, or_y2), (40, 40, 45), -1)
            cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
            cv2.rectangle(display_frame, (or_x1, or_y1), (or_x2, or_y2), self._CLR_ACCENT_DIM, 1)

            dp.bounds = (dx1, dy1, dx2, dy2)

        # ── 5. Swap Flash ──
        if self.swap_flash_alpha > 0:
            flash = np.full_like(display_frame, 255)
            cv2.addWeighted(flash, self.swap_flash_alpha * 0.2, display_frame, 1.0, 0, display_frame)
            self.swap_flash_alpha = max(0, self.swap_flash_alpha - 0.04)

        # ── 6. Top HUD Panel (glassmorphism) ──
        _, solved_count = self.check_solved()
        hud_h = 68
        self._draw_glass_panel(display_frame, 0, 0, w, hud_h, opacity=0.6)

        # Accent line at bottom of HUD
        accent = self._CLR_SUCCESS if self.is_solved else self._CLR_ACCENT
        cv2.line(display_frame, (0, hud_h), (w, hud_h), accent, 1)

        # Progress bar (thin, integrated with accent line)
        prog_y = hud_h + 1
        prog_h = 3
        progress = solved_count / self.num_pieces if self.num_pieces > 0 else 0
        bar_w = int(w * progress)
        cv2.rectangle(display_frame, (0, prog_y), (w, prog_y + prog_h), (25, 25, 30), -1)
        if bar_w > 0:
            cv2.rectangle(display_frame, (0, prog_y), (bar_w, prog_y + prog_h), accent, -1)

        display_time = self.get_time_str(self.final_time if self.is_solved else self.elapsed_time)

        if self.is_solved:
            # ── Solved HUD ──
            cv2.putText(display_frame, "FRAME2PUZZLE", (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, self._CLR_WHITE, 1, cv2.LINE_AA)

            # Status dot + label
            cv2.circle(display_frame, (24, 50), 4, self._CLR_SUCCESS, -1, cv2.LINE_AA)
            cv2.putText(display_frame, f"PUZZLE COMPLETE  ·  {self.move_count} moves  ·  Time: {display_time}", (36, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_SUCCESS, 1, cv2.LINE_AA)
        else:
            # ── Playing HUD ──
            # Left: App title
            cv2.putText(display_frame, "FRAME2PUZZLE", (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, self._CLR_WHITE, 1, cv2.LINE_AA)

            # Left second line: Status indicator dot + Moves
            status_color = self._CLR_ORANGE if self.dragged_piece is not None else self._CLR_ACCENT
            status_text = "DRAGGING" if self.dragged_piece is not None else f"{solved_count}/{self.num_pieces} PIECES"
            cv2.circle(display_frame, (24, 50), 4, status_color, -1, cv2.LINE_AA)
            cv2.putText(display_frame, f"{status_text}  ·  {self.move_count} Moves", (36, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_TEXT_SEC, 1, cv2.LINE_AA)

            # Right: Large timer
            (tw, th), _ = cv2.getTextSize(display_time, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.putText(display_frame, display_time, (w - tw - 16, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, self._CLR_ACCENT, 2, cv2.LINE_AA)

            # Timer sub-label
            label = "TIME"
            (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
            cv2.putText(display_frame, label, (w - lw - 16, 53),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, self._CLR_TEXT_DIM, 1, cv2.LINE_AA)

        # ── 7. Bottom Status Bar (glassmorphism) ──
        bot_h = 40
        bot_y = h - bot_h
        self._draw_glass_panel(display_frame, 0, bot_y, w, h, opacity=0.6)
        cv2.line(display_frame, (0, bot_y), (w, bot_y), (50, 50, 55), 1)

        # Hint text (left)
        if self.is_solved:
            hint = "Congratulations! Press [R] to play again."
        elif self.dragged_piece is not None:
            hint = "Move to target slot, release to swap"
        else:
            hint = "Use GRAB gesture to pick and swap pieces"
        cv2.putText(display_frame, hint, (16, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, self._CLR_TEXT_SEC, 1, cv2.LINE_AA)

        # Keyboard shortcuts (right)
        shortcut = "[Q] Quit  [R] Restart"
        (sw, _), _ = cv2.getTextSize(shortcut, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.putText(display_frame, shortcut, (w - sw - 16, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, self._CLR_TEXT_DIM, 1, cv2.LINE_AA)

        return display_frame
