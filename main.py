"""
Highway Dodge — Hand-Gesture Controlled 3-Lane Car Game
────────────────────────────────────────────────────────
Controls : move index finger left / right to steer
           open palm (4+ fingers extended) → start / restart
Quit     : press Q
"""

import sys
import time
import random
import numpy as np

try:
    import cv2
except ImportError:
    print("OpenCV not found.  Install with:  pip install opencv-python")
    sys.exit(1)

try:
    import mediapipe as mp
except ImportError:
    print("MediaPipe not found.  Install with:  pip install mediapipe")
    sys.exit(1)

# ── Constants ──────────────────────────────────────────────────────────────────
GAME_W, GAME_H = 450, 700          # game canvas size (px)
CAM_W,  CAM_H  = 450, 700          # camera panel size (px)
WIN_W,  WIN_H  = GAME_W + CAM_W, GAME_H   # combined window

INITIAL_SPEED           = 4
SPEED_INCREMENT         = 0.002    # pixels/frame added each frame
OBSTACLE_SPAWN_INTERVAL = 80       # baseline frames between spawns
MIN_SPAWN_INTERVAL      = 30       # hardest spawn rate (frames)
LANE_LERP               = 0.15     # fraction of distance closed per frame
LIVES                   = 3

# Road geometry
ROAD_LEFT  = 55
ROAD_RIGHT = GAME_W - 55
ROAD_W     = ROAD_RIGHT - ROAD_LEFT
LANE_W     = ROAD_W // 3           # width of each of the 3 lanes


def lane_center_x(lane: int) -> int:
    """Return the pixel x-centre for lane 1 / 2 / 3."""
    return ROAD_LEFT + (lane - 1) * LANE_W + LANE_W // 2


# ── Hand Lane Detector ─────────────────────────────────────────────────────────
class HandLaneDetector:
    """
    Wraps MediaPipe Hands.
    · process(frame) → annotated_frame, lane|None
      Runs inference once per frame, caches the landmarks.
    · detect_open_palm() → bool
      Reuses cached landmarks — no second MediaPipe call.
    """

    # BGR tints for the three camera-panel lane zones
    _ZONE_BGR = [(200, 80, 30), (30, 160, 30), (30, 80, 200)]

    def __init__(self):
        self.mp_hands  = mp.solutions.hands
        self.mp_draw   = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.hands     = self.mp_hands.Hands(
            static_image_mode        = False,
            max_num_hands            = 1,
            min_detection_confidence = 0.70,
            min_tracking_confidence  = 0.50,
        )
        self._landmarks    = None   # cached from the most-recent process() call
        self._last_hand_ts = time.time()

    def process(self, frame: np.ndarray):
        """
        Annotate the (already-mirrored) camera panel.
        Returns (annotated_frame, finger_x_norm | None) where finger_x_norm
        is the index-finger tip's normalised x position in [0.0, 1.0].
        The caller maps this directly to road coordinates so the car follows
        the finger continuously rather than snapping between three zones.
        """
        h, w = frame.shape[:2]
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        out = frame.copy()

        # Draw faint lane-zone tint across the whole panel (visual reference only)
        for i, color in enumerate(self._ZONE_BGR):
            x1, x2 = i * (w // 3), (i + 1) * (w // 3)
            ov = out.copy()
            cv2.rectangle(ov, (x1, 0), (x2, h), color, -1)
            cv2.addWeighted(ov, 0.08, out, 0.92, 0, out)

        finger_x = None   # normalised 0.0 (left) – 1.0 (right); None = no hand

        if results.multi_hand_landmarks:
            self._last_hand_ts = time.time()
            hand_lm            = results.multi_hand_landmarks[0]
            self._landmarks    = hand_lm   # cache for detect_open_palm()

            # Draw the full hand skeleton
            self.mp_draw.draw_landmarks(
                out, hand_lm,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style(),
            )

            # Index-finger tip = landmark 8.
            # MediaPipe already gives a normalised x in [0, 1]; we use it
            # directly so the car's position tracks the finger continuously.
            tip    = hand_lm.landmark[8]
            tip_x  = int(tip.x * w)
            tip_y  = int(tip.y * h)
            finger_x = tip.x   # the raw value passed to PlayerCar

            # Highlight whichever visual zone the finger is currently over
            zone = 0 if tip_x < w // 3 else (1 if tip_x < 2 * w // 3 else 2)
            ax1  = zone * (w // 3)
            ax2  = (zone + 1) * (w // 3)
            ov2  = out.copy()
            cv2.rectangle(ov2, (ax1, 0), (ax2, h), self._ZONE_BGR[zone], -1)
            cv2.addWeighted(ov2, 0.22, out, 0.78, 0, out)

            # Fingertip indicator — large dot so it's easy to see
            cv2.circle(out, (tip_x, tip_y), 14, (0, 255, 255), -1)
            cv2.circle(out, (tip_x, tip_y), 14, (0,   0,   0),  2)

            # Vertical crosshair line from tip to bottom for precise aiming
            cv2.line(out, (tip_x, tip_y + 16), (tip_x, h), (0, 255, 255), 1)

            cv2.putText(out, f"LANE {zone + 1}", (ax1 + 8, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2)
        else:
            self._landmarks = None
            if time.time() - self._last_hand_ts > 1.5:
                cv2.putText(out, "No hand detected",
                            (w // 2 - 108, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 255), 2)

        # Vertical zone dividers
        for div in [w // 3, 2 * w // 3]:
            cv2.line(out, (div, 0), (div, h), (255, 255, 255), 1)

        return out, finger_x

    def detect_open_palm(self) -> bool:
        """
        Returns True when at least 4 of the 4 non-thumb fingers are extended
        (tip.y < pip.y in image coordinates = tip is above the PIP joint).
        Uses the landmark cache from process() — zero additional inference cost.
        """
        if self._landmarks is None:
            return False
        lm   = self._landmarks.landmark
        tips = [8, 12, 16, 20]   # index → pinky tip landmark ids
        pips = [6, 10, 14, 18]   # corresponding PIP joint ids
        extended = sum(1 for t, p in zip(tips, pips) if lm[t].y < lm[p].y)
        return extended >= 4


# ── Road ───────────────────────────────────────────────────────────────────────
class Road:
    DASH_LEN = 38
    DASH_GAP = 28

    def __init__(self):
        self.offset = 0.0   # scrolls downward; wraps at DASH_LEN + DASH_GAP

    def update(self, speed: float):
        # Each frame advance the phase of the dash pattern to simulate forward motion
        self.offset = (self.offset + speed) % (self.DASH_LEN + self.DASH_GAP)

    def render(self, canvas: np.ndarray):
        h, w = canvas.shape[:2]

        # Grass (fills the entire canvas, road is painted on top)
        canvas[:] = (34, 90, 34)

        # Asphalt road surface between the edge lines
        cv2.rectangle(canvas, (ROAD_LEFT, 0), (ROAD_RIGHT, h), (62, 62, 62), -1)

        # Scrolling dashed lane separators (between lanes 1-2 and 2-3)
        period = self.DASH_LEN + self.DASH_GAP
        for i in [1, 2]:
            x = ROAD_LEFT + i * LANE_W
            # Start one period above the top so the pattern enters from offscreen
            y = self.offset - period
            while y < h + self.DASH_LEN:
                y1 = max(0, int(y))
                y2 = min(h, int(y + self.DASH_LEN))
                cv2.line(canvas, (x, y1), (x, y2), (210, 210, 210), 2)
                y += period

        # Solid white edge markings
        cv2.line(canvas, (ROAD_LEFT,  0), (ROAD_LEFT,  h), (220, 220, 220), 3)
        cv2.line(canvas, (ROAD_RIGHT, 0), (ROAD_RIGHT, h), (220, 220, 220), 3)


# ── Player Car ─────────────────────────────────────────────────────────────────
class PlayerCar:
    W, H = 36, 60   # visual size in pixels

    def __init__(self):
        self.x         = float(lane_center_x(2))   # current pixel x (float for lerp)
        self.target_x  = float(lane_center_x(2))   # destination pixel x
        self.y         = int(GAME_H * 0.80)
        self.inv_until = 0.0   # UNIX timestamp when invincibility expires

    @property
    def current_lane(self) -> int:
        """Nearest lane (1–3) based on current x position — used by the HUD."""
        rel = self.x - ROAD_LEFT
        return max(1, min(3, int(rel // LANE_W) + 1))

    def update(self, finger_x_norm: float | None):
        if finger_x_norm is not None:
            # Map normalised finger x (0.0–1.0) to a road pixel x, then clamp
            # so the car body stays fully within the road boundaries.
            road_x = ROAD_LEFT + finger_x_norm * ROAD_W
            half_w = self.W // 2
            self.target_x = max(float(ROAD_LEFT + half_w),
                                min(float(ROAD_RIGHT - half_w), road_x))
        # Lerp: close LANE_LERP of the remaining gap every frame.
        # Smooth enough to avoid jarring snaps; fast enough to feel responsive.
        self.x += (self.target_x - self.x) * LANE_LERP

    def get_rect(self) -> tuple[int, int, int, int]:
        """Hitbox inset by 5 px per side so marginal overlaps don't feel unfair."""
        m  = 5
        hw = self.W // 2 - m
        hh = self.H // 2 - m
        cx = int(self.x)
        return (cx - hw, self.y - hh, cx + hw, self.y + hh)

    def render(self, canvas: np.ndarray):
        # Blink (skip alternate 100 ms slots) while invincible after a hit
        if time.time() < self.inv_until and int(time.time() * 10) % 2:
            return

        cx, cy = int(self.x), self.y
        hw, hh = self.W // 2, self.H // 2

        # Body — bright blue in BGR (B=210, G=90, R=20)
        cv2.rectangle(canvas, (cx - hw, cy - hh), (cx + hw, cy + hh),
                      (210, 90, 20), -1)

        # Front windshield (top = front; car is travelling upward)
        cv2.rectangle(canvas,
                      (cx - hw + 5, cy - hh + 6),
                      (cx + hw - 5, cy - hh + 24),
                      (200, 230, 255), -1)

        # Rear windshield
        cv2.rectangle(canvas,
                      (cx - hw + 5, cy + hh - 22),
                      (cx + hw - 5, cy + hh -  6),
                      (170, 210, 240), -1)

        # Headlights (yellow-white) at top
        for lx in [cx - hw + 2, cx + hw - 11]:
            cv2.rectangle(canvas, (lx, cy - hh + 1), (lx + 9, cy - hh + 6),
                          (0, 230, 255), -1)

        # Taillights (red) at bottom
        for lx in [cx - hw + 2, cx + hw - 11]:
            cv2.rectangle(canvas, (lx, cy + hh - 6), (lx + 9, cy + hh - 1),
                          (0, 0, 220), -1)

        # Wheels (four corners)
        ww, wh, wc = 6, 12, (20, 20, 20)
        for wx, wy in [
            (cx - hw - 4, cy - hh +  8),
            (cx + hw - 2, cy - hh +  8),
            (cx - hw - 4, cy + hh - 8 - wh),
            (cx + hw - 2, cy + hh - 8 - wh),
        ]:
            cv2.rectangle(canvas, (wx, wy), (wx + ww, wy + wh), wc, -1)

        # Central racing stripe
        cv2.rectangle(canvas, (cx - 2, cy - hh + 2), (cx + 2, cy + hh - 2),
                      (255, 150, 60), -1)


# ── Obstacle ───────────────────────────────────────────────────────────────────
_CAR_COLORS = [
    (  0,   0, 200),   # red
    (  0, 200, 200),   # yellow
    (220, 220, 220),   # silver / white
    ( 20, 100, 210),   # orange
    (160,   0, 130),   # purple
]


class Obstacle:
    """
    Three visual kinds share this class:
      'car'     — standard oncoming car, random bright colour
      'truck'   — taller, darker, more imposing
      'barrier' — short orange/white striped road barrier
    All spawn at the top (y ≈ -height) and scroll downward at road speed.
    """

    def __init__(self, lane: int, kind: str):
        self.lane = lane
        self.kind = kind
        self.x    = float(lane_center_x(lane))

        if kind == "car":
            self.w, self.h_px = 34, 58
            self.color        = random.choice(_CAR_COLORS)
            self.y            = -70.0
        elif kind == "truck":
            self.w, self.h_px = 42, 90
            self.color        = (50, 80, 50)
            self.y            = -100.0
        else:                          # barrier
            self.w, self.h_px = 32, 18
            self.color        = (0, 100, 255)
            self.y            = -25.0

    def update(self, speed: float):
        self.y += speed

    def is_offscreen(self) -> bool:
        return self.y > GAME_H + 120

    def get_rect(self) -> tuple[int, int, int, int]:
        m  = 4
        hw = self.w    // 2 - m
        hh = self.h_px // 2 - m
        cx, cy = int(self.x), int(self.y)
        return (cx - hw, cy - hh, cx + hw, cy + hh)

    def render(self, canvas: np.ndarray):
        cx, cy = int(self.x), int(self.y)
        hw     = self.w    // 2
        hh     = self.h_px // 2

        if self.kind == "barrier":
            # Orange base with alternating white stripes
            cv2.rectangle(canvas,
                          (cx - hw, cy - hh), (cx + hw, cy + hh),
                          (30, 100, 255), -1)
            sw = 6
            for sx in range(cx - hw, cx + hw, sw * 2):
                cv2.rectangle(canvas,
                              (sx, cy - hh),
                              (min(sx + sw, cx + hw), cy + hh),
                              (255, 255, 255), -1)
            cv2.rectangle(canvas,
                          (cx - hw, cy - hh), (cx + hw, cy + hh),
                          (0, 70, 180), 2)
            return

        # Car / truck body
        cv2.rectangle(canvas,
                      (cx - hw, cy - hh), (cx + hw, cy + hh),
                      self.color, -1)

        # Windshield at the bottom (the face that confronts the player)
        ws_h = 20 if self.kind == "car" else 26
        cv2.rectangle(canvas,
                      (cx - hw + 4, cy + hh - ws_h - 3),
                      (cx + hw - 4, cy + hh - 3),
                      (190, 225, 255), -1)

        # Headlights (bottom — pointing at the player)
        for lx in [cx - hw + 2, cx + hw - 11]:
            cv2.rectangle(canvas,
                          (lx, cy + hh - 7), (lx + 9, cy + hh - 2),
                          (0, 230, 255), -1)

        # Taillights (top)
        for lx in [cx - hw + 2, cx + hw - 11]:
            cv2.rectangle(canvas,
                          (lx, cy - hh + 2), (lx + 9, cy - hh + 6),
                          (0, 0, 190), -1)

        # Wheels
        ww, wh, wc = 6, 10, (15, 15, 15)
        for wx, wy in [
            (cx - hw - 4, cy - hh +  8),
            (cx + hw - 2, cy - hh +  8),
            (cx - hw - 4, cy + hh - 8 - wh),
            (cx + hw - 2, cy + hh - 8 - wh),
        ]:
            cv2.rectangle(canvas, (wx, wy), (wx + ww, wy + wh), wc, -1)

        # Truck cab section (slightly lighter rectangle at the top)
        if self.kind == "truck":
            cab = tuple(min(255, c + 35) for c in self.color)
            cv2.rectangle(canvas,
                          (cx - hw + 3, cy - hh + 3),
                          (cx + hw - 3, cy - hh + 30),
                          cab, -1)


# ── Obstacle Manager ───────────────────────────────────────────────────────────
class ObstacleManager:
    MAX_ON_SCREEN = 3

    def __init__(self):
        self.obstacles: list[Obstacle] = []
        self.spawn_timer = 0

    def _spawn_interval(self, score: int) -> int:
        """
        Difficulty curve: subtract 1 frame per 5 points from the baseline
        interval, clamped to MIN_SPAWN_INTERVAL so the game stays survivable.
        At score=0   → 80 frames between spawns (~2.7 s at 30 fps)
        At score=250 → 30 frames (minimum)
        """
        return max(OBSTACLE_SPAWN_INTERVAL - score // 5, MIN_SPAWN_INTERVAL)

    def update(self, speed: float, score: int):
        for obs in self.obstacles:
            obs.update(speed)

        # Cull obstacles that have scrolled off the bottom
        self.obstacles = [o for o in self.obstacles if not o.is_offscreen()]

        self.spawn_timer += 1
        if (self.spawn_timer >= self._spawn_interval(score)
                and len(self.obstacles) < self.MAX_ON_SCREEN):
            self.spawn_timer = 0
            self._spawn()

    def _spawn(self):
        lane = random.randint(1, 3)

        # Avoid placing a new obstacle in the same lane as one currently in
        # the top 40 % of the canvas — prevents unwinnable wall formations.
        blocked = {o.lane for o in self.obstacles if o.y < GAME_H * 0.4}
        for _ in range(6):
            if lane not in blocked:
                break
            lane = random.randint(1, 3)

        kind = random.choices(
            ["car", "truck", "barrier"],
            weights=[6, 3, 1],
        )[0]
        self.obstacles.append(Obstacle(lane, kind))

    def check_collision(self, prect: tuple[int, int, int, int]) -> bool:
        px1, py1, px2, py2 = prect
        for obs in self.obstacles:
            ox1, oy1, ox2, oy2 = obs.get_rect()
            if px1 < ox2 and px2 > ox1 and py1 < oy2 and py2 > oy1:
                return True
        return False

    def render(self, canvas: np.ndarray):
        for obs in self.obstacles:
            obs.render(canvas)

    def reset(self):
        self.obstacles.clear()
        self.spawn_timer = 0


# ── Game ───────────────────────────────────────────────────────────────────────
class Game:
    MENU      = "MENU"
    PLAYING   = "PLAYING"
    GAME_OVER = "GAME_OVER"

    # Approximate speed ceiling used to scale the HUD speed bar
    _MAX_SPEED = INITIAL_SPEED + SPEED_INCREMENT * 3_600   # ~60 s at 60 fps

    def __init__(self):
        # Pre-allocate the canvas — reused every frame to avoid heap churn
        self.canvas  = np.zeros((GAME_H, GAME_W, 3), dtype=np.uint8)
        self.road    = Road()
        self.player  = PlayerCar()
        self.obs_mgr = ObstacleManager()
        self.state   = self.MENU
        self.score   = 0
        self.lives   = LIVES
        self.speed   = float(INITIAL_SPEED)
        self._score_ts      = time.time()
        self._palm_hold_ts  = None   # when palm was first seen (debounce)

    # ── internal helpers ──────────────────────────────────────────────────────
    def _start_game(self):
        self.road    = Road()
        self.player  = PlayerCar()
        self.obs_mgr.reset()
        self.score   = 0
        self.lives   = LIVES
        self.speed   = float(INITIAL_SPEED)
        self._score_ts     = time.time()
        self._palm_hold_ts = None
        self.state   = self.PLAYING

    def _check_palm_trigger(self, open_palm: bool) -> bool:
        """
        Debounce the open-palm gesture: require it to be held for 0.4 s
        before firing to avoid accidental triggers.
        """
        if open_palm:
            if self._palm_hold_ts is None:
                self._palm_hold_ts = time.time()
            elif time.time() - self._palm_hold_ts >= 0.4:
                self._palm_hold_ts = None
                return True
        else:
            self._palm_hold_ts = None
        return False

    # ── public API ────────────────────────────────────────────────────────────
    def update(self, finger_x: float | None, open_palm: bool):
        if self.state in (self.MENU, self.GAME_OVER):
            if self._check_palm_trigger(open_palm):
                self._start_game()
            return

        # ── PLAYING ──
        self.speed += SPEED_INCREMENT   # gradually accelerate the road
        self.road.update(self.speed)
        self.player.update(finger_x)
        self.obs_mgr.update(self.speed, self.score)

        # Score: +1 per second survived
        if time.time() - self._score_ts >= 1.0:
            self.score    += 1
            self._score_ts = time.time()

        # Collision check (skip window while invincible after a hit)
        if (time.time() >= self.player.inv_until
                and self.obs_mgr.check_collision(self.player.get_rect())):
            self.lives -= 1
            self.player.inv_until = time.time() + 0.5   # 0.5 s grace period
            if self.lives <= 0:
                self.state = self.GAME_OVER

    def render(self) -> np.ndarray:
        c = self.canvas
        c[:] = 0

        if self.state == self.MENU:
            self._draw_menu(c)
            return c

        self.road.render(c)
        self.obs_mgr.render(c)
        self.player.render(c)
        self._draw_hud(c)

        if self.state == self.GAME_OVER:
            self._draw_game_over(c)

        return c

    # ── rendering helpers ─────────────────────────────────────────────────────
    def _draw_menu(self, c: np.ndarray):
        h, w = c.shape[:2]
        c[:] = (25, 25, 35)

        # Title with a dark shadow for readability
        for text, y_off, scale in [("HIGHWAY", 190, 1.5), ("DODGE", 242, 1.5)]:
            x_off = w // 2 - int(scale * 52)
            cv2.putText(c, text, (x_off, y_off),
                        cv2.FONT_HERSHEY_DUPLEX, scale, (30, 20, 0), 5)
            cv2.putText(c, text, (x_off, y_off),
                        cv2.FONT_HERSHEY_DUPLEX, scale, (0, 210, 255), 2)

        cv2.putText(c, "Open palm  ->  START",
                    (w // 2 - 138, 328),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (80, 255, 100), 2)

        hints = [
            "Move finger left / right  ->  steer",
            "Open palm                 ->  restart",
            "Q                         ->  quit",
        ]
        for i, hint in enumerate(hints):
            cv2.putText(c, hint, (w // 2 - 168, 400 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 150), 1)

        # Miniature demo car
        dx, dy = w // 2, 565
        cv2.rectangle(c, (dx - 18, dy - 30), (dx + 18, dy + 30), (210, 90, 20), -1)
        cv2.rectangle(c, (dx - 12, dy - 22), (dx + 12, dy -  6), (200, 230, 255), -1)
        cv2.rectangle(c, (dx - 12, dy +  6), (dx + 12, dy + 22), (170, 210, 240), -1)
        for lx in [dx - 16, dx + 7]:
            cv2.rectangle(c, (lx, dy - 30), (lx + 9, dy - 25), (0, 230, 255), -1)
            cv2.rectangle(c, (lx, dy + 25), (lx + 9, dy + 30), (0,   0, 220), -1)

    def _draw_hud(self, c: np.ndarray):
        h, w = c.shape[:2]

        # Score — top centre
        cv2.putText(c, f"SCORE  {self.score:04d}",
                    (w // 2 - 74, 36),
                    cv2.FONT_HERSHEY_DUPLEX, 0.80, (255, 255, 255), 2)

        # Current lane — just below score
        cv2.putText(c, f"LANE {self.player.current_lane}",
                    (w // 2 - 30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 200, 255), 1)

        # Lives — top-left as tiny car silhouettes
        for i in range(self.lives):
            lx, ly = 14 + i * 32, 14
            cv2.rectangle(c, (lx, ly), (lx + 20, ly + 30), (210, 90, 20), -1)
            cv2.rectangle(c, (lx + 3, ly + 4), (lx + 17, ly + 12),
                          (200, 230, 255), -1)

        # Speed bar — thin vertical strip on the left edge
        # Height fill represents (current - initial) / (estimated_max - initial)
        bx, bt, bb = 5, 80, h - 80
        bh = bb - bt
        ratio   = min(
            (self.speed - INITIAL_SPEED) / (self._MAX_SPEED - INITIAL_SPEED + 1e-6),
            1.0,
        )
        fill_h  = int(bh * ratio)
        # Colour gradient: green (slow) → red (fast)
        bar_col = (0, int(200 * (1.0 - ratio)), int(200 * ratio))
        cv2.rectangle(c, (bx, bt), (bx + 7, bb), (45, 45, 45), -1)
        cv2.rectangle(c, (bx, bb - fill_h), (bx + 7, bb), bar_col, -1)
        cv2.putText(c, "SPD", (2, bt - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (130, 130, 130), 1)

    def _draw_game_over(self, c: np.ndarray):
        h, w = c.shape[:2]

        # 60 % dark translucent overlay
        ov = c.copy()
        cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.60, c, 0.40, 0, c)

        cv2.putText(c, "GAME OVER",
                    (w // 2 - 132, h // 2 - 55),
                    cv2.FONT_HERSHEY_DUPLEX, 1.50, (0, 50, 240), 3)
        cv2.putText(c, f"Score: {self.score}",
                    (w // 2 - 60, h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.90, (255, 255, 255), 2)
        cv2.putText(c, "Open palm to restart",
                    (w // 2 - 138, h // 2 + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (80, 255, 100), 2)


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        print("Make sure a camera is connected and not used by another app.")
        sys.exit(1)

    # Request a reasonable camera resolution; actual size depends on hardware
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)

    detector = HandLaneDetector()
    game     = Game()

    # Pre-allocate the combined display frame to avoid per-frame heap allocation
    combined = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)

    fps_buf: list[float] = []

    print("Highway Dodge — ready.")
    print("Show an open palm to the camera to start.  Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            # Camera hiccup — skip this frame rather than crashing
            continue

        # Mirror horizontally so the player's right hand → right lane
        frame = cv2.flip(frame, 1)

        # Scale to the camera panel size
        cam_panel = cv2.resize(frame, (CAM_W, CAM_H))

        # ── hand detection ──
        # process() runs MediaPipe and caches landmarks; detect_open_palm()
        # then reads from the cache — only one inference per frame.
        cam_panel, finger_x = detector.process(cam_panel)
        open_palm           = detector.detect_open_palm()

        # ── FPS counter ──
        now = time.time()
        fps_buf.append(now)
        fps_buf = [t for t in fps_buf if now - t < 1.0]
        fps = len(fps_buf)
        cv2.putText(cam_panel, f"FPS {fps}",
                    (CAM_W - 82, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 240, 140), 2)

        # ── game tick & render ──
        game.update(finger_x, open_palm)
        game_panel = game.render()

        # ── assemble side-by-side display ──
        combined[:, :GAME_W]      = game_panel
        combined[:, GAME_W:WIN_W] = cam_panel
        cv2.line(combined, (GAME_W, 0), (GAME_W, WIN_H), (90, 90, 90), 2)

        cv2.imshow("Highway Dodge", combined)
        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
