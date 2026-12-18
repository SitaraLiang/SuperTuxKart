"""A new hand-written driver (teacher for DAgger), built differently from team 4.

Team 4 sets its throttle from the curvature of the next 4 path nodes and
never brakes: it sees turns late, enters them too fast and leaves the road
(arena replay, black_forest). This driver instead:

1. Speed - a braking profile over the whole path ahead. For each path node j
   at distance d_j with curvature k_j: v_turn = sqrt(a_lat / k_j) (capped at
   v_top) and the speed allowed now is min_j sqrt(v_turn_j^2 + 2 a_brake d_j).
   Full throttle below it, partial throttle just under it, brake well above it.
   The curvature is smoothed over +- curv_smooth metres of path (raw node
   angles are spiky where nodes are unevenly spaced).
2. Steering - pure pursuit on a point at distance look_base + look_time *
   speed along the path (interpolated, not a node index), on a racing line:
   inside_frac x half width toward the inside of the turn at that point, and
   entry_frac x half width toward the OUTSIDE when a turn comes within
   entry_lead metres beyond it (outside - inside - outside). The pursuit angle is taken
   from the direction the kart actually moves (slip_comp: 0 = its nose, 1 =
   its velocity), so a sliding kart does not overshoot.
3. Traffic - bananas / bubblegum near the planned line ahead push the target
   sideways (avoid_*); nitro cans (energy not full) and bonus boxes (no item
   held) close to the line pull it (pickup_*); a kart just ahead moves it to
   the free side (kart_*). The target stays within max_offset x half width of
   the path centre.
4. Recovery - rescue when off the road, facing the wrong way, or making no
   progress for some steps; slower while off the road.
5. Nitro on straights when the profile allows more speed; fire when a kart is
   in a narrow cone ahead; no drift (it hurt in every earlier test).

Every number is in PARAMS, tuned by CEM (scripts/cem_driver.py). For each
feature added after the first tuning (curv_smooth, entry_frac, slip_comp,
avoid_width, pickup_dist, kart_shift), 0 gives the first version's behaviour.
Only numpy: the class works on the raw dict observation (supertuxkart/full-v0,
the course experts' format), in pystk2 race (pystk_actor.py) and as a DAgger
teacher (stk_common.experts, ``--expert-team new``).

Kart frame (as team 4): x to the right, z ahead; steer > 0 turns toward +x.
Item types (pystk2.Item.Type): 0 bonus box, 1 banana, 2 big nitro, 3 small
nitro, 4 bubblegum, 6 easter egg.
"""

import json
import math
from pathlib import Path

import numpy as np

#: Default parameters (first guesses, CEM tunes them)
PARAMS = {
    # Speed profile
    "a_lat": 20.0,          # m/s^2, cornering grip: v_turn = sqrt(a_lat / curvature)
    "a_brake": 15.0,        # m/s^2, deceleration assumed when braking toward a turn
    "v_top": 40.0,          # m/s, cap of the allowed speed
    "throttle_band": 2.0,   # m/s: partial throttle within this much under the allowed speed
    "brake_margin": 3.0,    # m/s: brake when this much above the allowed speed
    "curv_smooth": 4.0,     # m: curvature averaged over +- this much path (0: raw node angles)
    # Steering and racing line
    "look_base": 4.0,       # m, pursuit distance at rest
    "look_time": 0.35,      # s: pursuit distance grows by speed x look_time
    "steer_gain": 4.0,      # x atan2(2 * WHEELBASE * x, distance^2), as team 4
    "inside_frac": 0.3,     # target shift toward the inside of the turn at the target (x half width)
    "entry_frac": 0.2,      # target shift toward the outside before a turn (x half width; 0: off)
    "entry_lead": 15.0,     # m: a turn up to this far beyond the target is "coming"
    "slip_comp": 0.5,       # pursuit angle from the nose (0) .. the velocity direction (1)
    "max_offset": 0.8,      # target kept within this x half width of the path centre
    # Traffic: hazards, pickups, karts
    "avoid_dist": 20.0,     # m ahead where bananas / bubblegum are avoided
    "avoid_width": 1.5,     # m: clearance kept from them (0: off)
    "pickup_dist": 15.0,    # m ahead where nitro / boxes are collected (0: off)
    "pickup_width": 2.0,    # m: only if this close to the planned line
    "kart_dist": 10.0,      # m ahead where a kart is passed
    "kart_width": 1.5,      # m: ... if this close to the planned line
    "kart_shift": 2.0,      # m: sideways move to pass it (0: off)
    # Recovery
    "offroad_factor": 1.2,  # off the road: lateral distance > factor x half width
    "offroad_steps": 20,    # ... this many steps in a row -> rescue
    "offroad_speed": 12.0,  # m/s cap while off the road
    "wrong_way_steps": 15,  # path direction behind the kart this many steps -> rescue
    "stuck_window": 40,     # steps with less than 0.5 m progress -> rescue
    "rescue_cooldown": 60,
    "stuck_progress": 0.5,  # m: less progress than this over stuck_window steps -> stuck -> rescue
    # Items held
    "nitro_margin": 3.0,    # nitro when the allowed speed is this much above the speed
    "nitro_max_steer": 0.3,
    "fire_cone_x": 2.0,     # m, half width of the cone ahead where a kart triggers fire
    "fire_cone_z": 30.0,    # m, depth of that cone
    # v3: item use by type (smart_items 0: v1's "fire at a kart in the cone" for every item)
    "smart_items": 1,
    "lead_view": 80.0,      # m: no kart ahead within this -> treated as leading
    "gum_behind": 20.0,     # m: a kart this close behind -> raise the bubblegum shield
    "cake_dist": 60.0,      # m: a kart ahead this close -> fire the (homing) cake
    "swatter_dist": 8.0,    # m: a kart this close -> use the swatter
    "shot_dist": 0.0,       # m: bowling ball / plunger at any kart ahead within this (0: narrow fire cone only)
    "shot_width": 4.0,      # m: ... and within this sideways
    "avoid_min": 0.0,       # m: hazards ahead on the line -> move at least this much (0: only the missing clearance)
    "hazard_near": 0.0,     # m: a hazard this close on our path -> also steer away directly (0: off)
    "hazard_steer": 0.3,    # ... by this much
    "gum_final_dist": 0.0,  # m: leading -> keep the bubblegum, raise the shield only this close to the finish
                            #    (or when chased); 0: raise it as soon as leading
    "ball_view": 0.0,       # m: rubber ball / parachute / anvil at a kart ahead within this (0: lead_view)
    "smart_switch": 0,      # 1: use the switch (boxes <-> bananas) only when it helps (see use_item)
    "switch_max_hold": 300, # steps: ... but never keep it longer than this
    "lead_items": 0,        # 1: when leading, use up items useless in 1st (rubber ball, parachute, anvil) at once
    "lead_box_width": 0.0,  # m: when leading with no item, reach this far sideways for item boxes (0: pickup_width)
    "plunger_dist": 0.0,    # m: plunger at once at any kart ahead within this, any side (0: as bowling)
    # Side bump: push a kart right beside us toward its road edge (bump_steer 0: off)
    "bump_steer": 0.0,      # steer added toward the kart
    "bump_x": 2.5,          # m: kart within this sideways ...
    "bump_z": 2.0,          # ... and +- this along us
    "bump_edge": 3.0,       # m: only if the kart is this close to its road edge (pushing it off)
    "bump_min_speed": 12.0, # m/s
    "bump_max_steer": 0.3,  # only on near-straights (|driver steer| below this)
    "bump_steps": 4,        # steps per bump
    "bump_cooldown": 15,    # steps between bumps
    # v3: walls and unsticking
    "wall_margin": 1.5,     # m: the target stays this far inside the road edge (0: off)
    "unstick_speed": 2.0,   # m/s: slower than this ...
    "unstick_steps": 8,     # ... this many steps in a row (racing) -> reverse out
    "reverse_steps": 12,    # steps of reversing
    # v3: short drift taps in medium curves, as the game's AI does (drift_tap 0: off)
    "drift_tap": 0,         # steps of each tap
    "drift_min_curv": 0.02, # 1/m: curvature of the next 15 m within [min, max] ...
    "drift_max_curv": 0.08,
    "drift_min_steer": 0.35,  # ... and |steer| at least this ...
    "drift_min_speed": 15.0,  # ... and speed at least this (m/s) -> tap
    "drift_cooldown": 6,    # steps between taps
    # v3: zipper as soon as it is held (0: only on a straight)
    "zipper_now": 0,
    # v3: rocket start: no throttle for the first start_delay steps (10-12 trigger STK's start boost: +15-20 m)
    "start_delay": 10,
    # v3: nitro saved for the end of the lap (final_nitro_dist 0: off)
    "final_nitro_dist": 0.0,   # m before the finish: nitro whenever straight enough (no speed margin)
    "nitro_save_window": 150.0,  # m before that: no nitro (energy kept for the end)
    # v3: blocking a kart close behind on straights (block_dist 0: off)
    "block_dist": 0.0,      # m: a kart behind closer than this ...
    "block_width": 4.0,     # ... and within this sideways (m) ...
    "block_shift": 1.5,     # ... -> move the target this much toward its side (m)
    "block_max_curv": 0.01, # 1/m: only where the path ahead is this straight
}

#: pystk2 Powerup.Type
BUBBLEGUM, CAKE, BOWLING, ZIPPER, PLUNGER, SWITCH, SWATTER, RUBBERBALL, PARACHUTE, ANVIL = range(1, 11)
#: pystk2 Attachment.Type
ATTACH_BUBBLEGUM_SHIELD, ATTACH_NOTHING = 6, 9
#: Steps after the start during which slow speed is normal
START_STEPS = 40

WHEELBASE = 2.5
MIN_SEGMENT = 1e-3
#: Curvature (1/m) above which a coming turn moves the line outward (radius < 100 m)
ENTRY_MIN_CURVATURE = 0.01
HAZARDS = (1, 4)       # banana, bubblegum
NITRO_ITEMS = (2, 3)   # big / small nitro
BONUS_BOX = 0


#: Per-track parameters (scripts/tune_per_track.py), if present next to this file
PER_TRACK_FILE = Path(__file__).resolve().parent / "per_track_params.json"
#: Track recognition: the track length (largest paths_distance at the start) within this many metres
TRACK_TOLERANCE = 0.5


def load_per_track(path=PER_TRACK_FILE) -> dict:
    """{track: {"length": m, "params": {...}}}, or {} (no file / unreadable)."""
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def recognise_track(obs: dict, table: dict):
    """Track name whose length matches the largest paths_distance of ``obs``, or None."""
    try:
        length = float(np.asarray(obs.get("paths_distance", []), dtype=np.float64).max())
    except Exception:
        return None
    best = min(table.items(), key=lambda kv: abs(kv[1]["length"] - length), default=None)
    return best[0] if best is not None and abs(best[1]["length"] - length) <= TRACK_TOLERANCE else None


def load_params(path) -> dict:
    """Parameters saved by scripts/cem_driver.py (best_params.json); unknown keys refused.
    Keys missing from the file keep their default (files from before a feature was added)."""
    params = json.loads(Path(path).read_text())
    unknown = set(params) - set(PARAMS)
    if unknown:
        raise KeyError(f"unknown driver parameters {sorted(unknown)} in {path}")
    return params


def _xz(points) -> np.ndarray:
    a = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return a[:, [0, 2]]


def _scalar(value, default=0.0) -> float:
    a = np.asarray(value if value is not None else default, dtype=np.float64).reshape(-1)
    return float(a[0]) if a.size else float(default)


class NewDriver:
    """``choose_action(obs) -> dict`` (course expert interface); one per race."""

    def __init__(self, env=None, params: dict | None = None, per_track: bool = True, zones: bool = True):
        self.use_zones = zones
        self.zones = []
        self.env = env  # Unused: kept for the course experts' constructor (stk_common.experts)
        self.p = {**PARAMS, **(params or {})}
        self.per_track = load_per_track() if per_track else {}
        self.track = None
        self.track_length = None
        self.name = "new-driver"
        self.reset_state()

    def reset_state(self):
        self.offroad_steps = 0
        self.wrong_way_steps = 0
        self.cooldown = 0
        self.distances = []
        self.rescues = 0
        self.steps = 0
        self.slow_steps = 0
        self.reverse_left = 0
        self.reverse_steer = 0.0
        self.drift_left = 0
        self.drift_wait = 0
        self.bump_left = 0
        self.bump_dir = 0.0
        self.bump_wait = 0
        self.switch_held = 0
        self.chase_box = 0   # steps left to go and collect the box our switch just created

    def reset(self):
        self.reset_state()

    # --- Path geometry (kart frame, x / z plane) ---

    @staticmethod
    def polyline(obs) -> tuple[np.ndarray, np.ndarray]:
        """(nodes from the current segment on, half widths per segment)."""
        starts, ends = _xz(obs.get("paths_start", [])), _xz(obs.get("paths_end", []))
        n = min(len(starts), len(ends))
        widths = np.asarray(obs.get("paths_width", []), dtype=np.float64).reshape(-1)[:n]
        if n == 0:
            return np.zeros((0, 2)), np.zeros(0)
        nodes = np.vstack([starts[:n], ends[n - 1:n]])
        return nodes, widths / 2.0

    @staticmethod
    def project(nodes: np.ndarray) -> tuple[float, float]:
        """(signed lateral offset of the kart from the first segment, position along it).
        Offset > 0: the kart is to the right of the path direction."""
        a, b = nodes[0], nodes[1]
        d = b - a
        length = float(np.linalg.norm(d))
        if length < MIN_SEGMENT:
            return 0.0, 0.0
        u = d / length
        rel = -a  # The kart is at the origin
        along = float(np.dot(rel, u))
        lateral = float(u[1] * rel[0] - u[0] * rel[1])  # cross(u, rel): > 0 right of the path
        return lateral, along

    @staticmethod
    def arc_lengths(nodes: np.ndarray, along: float) -> np.ndarray:
        """Distance from the kart's projection to each node, along the path."""
        seg = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        return cum - along

    @staticmethod
    def curvatures(nodes: np.ndarray) -> np.ndarray:
        """Signed curvature at each interior node: turning angle / mean adjacent length
        (> 0: the path turns toward +x, right)."""
        seg = np.diff(nodes, axis=0)
        lengths = np.linalg.norm(seg, axis=1)
        out = np.zeros(len(nodes))
        for j in range(1, len(nodes) - 1):
            la, lb = lengths[j - 1], lengths[j]
            if la < MIN_SEGMENT or lb < MIN_SEGMENT:
                continue
            a, b = seg[j - 1] / la, seg[j] / lb
            angle = math.atan2(a[1] * b[0] - a[0] * b[1], float(np.dot(a, b)))  # > 0: turn toward +x
            out[j] = angle / ((la + lb) / 2.0)
        return out

    @staticmethod
    def smooth(k: np.ndarray, s: np.ndarray, window: float) -> np.ndarray:
        """Curvature averaged over the interior nodes within +- window metres of path."""
        if window <= 0 or len(k) < 3:
            return k
        out = k.copy()
        interior = np.arange(1, len(k) - 1)
        for j in interior:
            near = interior[np.abs(s[interior] - s[j]) <= window]
            out[j] = float(np.mean(k[near]))
        return out

    def point_at(self, nodes: np.ndarray, s: np.ndarray, distance: float) -> tuple[np.ndarray, int]:
        """Point at ``distance`` ahead along the path, and the index of its segment."""
        for j in range(len(nodes) - 1):
            if s[j + 1] >= distance:
                span = s[j + 1] - s[j]
                t = 0.0 if span < MIN_SEGMENT else (distance - s[j]) / span
                return nodes[j] + t * (nodes[j + 1] - nodes[j]), j
        return nodes[-1], len(nodes) - 2

    @staticmethod
    def sharpest_between(k: np.ndarray, s: np.ndarray, start: float, end: float) -> float:
        """Signed curvature of the sharpest interior node with start < s <= end (0 if none)."""
        if len(k) < 3:
            return 0.0
        interior = np.arange(1, len(k) - 1)
        window = interior[(s[interior] > start) & (s[interior] <= end)]
        if len(window) == 0:
            return 0.0
        return float(k[window[np.argmax(np.abs(k[window]))]])

    # --- Decisions ---

    def allowed_speed(self, s: np.ndarray, k: np.ndarray) -> float:
        p = self.p
        allowed = p["v_top"]
        for j in range(1, len(s) - 1):
            if s[j] < 0 or abs(k[j]) < 1e-4:
                continue
            v_turn = min(p["v_top"], math.sqrt(p["a_lat"] / abs(k[j])))
            allowed = min(allowed, math.sqrt(v_turn ** 2 + 2.0 * p["a_brake"] * s[j]))
        return allowed

    def steer_to(self, target: np.ndarray, velocity: np.ndarray, speed: float) -> float:
        """Pure pursuit, the angle measured from the direction of motion (slip_comp)."""
        gx, gz = float(target[0]), float(target[1])
        if speed > 3.0 and velocity[1] > 0.5 and self.p["slip_comp"] > 0:
            slip = math.atan2(float(velocity[0]), float(velocity[1])) * self.p["slip_comp"]
            c, s = math.cos(-slip), math.sin(-slip)
            gx, gz = c * gx + s * gz, -s * gx + c * gz  # Target in a frame turned by the slip angle
        l2 = gx * gx + gz * gz
        if l2 < 0.01:
            return 0.0
        return float(np.clip(self.p["steer_gain"] * math.atan2(2.0 * WHEELBASE * gx, l2), -1.0, 1.0))

    def traffic_shift(self, obs: dict, target: np.ndarray, energy: float, holding: bool) -> float:
        """Sideways move of the target (m, > 0 toward +x) for hazards, pickups and karts."""
        p = self.p
        tz = max(float(target[1]), 1.0)

        def line_x(z):  # The planned line: straight from the kart to the target
            return float(target[0]) * min(max(z, 0.0), tz) / tz

        shift = 0.0
        box_width = p["pickup_width"]
        if p["lead_box_width"] > 0:  # Leading (no kart ahead in view): reach further for boxes (bubblegum shield)
            ks = np.asarray(obs.get("karts_position", []), dtype=np.float64).reshape(-1, 3)
            if not ((ks[:, 2] > 0) & (np.hypot(ks[:, 0], ks[:, 2]) < p["lead_view"])).any():
                box_width = max(box_width, p["lead_box_width"])
        items = np.asarray(obs.get("items_position", []), dtype=np.float64).reshape(-1, 3)
        types = np.asarray(obs.get("items_type", []), dtype=np.int64).reshape(-1)
        pickup = None
        for (x, _, z), kind in zip(items[: len(types)], types[: len(items)]):
            if z <= 0:
                continue
            dx = x - line_x(z)  # > 0: the item is right of the planned line
            if kind in HAZARDS and z < p["avoid_dist"] and abs(dx) < p["avoid_width"]:
                # Move away by the missing clearance (an item straight ahead: toward the centre side)
                side = -math.copysign(1.0, dx) if abs(dx) > 1e-3 else -math.copysign(1.0, float(target[0]) or 1.0)
                shift += side * max(p["avoid_width"] - abs(dx), p["avoid_min"])
            elif (z < p["pickup_dist"] and pickup is None
                  and ((kind in NITRO_ITEMS and energy < 1.0 and abs(dx) < p["pickup_width"])
                       or (kind == BONUS_BOX and not holding and abs(dx) < box_width))):
                pickup = dx  # The closest wanted item only (items are sorted by distance)
        if pickup is not None and shift == 0.0:  # Never steer into a pickup while avoiding a hazard
            shift = pickup
        if self.chase_box > 0:  # Our switch just turned a banana into a box: steer to the nearest box ahead
            self.chase_box -= 1
            boxes = [(z, x - line_x(z)) for (x, _, z), kind in zip(items[: len(types)], types[: len(items)])
                     if kind == BONUS_BOX and 0 < z < 25 and abs(x - line_x(z)) < 6.0]
            if boxes and not holding:
                shift = min(boxes)[1]

        karts = np.asarray(obs.get("karts_position", []), dtype=np.float64).reshape(-1, 3)
        for x, _, z in karts:
            if 0 < z < p["kart_dist"]:
                dx = x - line_x(z)
                if abs(dx) < p["kart_width"]:
                    shift += -math.copysign(1.0, dx) * p["kart_shift"] if abs(dx) > 1e-3 else p["kart_shift"]
                    break  # The closest kart ahead only
        return shift

    def choose_action(self, obs: dict) -> dict:
        if self.track_length is None:  # First observation: the track length (largest path distance)
            try:
                self.track_length = float(np.asarray(obs.get("paths_distance", []), dtype=np.float64).max())
            except Exception:
                self.track_length = 0.0
        if self.per_track and self.track is None and getattr(self, "steps", 0) == 0:
            # First observation: recognise the track, switch to its tuned parameters (if any)
            self.track = recognise_track(obs, self.per_track) or ""
            if self.track:
                self.p = {**self.p, **self.per_track[self.track]["params"]}
            # Hidden obstacles (scripts/find_hidden_obstacles.py)
            self.zones = self.per_track.get(self.track, {}).get("zones", []) if self.use_zones and self.track else []
        p = self.p
        velocity = np.asarray(obs.get("velocity", [0, 0, 0]), dtype=np.float64).reshape(-1)[[0, 2]]
        speed = float(np.linalg.norm(np.asarray(obs.get("velocity", [0, 0, 0]), dtype=np.float64)))
        nodes, half_widths = self.polyline(obs)
        action = {"acceleration": 1.0, "steer": 0.0, "brake": False, "drift": False,
                  "fire": False, "nitro": False, "rescue": False}
        if len(nodes) < 2:
            return action

        lateral, along = self.project(nodes)
        s = self.arc_lengths(nodes, along)
        k = self.smooth(self.curvatures(nodes), s, p["curv_smooth"])
        half_width = float(half_widths[0]) if len(half_widths) else 5.0
        energy = _scalar(obs.get("energy"))
        holding = int(_scalar(obs.get("powerup_count"))) > 0

        # Steering: pursuit point on the racing line, then traffic
        look = p["look_base"] + p["look_time"] * speed
        target, j = self.point_at(nodes, s, look)
        seg = nodes[j + 1] - nodes[j]
        norm = float(np.linalg.norm(seg))
        right = np.array([seg[1], -seg[0]]) / norm if norm > MIN_SEGMENT else np.array([1.0, 0.0])
        width = float(half_widths[min(j, len(half_widths) - 1)]) if len(half_widths) else half_width
        offset = 0.0  # m toward +x of the path at the target
        turn = k[j + 1] if j + 1 < len(k) - 1 else 0.0
        if abs(turn) > 1e-4:
            offset += math.copysign(1.0, turn) * p["inside_frac"] * width  # Inside at the turn
        coming = self.sharpest_between(k, s, look, look + p["entry_lead"])
        if p["entry_frac"] > 0 and abs(coming) > ENTRY_MIN_CURVATURE and abs(turn) <= ENTRY_MIN_CURVATURE:
            offset -= math.copysign(1.0, coming) * p["entry_frac"] * width  # Outside before it
        offset += self.traffic_shift(obs, target + offset * right, energy, holding)
        if p["block_dist"] > 0 and abs(turn) <= p["block_max_curv"] and abs(coming) <= p["block_max_curv"]:
            offset += self.block_shift(obs)
        offset = self.zone_offset(obs, offset)
        limit = p["max_offset"] * width
        if p["wall_margin"] > 0:  # v3: never aim closer than wall_margin to the road edge
            limit = max(0.0, min(limit, width - p["wall_margin"]))
        offset = float(np.clip(offset, -limit, limit))
        action["steer"] = self.steer_to(target + offset * right, velocity, speed)
        if p["bump_steer"] > 0:
            self.bump(obs, action, speed, lateral, half_width)
        if p["hazard_near"] > 0:
            self.dodge(obs, action)

        # Speed profile
        allowed = self.allowed_speed(s, k)
        offroad = abs(lateral) > p["offroad_factor"] * half_width
        if offroad:
            allowed = min(allowed, p["offroad_speed"])
        if speed > allowed + p["brake_margin"]:
            action["acceleration"], action["brake"] = 0.0, True
        elif speed > allowed - p["throttle_band"]:
            action["acceleration"] = float(np.clip((allowed - speed) / p["throttle_band"], 0.0, 1.0))
        remaining = self.remaining(obs)
        if (not offroad and allowed - speed > p["nitro_margin"] and abs(action["steer"]) < p["nitro_max_steer"]
                and energy > 0.0):
            action["nitro"] = True
        if p["final_nitro_dist"] > 0 and remaining is not None:
            if remaining <= p["final_nitro_dist"]:  # Final stretch: spend it all on the straights
                action["nitro"] = bool(not offroad and energy > 0.0 and abs(action["steer"]) < p["nitro_max_steer"])
            elif remaining <= p["final_nitro_dist"] + p["nitro_save_window"]:
                action["nitro"] = False  # Keep the energy for the final stretch

        # Drift taps (v3)
        if p["drift_tap"] > 0:
            self.drift_tap(action, abs(self.sharpest_between(k, s, 0.0, 15.0)), speed, offroad)

        # Items held
        if holding:
            karts = np.asarray(obs.get("karts_position", []), dtype=np.float64).reshape(-1, 3)
            if p["smart_items"]:
                straight = not offroad and abs(action["steer"]) < p["nitro_max_steer"]
                action["fire"] = self.use_item(obs, karts, straight)
            else:  # v1: fire at a kart in the cone ahead, whatever the item
                ahead = (np.abs(karts[:, 0]) < p["fire_cone_x"]) & (karts[:, 2] > 0) & (karts[:, 2] < p["fire_cone_z"])
                action["fire"] = bool(ahead.any())

        # Recovery: reverse out of walls (v3), then rescue rules
        self.steps += 1
        self.unstick(obs, action, speed)
        self.recover(obs, action, nodes, offroad)
        if self.steps <= p["start_delay"]:  # Rocket start
            action.update(acceleration=0.0, brake=False, nitro=False)
        return action

    def zone_offset(self, obs, offset: float) -> float:
        """Keep at least zone["gap"] m to the side of a hidden obstacle's hit position (lateral, m, > 0 right)."""
        if not self.zones:
            return offset
        d = _scalar(obs.get("distance_down_track"))
        for z in self.zones:
            if z["start"] - z.get("lead", 30.0) <= d <= z["end"] + z.get("tail", 5.0):
                if "bias" in z:  # Shift the whole line by this much (m, > 0 right)
                    offset += float(z["bias"])
                    continue
                if "target" in z:  # Drive at this lateral position (m, > 0 right of the path centre)
                    offset = float(z["target"])
                    continue
                lat, gap = z["lateral"], z.get("gap", 3.0)
                offset = max(offset, lat + gap) if lat < 0 else min(offset, lat - gap)
        return offset

    def remaining(self, obs):
        """Metres to the finish (1 lap), or None (unknown / still behind the start line)."""
        if not self.track_length:
            return None
        done = _scalar(obs.get("distance_down_track"))
        if done < 0 or done > self.track_length - 1.0 or self.steps < START_STEPS:
            return None
        return self.track_length - done

    def block_shift(self, obs) -> float:
        """Sideways move of the target (m, > 0 toward +x) toward the closest kart just behind."""
        p = self.p
        karts = np.asarray(obs.get("karts_position", []), dtype=np.float64).reshape(-1, 3)
        behind = [(x, z) for x, _, z in karts if -p["block_dist"] < z < 0 and abs(x) < p["block_width"]]
        if not behind:
            return 0.0
        x, _ = max(behind, key=lambda xz: xz[1])  # The closest one behind
        return math.copysign(min(p["block_shift"], abs(x)), x)

    def drift_tap(self, action: dict, curvature: float, speed: float, offroad: bool):
        """v3: drift for drift_tap steps when entering a medium curve (median AI drift: 3 steps)."""
        p = self.p
        if self.drift_left > 0:
            self.drift_left -= 1
            action["drift"] = True
            if self.drift_left == 0:
                self.drift_wait = p["drift_cooldown"]
            return
        if self.drift_wait > 0:
            self.drift_wait -= 1
            return
        if (not offroad and not action["brake"] and speed >= p["drift_min_speed"]
                and p["drift_min_curv"] <= curvature <= p["drift_max_curv"]
                and abs(action["steer"]) >= p["drift_min_steer"]):
            self.drift_left = p["drift_tap"] - 1
            action["drift"] = True
            if self.drift_left == 0:
                self.drift_wait = p["drift_cooldown"]

    def dodge(self, obs: dict, action: dict):
        """A banana / bubblegum close ahead on our path: steer away from it directly."""
        p = self.p
        items = np.asarray(obs.get("items_position", []), dtype=np.float64).reshape(-1, 3)
        types = np.asarray(obs.get("items_type", []), dtype=np.int64).reshape(-1)
        for (x, _, z), kind in zip(items[: len(types)], types[: len(items)]):
            if kind in HAZARDS and 0 < z < p["hazard_near"] and abs(x) < p["avoid_width"]:
                side = -math.copysign(1.0, x) if abs(x) > 0.2 else -math.copysign(1.0, action["steer"] or 1.0)
                action["steer"] = float(np.clip(action["steer"] + side * p["hazard_steer"], -1, 1))
                return

    def bump(self, obs: dict, action: dict, speed: float, lateral: float, half_width: float):
        """Push a kart right beside us toward its road edge (it is the one near the edge, not us)."""
        p = self.p
        if self.bump_left > 0:
            self.bump_left -= 1
            action["steer"] = float(np.clip(action["steer"] + self.bump_dir * p["bump_steer"], -1, 1))
            if self.bump_left == 0:
                self.bump_wait = p["bump_cooldown"]
            return
        if self.bump_wait > 0:
            self.bump_wait -= 1
            return
        if speed < p["bump_min_speed"] or abs(action["steer"]) > p["bump_max_steer"]:
            return
        karts = np.asarray(obs.get("karts_position", []), dtype=np.float64).reshape(-1, 3)
        for x, _, z in karts:
            if abs(z) < p["bump_z"] and 0.5 < abs(x) < p["bump_x"]:
                side = math.copysign(1.0, x)                     # > 0: the kart is on our right
                kart_lat = lateral + x                           # its offset from the path centre
                edge = half_width - side * kart_lat              # its distance to the road edge on its side
                own_room = half_width - side * lateral           # our own room on that side
                if edge < p["bump_edge"] and own_room > 1.5:
                    self.bump_dir, self.bump_left = side, p["bump_steps"]
                    action["steer"] = float(np.clip(action["steer"] + side * p["bump_steer"], -1, 1))
                    return

    def use_item(self, obs: dict, karts: np.ndarray, straight: bool) -> bool:
        """v3: fire depending on the item held (pystk2 Powerup.Type)."""
        p = self.p
        kind = int(_scalar(obs.get("powerup_type")))
        x, z = (karts[:, 0], karts[:, 2]) if len(karts) else (np.zeros(0), np.zeros(0))
        dist = np.hypot(x, z)
        in_cone = bool(((np.abs(x) < p["fire_cone_x"]) & (z > 0) & (z < p["fire_cone_z"])).any())
        ahead = bool(((z > 0) & (dist < p["lead_view"])).any())  # Some kart in front: not leading
        if kind == BUBBLEGUM:
            # Fire = shield in STK (dropping it needs look-back, not available). Raise it when
            # leading (parachute / anvil / rubber ball target the karts ahead) or chased closely.
            shielded = (_scalar(obs.get("shield_time")) > 0
                        or int(_scalar(obs.get("attachment"), ATTACH_NOTHING)) == ATTACH_BUBBLEGUM_SHIELD)
            chased = bool(((z < 0) & (dist < p["gum_behind"])).any())
            if shielded:
                return False
            if chased:
                return True
            if not ahead and p["gum_final_dist"] > 0:  # Leading: keep it for the final stretch
                remaining = self.remaining(obs)
                return remaining is not None and remaining <= p["gum_final_dist"]
            return not ahead
        if kind == CAKE:  # Homing: any kart ahead in range
            return bool(((z > 0) & (dist < p["cake_dist"])).any())
        if kind == PLUNGER and p["plunger_dist"] > 0:  # At once, at any kart ahead
            return bool(((z > 0) & (dist < p["plunger_dist"])).any())
        if kind in (BOWLING, PLUNGER):  # Straight shots
            if p["shot_dist"] > 0:  # Any kart ahead, not only one exactly in line
                return bool(((z > 0) & (z < p["shot_dist"]) & (np.abs(x) < p["shot_width"])).any())
            return in_cone
        if kind == ZIPPER:  # Speed boost: at once (zipper_now) or on a straight
            return bool(p["zipper_now"]) or straight
        if kind == SWATTER:
            return bool((dist < p["swatter_dist"]).any())
        if kind in (RUBBERBALL, PARACHUTE, ANVIL):  # Hit the leader / karts ahead: useless when leading
            if p["ball_view"] > 0:
                ahead = bool(((z > 0) & (dist < p["ball_view"])).any())
            return ahead or bool(p["lead_items"])  # lead_items: leading -> use it up to free the slot
        if kind == SWITCH:
            if not p["smart_switch"]:
                return True
            self.switch_held += 1
            if self.switch_held > p["switch_max_hold"]:
                self.switch_held = 0
                return True
            items = np.asarray(obs.get("items_position", []), dtype=np.float64).reshape(-1, 3)
            types = np.asarray(obs.get("items_type", []), dtype=np.int64).reshape(-1)
            n = min(len(items), len(types))
            ix, iz, it = items[:n, 0], items[:n, 2], types[:n]
            # Never: an item box on our own path just ahead (it would become a banana in front of us)
            if ((it == BONUS_BOX) & (iz > 0) & (iz < 15) & (np.abs(ix) < 2.5)).any():
                return False
            # A banana on our path ahead -> it becomes a box for us
            if ((it == 1) & (iz > 0) & (iz < 20) & (np.abs(ix) < 2.5)).any():
                self.switch_held = 0
                self.chase_box = 10  # It becomes a box: go and get it
                return True
            # An item box just ahead of a kart ahead of us -> it becomes a banana in front of it
            for kx, kz in zip(x, z):
                if 0 < kz < 40 and (((it == BONUS_BOX) & (iz > kz) & (iz < kz + 15) & (np.abs(ix - kx) < 3)).any()):
                    self.switch_held = 0
                    return True
            return False
        return in_cone  # Unknown item: v1's rule

    def unstick(self, obs, action, speed: float):
        """v3: slow for unstick_steps while racing (e.g. nose in a wall) -> reverse for reverse_steps,
        steering the other way so that the nose comes back toward the road."""
        p = self.p
        if p["unstick_steps"] <= 0:
            return
        if self.reverse_left > 0:
            self.reverse_left -= 1
            action.update(acceleration=0.0, brake=True, nitro=False, drift=False, steer=self.reverse_steer)
            return
        self.slow_steps = self.slow_steps + 1 if (self.steps > START_STEPS and speed < p["unstick_speed"]) else 0
        if self.slow_steps >= p["unstick_steps"]:
            self.slow_steps = 0
            self.reverse_left = p["reverse_steps"]
            self.reverse_steer = -float(action["steer"])
            action.update(acceleration=0.0, brake=True, nitro=False, drift=False, steer=self.reverse_steer)

    def recover(self, obs, action, nodes, offroad: bool):
        p = self.p
        distance = _scalar(obs.get("distance_down_track"))
        self.distances.append(distance)
        if len(self.distances) > p["stuck_window"]:
            del self.distances[0]
        if self.cooldown > 0:
            self.cooldown -= 1
            return
        self.offroad_steps = self.offroad_steps + 1 if offroad else 0
        direction = nodes[1] - nodes[0]
        backwards = float(np.linalg.norm(direction)) > MIN_SEGMENT and direction[1] < -0.5 * float(np.linalg.norm(direction))
        self.wrong_way_steps = self.wrong_way_steps + 1 if backwards else 0
        stuck = (len(self.distances) == p["stuck_window"] and distance > 5.0
                 and max(self.distances) - min(self.distances) < p["stuck_progress"])
        if self.offroad_steps >= p["offroad_steps"] or self.wrong_way_steps >= p["wrong_way_steps"] or stuck:
            action["rescue"] = True
            self.rescues += 1
            self.offroad_steps = self.wrong_way_steps = 0
            self.distances.clear()
            self.cooldown = p["rescue_cooldown"]
