"""Episode-independent helpers extracted from EFE standard/rcb_limited.py.

Upstream commit 3407d5f731a3a2ba8d5db337af41fb8456ae6dec. MIT, see LICENSE.
Recorder and history accept a per-service ring. Episode lifecycle, recovery,
journaling, watchdogs and the associated HTTP layer are outside this extract.
"""
from __future__ import annotations

import math, os, re, tempfile, zlib
from typing import Any, Callable

import numpy as np

from . import rcb1

PROTOCOL = "eai-standard/3.0"
MAX_BODY = 64 * 1024 * 1024
MAX_RESP = 256 * 1024 * 1024
DEPTH_MODES = ("none", "last", "frames")
MAX_FRAMES_PER_CALL = 3000   # images one response may carry (cameras x frames, per-frame depth counted again): the sidecar layer's bound


def check_frames(n_cameras: int, n_frames: int, depth_frames: bool = False, limit: int = MAX_FRAMES_PER_CALL) -> int:
    """The images one call would return (cameras x frames; per-frame depth counted again), refused above `limit`
    (ValueError -> 400, for the adapter to raise before it executes or renders anything): every frame is held in memory
    until the response is sent, so a call without a bound can exhaust the service's memory. The adapter passes the frames
    its Recorder will capture (frames_per_call(), with the Recorder's own `every`) and the limit its /spec states as
    `max_frames_per_call`. A depth frame counts as one image: the Recorder keeps it as it is sent, uint16 mm or float16
    m, at most the bytes of an RGB frame (docs/protocol/tasks.md#modes, the per-call image budget)."""
    n = int(n_cameras) * int(n_frames) * (2 if depth_frames else 1)
    if n > limit:
        raise ValueError(f"this call would return {n} images (cameras x frames, per-frame depth counted again); the limit is "
                         f"max_frames_per_call = {limit}: ask for fewer cameras, a lower video_fps or a shorter call")
    return n


def frames_per_call(steps: int, every: int) -> int:
    """The frames per camera a Recorder filming every `every` clock ticks captures over a call of `steps` control
    steps: the forced first and last frame and one every `every` steps, at most steps // every + 2. `every` is the
    stride the Recorder is given (round(control_hz / video_fps)), not the requested fps: the count is of real captures."""
    return int(steps) // max(1, int(every)) + 2
DEPTH_MAX_M = 65.535                                        # uint16 millimetres; a farther surface reads 0 (no reading)
DEPTH_NOISE = os.environ.get("RCB_DEPTH_NOISE", "off").strip().lower()   # off | realsense
_RNG = np.random.default_rng(int(os.environ.get("RCB_DEPTH_NOISE_SEED", "0")))
PROPRIO_GROUPS_REQUIRED = ("joint_pos", "joint_vel", "gripper_opening", "tcp_pose", "joint_effort")
PART_PREFIXES = ("video/", "frames/", "last/", "last_depth/", "depth_frames/", "depth/", "extrinsic_cv/")
PART_NAMES = ("proprio", "frame_step", "frame_time_s")


# ---------------------------------------------------------------- depth
def depth_mode(meta: dict) -> str:
    """The request's depth mode: "none" | "last" | "frames" (field `depth`), or "legacy" for a request that
    sets `include_depth: true` and no `depth` (answered as the sidecar layer does: `depth/<cam>` float16 (N,H,W) metres)."""
    d = meta.get("depth")
    if d is None or d is False:
        return "legacy" if meta.get("include_depth") is True else "none"
    if d is True:
        return "last"
    if isinstance(d, str) and d in DEPTH_MODES:
        return d
    raise ValueError(f"depth must be one of {'|'.join(DEPTH_MODES)} (got {d!r})")


def clean_depth(z) -> np.ndarray:
    """float32 z-depth in metres: non-finite, negative and beyond-range pixels read 0 (no reading); the optional
    RCB_DEPTH_NOISE=realsense model (sigma = 2 mm + 2.5 mm * z^2, 1 % dropouts) is applied here, after rendering, so it
    never touches physics."""
    z = np.asarray(z, dtype=np.float32).copy()
    if z.ndim == 3 and z.shape[-1] == 1:
        z = z[..., 0]
    bad = ~np.isfinite(z) | (z <= 0) | (z > DEPTH_MAX_M)
    z[bad] = 0.0
    if DEPTH_NOISE == "realsense":
        valid = z > 0
        z = z + _RNG.normal(0.0, 1.0, z.shape).astype(np.float32) * (0.002 + 0.0025 * z * z)
        z[_RNG.random(z.shape) < 0.01] = 0.0
        z[~valid] = 0.0
        z[(z < 0) | (z > DEPTH_MAX_M)] = 0.0
    return z.astype(np.float32)


def depth_mm(z) -> np.ndarray:
    """Metres -> C-order uint16 millimetres (0 = no reading), one frame at a time: what depth_frames/<cam> carries."""
    mm = np.rint(np.asarray(z, dtype=np.float64) * 1000.0)
    mm[(mm < 0) | (mm > 65535)] = 0
    return np.ascontiguousarray(mm.astype("<u2"))


class Deflate:
    """depth_frames/<cam> not compressed yet: a list of depth_mm() frames that encode_response() compresses only while
    they still fit in the response (compression stops as soon as its output passes the room left). Its zlib bytes are
    the same as zlib.compress of the stacked frames; until then len() is an upper bound of their length."""

    def __init__(self, frames: list):
        self.frames = frames
        n = sum(int(f.nbytes) for f in frames)
        self.bound = n + n // 1000 + 64            # zlib's worst case: stored blocks (5 bytes per 64 KiB) and its framing

    def __len__(self) -> int:
        return self.bound

    def compress(self, limit: int):
        """The zlib bytes, or None (the frames let go of) once they pass `limit` bytes: then they cannot be sent."""
        z, out, a = zlib.compressobj(1), bytearray(), self.frames
        a.reverse()                                # each frame is let go of once it is compressed
        while a:
            out += z.compress(a.pop())
            if len(out) > limit:
                a.clear()
                return None
        out += z.flush()
        return out if len(out) <= limit else None


def depth_frames_part(name: str, stack) -> tuple[str, str, bytes, dict]:
    """(N,H,W) metres, or a list of N depth_mm() frames (Deflate: compressed in encode_response, if it is sent) -> an
    RCB1 "bytes" part: zlib of C-order uint16 millimetres (0 = no reading). Clients that do not know it keep the raw
    bytes and ignore it; rcb_client decodes it back to float32 metres."""
    if not isinstance(stack, list):
        a = depth_mm(stack)
        return (name, "bytes", zlib.compress(a.tobytes(), 1), {"codec": "zlib", "dtype": "uint16", "shape": list(a.shape), "unit": "mm"})
    shape = [len(stack), *stack[0].shape] if stack else [0]
    return (name, "bytes", Deflate(stack), {"codec": "zlib", "dtype": "uint16", "shape": shape, "unit": "mm"})


def encode_mp4(frames, fps: float) -> bytes:
    """H.264 mp4 (yuv420p, faststart) of uint8 (N,H,W,3) frames (an array or a list of (H,W,3) frames): the same
    encoding every service uses."""
    import imageio.v2 as imageio
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        path = tf.name
    try:
        with imageio.get_writer(path, format="FFMPEG", mode="I", fps=fps, codec="libx264", macro_block_size=1,
                                output_params=["-movflags", "+faststart", "-pix_fmt", "yuv420p"]) as w:
            for f in frames:
                w.append_data(np.ascontiguousarray(f))
        return open(path, "rb").read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------- recording what the cameras see during one call
class Recorder:
    """Frames of the requested cameras every `every` clock ticks, plus forced first/last frames; for every frame the
    proprio row, the clock (step index), each camera's extrinsics and, if asked, its depth. All arrays share one frame
    axis N: frames/<cam>, the mp4's frames, proprio, frame_step, frame_time_s, extrinsic_cv/<cam>, depth_frames/<cam>."""

    def __init__(self, cameras, every: int, grab: Callable, proprio_row: Callable, extrinsics: Callable, clock: Callable,
                 depth: str = "none", clock_hz: float = 1.0, max_images: int | None = None, ring=None):
        if depth not in DEPTH_MODES + ("legacy",):
            raise ValueError(f"bad depth mode {depth!r}")
        self.cams = list(dict.fromkeys(cameras)); self.every = max(1, int(every)); self.mode = depth; self.hz = float(clock_hz)
        # max_images: a call whose length is known only while it runs (ee_pose rows, a watch that ends with the
        # episode) stops filming at the budget; the forced first and last frames are always taken (`skipped` counts
        # the frames not taken)
        self.max_images, self.skipped = max_images, 0
        self.per_frame = len(self.cams) * (2 if depth in ("frames", "legacy") else 1)
        self.ring = RING if ring is None else ring
        self._grab, self._prop, self._ext, self._clock = grab, proprio_row, extrinsics, clock
        self.frames: dict = {c: [] for c in self.cams}; self.depth: dict = {c: [] for c in self.cams}
        self.ext: dict = {c: [] for c in self.cams}; self.last_depth: dict = {}
        self.prop: list = []; self.steps: list = []; self.n = 0; self.missing = 0
        self._cap = None                    # (step, {cam: rgb}, {cam: ext}, proprio) of the last capture (RING)

    def tick(self, force: bool = False, last: bool = False) -> None:
        if force or last or self.n % self.every == 0:
            if (not (force or last) and self.max_images is not None
                    and (len(self.steps) + 2) * self.per_frame > self.max_images):
                self.skipped += 1                # the budget keeps room for the last frame
                self._skip()
            else:
                self._capture(last)
        self.n += 1
        self.ring.feed(self, last)                # the standard recorder (eai-standard/3.0)

    def _skip(self) -> None:
        """A frame not taken past the budget (max_images). Nothing here; a service whose live video records only the
        states a call rendered overrides it to render the frame anyway (not kept in the response)."""

    def _capture(self, last: bool) -> None:
        want = self.mode in ("frames", "legacy") or (last and self.mode == "last")
        rgb, dep = self._grab(self.cams, want)
        ext = self._ext(self.cams)
        for c in self.cams:
            img = rgb.get(c)
            if img is not None:
                img = np.ascontiguousarray(np.asarray(img)[..., :3].astype(np.uint8))
            else:                  # a camera that failed to render: a black frame (sized in parts()) keeps one frame axis
                self.missing += 1
            self.frames[c].append(img)
            e = ext.get(c)
            self.ext[c].append(np.full((3, 4), np.nan) if e is None else np.asarray(e, dtype=np.float64).reshape(3, 4))
            if want:
                d = dep.get(c)
                if d is None:
                    d = np.zeros(img.shape[:2] if img is not None else (1, 1), np.float32)
                else:
                    d = clean_depth(d)
                if img is not None and d.shape != img.shape[:2]:
                    raise RuntimeError(f"depth of {c} is {d.shape}, its RGB {img.shape[:2]}: they must be pixel-aligned")
                if self.mode == "frames":    # kept as it is sent: uint16 mm (2 bytes a pixel, an RGB frame has 3)
                    self.depth[c].append(depth_mm(d))
                elif self.mode == "legacy":  # float16 metres
                    self.depth[c].append(d.astype(np.float16))
                if last or self.mode == "frames":
                    self.last_depth[c] = d
        self.prop.append(np.asarray(self._prop(), dtype=np.float32).reshape(-1))
        self.steps.append(int(self._clock()))
        self._cap = (self.steps[-1], {c: self.frames[c][-1] for c in self.cams}, {c: self.ext[c][-1] for c in self.cams},
                     self.prop[-1])

    def parts(self, video: str, fps: int) -> list:
        if self.mode == "last" and not self.last_depth and self.prop:   # no last=True tick: the state has not moved since
            _, dep = self._grab(self.cams, True)
            self.last_depth = {c: clean_depth(dep[c]) for c in self.cams if c in dep}
        out = []
        for c in self.cams:
            frames = self.frames[c]
            good = [f for f in frames if f is not None]
            hw = good[-1].shape[:2] if good else (1, 1)
            if len(good) < len(frames):
                frames[:] = [f if f is not None else np.zeros(hw + (3,), np.uint8) for f in frames]
                self.depth[c] = [d if d.shape == hw else np.zeros(hw, d.dtype) for d in self.depth[c]]
                if c in self.last_depth and self.last_depth[c].shape != hw:
                    self.last_depth[c] = np.zeros(hw, np.float32)
            del good
            # One copy of the frames: no np.stack; frames/<cam> is written into the body from this list (rcb1.Frames,
            # which empties it), the mp4 is encoded from it, and a list nothing sends is let go of here.
            if video in ("mp4", "both") and frames:
                out.append((f"video/{c}", "mp4", encode_mp4(frames, fps), {"fps": fps, "n": int(len(frames))}))
            last = frames[-1] if frames else None
            if video in ("frames", "both"):
                out.append(rcb1.frames_part(f"frames/{c}", frames, empty=np.zeros((0, 1, 1, 3), np.uint8)))
            self.frames[c] = []
            if last is not None:
                out.append(rcb1.array_part(f"last/{c}", last))
            out.append(rcb1.array_part(f"extrinsic_cv/{c}", np.stack(self.ext[c]) if self.ext[c] else np.zeros((0, 3, 4))))
            if self.mode in ("last", "frames") and c in self.last_depth:
                out.append(rcb1.array_part(f"last_depth/{c}", self.last_depth[c]))
            if self.mode == "frames" and self.depth[c]:
                out.append(depth_frames_part(f"depth_frames/{c}", self.depth[c]))
            if self.mode == "legacy" and self.depth[c]:
                out.append(rcb1.frames_part(f"depth/{c}", self.depth[c]))
            self.depth[c] = []
        out.append(rcb1.array_part("proprio", np.stack(self.prop) if self.prop else np.zeros((0, 0), np.float32)))
        st = np.asarray(self.steps, dtype=np.int64)
        out.append(rcb1.array_part("frame_step", st))
        out.append(rcb1.array_part("frame_time_s", st.astype(np.float64) / self.hz))
        return out


def encode_response(meta: dict, parts: list, max_bytes: int = MAX_RESP) -> bytes:
    """The RCB1 body; over `max_bytes` the per-frame depth goes first, then the raw frames (mp4, last frames, last
    depth, proprio and the per-frame arrays always stay), and meta["degraded"] says what was dropped. The size is known
    from the parts before anything is built (rcb1.size), so the body is built once. The per-frame depth (Deflate) is
    compressed only while it fits in the room the rest of the response leaves: compression stops as soon as its output
    passes it, and the depth is then dropped. A dropped part is let go of at once (`parts` is edited in place), so
    the peak is the captured frames plus one body."""
    if not isinstance(parts, list):
        parts = list(parts)
    if any(isinstance(p[2], Deflate) for p in parts):
        room = max_bytes - rcb1.size(meta, [(n, k, b"" if isinstance(b, Deflate) else b, e) for n, k, b, e in parts])
        for i, (n, k, b, e) in enumerate(parts):
            if isinstance(b, Deflate):
                z = b.compress(room) if room >= 0 else None
                if z is None:                        # over the limit: kept as its upper bound, dropped below
                    b.frames.clear()
                    room = -1
                else:
                    parts[i] = (n, k, z, e)
                    room -= len(z)
    dropped, m = [], meta
    for prefixes in (("depth_frames/", "depth/"), ("frames/",)):
        if rcb1.size(m, parts) <= max_bytes:
            break
        keep = [p for p in parts if not p[0].startswith(prefixes)]
        if len(keep) < len(parts):
            for p in parts:
                if p[0].startswith(prefixes) and isinstance(p[2], rcb1.Frames):
                    p[2].arrays.clear()              # not sent: let go of its frames now
                elif p[0].startswith(prefixes) and isinstance(p[2], Deflate):
                    p[2].frames.clear()
            parts[:] = keep; dropped += [x.rstrip("/") for x in prefixes]
            m = {**meta, "degraded": f"response over {max_bytes} bytes: {', '.join(dropped)} dropped"}
    return rcb1.encode(m, parts)


# ---------------------------------------------------------------- kinematics
def _vec(x, n: int, what: str) -> list:
    if not isinstance(x, list) or len(x) != n or any(type(v) not in (int, float) or not _finite(v) for v in x):
        raise ValueError(f"{what} must be {n} finite numbers")
    return [float(v) for v in x]


def _pose(x, what: str) -> list:
    p = _vec(x, 7, what)
    scale = max(abs(v) for v in p[3:])
    q = [v / scale for v in p[3:]] if scale else p[3:]
    nq = math.hypot(*q)
    if scale * nq < 1e-6:
        raise ValueError(f"{what}: quaternion has zero norm")
    return p[:3] + [v / nq for v in q]


def parse_kinematics(body: dict, kin: dict) -> dict:
    """Validate a /kinematics request against spec["kinematics"] (ValueError -> 400). Returns
    {"op": "fk", "q", "links", "base_pose"} or {"op": "ik", "targets": {frame: pose7}, "seed", "base_pose", "tol_pos_m",
    "tol_rot_rad", "max_iters"}; poses are x y z + a unit quaternion in the spec's order; q follows kin["joint_names"]."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    op = body.get("op"); n = len(kin["joint_names"])
    base = None
    if body.get("base_pose") is not None:
        if kin.get("frame") != "base":
            raise ValueError("base_pose is only accepted by a mobile robot (spec kinematics.frame == 'base')")
        base = _pose(body["base_pose"], "base_pose")
    if op == "fk":
        links = body.get("links", list(kin["links"]))
        if not isinstance(links, list) or any(l not in kin["links"] for l in links):
            raise ValueError(f"links must be a list of names from spec kinematics.links: {kin['links']}")
        return {"op": "fk", "q": _vec(body.get("q"), n, "q"), "links": links or list(kin["links"]), "base_pose": base}
    if op == "ik":
        tg = body.get("targets")
        if not isinstance(tg, dict) or not tg or any(k not in kin["ik_targets"] for k in tg):
            raise ValueError(f"targets must map frames from spec kinematics.ik_targets {kin['ik_targets']} to poses")
        ik = kin.get("ik", {})
        seed = None if body.get("seed") is None else _vec(body["seed"], n, "seed")
        defaults = {"tol_pos_m": 0.005, "tol_rot_rad": 0.05, "max_iters": 200}
        opt = {key: _real(body, key) if key in body else ik.get(key, value) for key, value in defaults.items()}
        tol_p, tol_r, it = (opt[key] for key in defaults)
        if (None in (tol_p, tol_r, it) or not (1e-5 <= tol_p <= 0.5 and 1e-4 <= tol_r <= 3.2 and 1 <= it <= 5000)
                or int(it) != it):
            raise ValueError("tol_pos_m in [1e-5, 0.5], tol_rot_rad in [1e-4, 3.2], max_iters in [1, 5000]")
        return {"op": "ik", "targets": {k: _pose(v, f"targets[{k}]") for k, v in tg.items()}, "seed": seed, "base_pose": base,
                "tol_pos_m": tol_p, "tol_rot_rad": tol_r, "max_iters": int(it)}
    raise ValueError("op must be 'fk' or 'ik'")


def fk_response(poses: dict, frame: str) -> dict:
    return {"ok": True, "op": "fk", "frame": frame, "poses": {k: [float(v) for v in np.asarray(p, dtype=np.float64).reshape(7)] for k, p in poses.items()}}


def ik_response(q, ok: bool, errors: dict, frame: str, note: str | None = None) -> dict:
    """errors: {frame: (position error m, rotation error rad)} of the returned q (None / non-finite -> null: no solution)."""
    fin = lambda v: float(v) if v is not None and math.isfinite(float(v)) else None  # noqa: E731
    out = {"ok": bool(ok), "op": "ik", "frame": frame, "q": None if q is None else [float(v) for v in np.asarray(q).reshape(-1)],
           "error": {k: {"pos_m": fin(e[0]), "rot_rad": fin(e[1])} for k, e in errors.items()}}
    if note:
        out["note"] = note
    return out


def quat_angle(q1, q2) -> float:
    """Rotation angle (rad) between two unit quaternions of the same order."""
    d = abs(float(np.dot(np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64))))
    return 2.0 * math.acos(min(1.0, d))


# ---------------------------------------------------------------- /spec self-check
FORBIDDEN_KEY = re.compile(r"mask|segment|semantic(?!s$)|instance_?id|bbox|bounding|categor|object|\bobj_|label|mass|friction|"
                           r"restitution|inertia|density|damping|stiffness", re.I)
GAIN_PATHS = ("robot_spec.controller",)      # joint drive gains (stiffness, damping) are the robot's own, and allowed there
POSITION_KEY = re.compile(r"(?:^|_)(?:pos|position|positions|pose|poses|origin|location|coords?|coordinates|world|translation)(?:_|$)|"
                          r"(?:^|_)cent(?:er|re)s?(?:_|$)|(?:^|_)xyz?$|(?:^|_)(?:top|surface|floor|table|plane|height|elevation)?_?z$", re.I)
WORLD_TEXT = re.compile(r"\bworld\s+[xyz]\s*=", re.I)
COORDS = re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*(?:,\s*-?\d+(?:\.\d+)?\s*)?\)")


def world_text(s: str) -> bool:
    """A text that gives a world coordinate: a pixel-to-world formula, or a coordinate tuple with a decimal point that is
    not the robot's own pose ("robot base at (0, 0, 1.08)" stays)."""
    return bool(WORLD_TEXT.search(s)) or any("." in m.group(0) and not re.search(r"base|robot|origin", s[max(0, m.start() - 40):m.start()], re.I)
                                             for m in COORDS.finditer(s))
CONVENTIONS = {"static.floor_z": 0.0}       # BEHAVIOR: the floor is the plane z = 0 (the world frame's definition)


def static_positions(obj: Any, path: str = "static") -> list[str]:
    """Paths in /spec static that say WHERE something is (keys naming positions, heights, centres; texts with world
    coordinates). Names, inventories, sizes and colours may stay in static; positions never (docs § Never provided)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if POSITION_KEY.search(str(k)) and CONVENTIONS.get(p, object()) != v:
                out.append(p)
            else:
                out += static_positions(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += static_positions(v, f"{path}[{i}]")
    elif isinstance(obj, str) and world_text(obj):
        out.append(path)
    return out


SPEC_REQUIRED = ("protocol", "simulator", "robot", "task_text", "control_hz", "cameras", "default_cameras",
                 "action_types", "proprio_layout", "proprio_groups", "static", "world", "budget", "robot_spec", "kinematics", "depth")


def forbidden_keys(obj: Any, path: str = "", skip: tuple = ()) -> list[str]:
    """Key paths that name something the protocol never provides (key paths in `skip` are not searched)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if p in skip:
                continue
            if FORBIDDEN_KEY.search(str(k)) and not (re.search(r"damping|stiffness", str(k), re.I) and p.startswith(GAIN_PATHS)):
                out.append(p)
            out += forbidden_keys(v, p, skip)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += forbidden_keys(v, f"{path}[{i}]", skip)
    return out


def check_spec(spec: dict) -> None:
    """Raise if /spec is not a complete spec or names anything forbidden (run at startup, before binding :8000)."""
    miss = [k for k in SPEC_REQUIRED if k not in spec]
    if miss:
        raise RuntimeError(f"/spec misses {miss}")
    if spec["protocol"] != PROTOCOL:
        raise RuntimeError(f"/spec protocol {spec['protocol']!r} != {PROTOCOL}")
    bad = forbidden_keys(spec, skip=())
    if bad:
        raise RuntimeError(f"/spec names forbidden fields: {bad}")
    pos = static_positions(spec["static"])
    if pos:
        raise RuntimeError(f"/spec static says where things are (never provided): {pos}")
    lay = spec["proprio_layout"]
    if len(set(lay)) != len(lay):
        raise RuntimeError("proprio_layout names are not unique")
    for g in PROPRIO_GROUPS_REQUIRED:
        if g not in spec["proprio_groups"]:
            raise RuntimeError(f"proprio_groups misses {g}")
    for g, (first, n, _meaning) in spec["proprio_groups"].items():
        if not (0 <= first and first + n <= len(lay)):
            raise RuntimeError(f"proprio group {g} [{first}, +{n}) outside the {len(lay)} columns")
    kin = spec["kinematics"]
    for k in ("endpoint", "joint_names", "frame", "quaternion_order", "links", "tcp_frames", "ee_frames", "ik_targets"):
        if k not in kin:
            raise RuntimeError(f"kinematics misses {k}")
    if any(j not in lay for j in kin["joint_names"]):
        raise RuntimeError("kinematics.joint_names must be proprio_layout columns (the measured joint positions)")
    if any(f not in kin["links"] for f in list(kin["tcp_frames"]) + list(kin["ee_frames"]) + list(kin["ik_targets"])):
        raise RuntimeError("kinematics tcp_frames / ee_frames / ik_targets must be listed in kinematics.links")
    if spec["proprio_groups"]["tcp_pose"][1] != 7 * len(kin["tcp_frames"]):
        raise RuntimeError("proprio group tcp_pose must hold 7 columns per kinematics.tcp_frames entry")
    for c, cam in spec["cameras"].items():
        for k in ("rgb", "depth", "mounted", "resolution", "intrinsic_cv", "mount"):
            if k not in cam:
                raise RuntimeError(f"cameras.{c} misses {k}")
        if cam["mount"].get("type") not in ("static", "link"):
            raise RuntimeError(f"cameras.{c}.mount.type must be static|link")
    if any(c not in spec["cameras"] for c in spec["default_cameras"]):
        raise RuntimeError("default_cameras must be cameras")


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError, OverflowError):
        return False


def parse_request(path: str, meta, parts: dict):
    """What every adapter needs checked before it touches the simulator (ValueError -> 400; docs/protocol/eai-standard.md#errors: a malformed
    request steps no physics and never ends the episode, whatever is wrong with it: a JSON object where rows are
    expected, a number too large for a float, NaN, a field of the wrong JSON type). Returns the action rows of a
    /submit as a float64 array (shape and limits are the adapter's to check), None for /observe."""
    if not isinstance(meta, dict):
        raise ValueError("the request's meta must be a JSON object")
    for k in ("dt", "seconds", "video_fps"):
        if meta.get(k) is not None and not _finite(meta[k]):
            raise ValueError(f"{k} must be a finite number (got {meta[k]!r:.60})")
    for k in ("type", "interpolate", "video"):
        if meta.get(k) is not None and not isinstance(meta[k], str):
            raise ValueError(f"{k} must be a string (got {meta[k]!r:.60})")
    cams = meta.get("cameras")
    if cams is not None and not (isinstance(cams, (list, tuple)) and all(isinstance(c, str) for c in cams)):
        raise ValueError("cameras must be a list of camera names")
    if cams is not None:   # each camera once, in the order asked for: N copies of a name were rendered and returned N * N times
        meta["cameras"] = list(dict.fromkeys(cams))
    if path != "/submit":
        return None
    try:
        src = parts["actions"]["data"] if "actions" in parts else meta.get("actions", [])
        if src is None or isinstance(src, (dict, str, bytes)):
            raise TypeError(f"got {type(src).__name__}")
        A = np.asarray(src, dtype=np.float64)
    except (TypeError, ValueError, OverflowError, AttributeError, KeyError) as exc:
        raise ValueError("actions must be an RCB1 array part `actions` or a JSON list of rows of numbers "
                         f"({type(exc).__name__}: {str(exc)[:120]})") from None
    if not np.all(np.isfinite(A)):
        raise ValueError("actions contain NaN/inf")
    return A


# ---------------------------------------------------------------- observe reads, hold chunks, the recorder
CAMERA_FPS = float(os.environ.get("RCB_CAMERA_FPS") or 10.0)       # the standard recorder's frame rate (robot time)
LOOKBACK_S = float(os.environ.get("RCB_LOOKBACK_S") or 3.0)        # robot seconds of recorded frames kept (the ring)
OBSERVE_SECONDS_GONE = ('observe never lets time pass (eai-standard/3.0): to let n seconds pass, submit a hold chunk '
                        '{"type": <type>, "interpolate": "hold", "seconds": n} with no rows; last_s = n returns the frames '
                        'recorded in the last n seconds')
VIDEO_MODES = ("mp4", "frames", "both", "none")
INTERPOLATIONS = ("linear", "hold")
MAX_VIDEO_FPS = 30           # video_fps in [1, 30] (the sidecar layer's bound); an adapter with a faster control rate may go up to it,
                             # and one that declares /spec.max_video_fps is held to that instead
PLANNER_TYPES = ("ee_pose",)  # rows the benchmark's planner executes (their dt is the planner's): no rows x dt cap here
NUMBER_FIELDS = ("dt", "seconds", "video_fps", "last_s")


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _real(meta: dict, key: str) -> float | None:
    """meta[key] as a float: a JSON number (not a boolean, not a string), finite; None when absent or null. ValueError
    (400) otherwise -- what every layer answers (the sidecar layer, the realtime layer)."""
    v = meta.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or _num(v) is None:
        raise ValueError(f"{key} must be a finite number (got {v!r:.60})")
    return float(v)


def max_video_fps(spec: dict) -> float:
    """The highest video_fps this service takes: /spec.max_video_fps where the adapter declares it, else 30 (or the
    control rate, where that is higher: at most one frame per control step)."""
    own = spec.get("max_video_fps")
    if isinstance(own, (int, float)) and not isinstance(own, bool) and own >= 1:
        return float(own)
    return max(float(MAX_VIDEO_FPS), _num(spec.get("control_hz")) or 0.0)


def check_common(path: str, meta: dict, spec: dict) -> None:
    """The 400s every layer answers before anything runs (docs/protocol/eai-standard.md, Errors; the OpenAPI
    BadRequest), checked here so that no adapter can miss one: the numeric fields are JSON numbers, video_fps in
    [1, max_video_fps], and on /submit interpolate is linear or hold. A chunk's rows x dt cap is checked in
    standard_call once the rows are parsed. A null numeric field is absent (as in every layer): it is dropped here, so
    no adapter reads a None (the toy's float(meta.get("seconds", 0)) raised, and a 500 ended the episode)."""
    for k in NUMBER_FIELDS:
        if k in meta and meta[k] is None:
            del meta[k]
        _real(meta, k)
    fps = _real(meta, "video_fps")
    if fps is not None and not 1.0 <= fps <= max_video_fps(spec) + 1e-9:
        raise ValueError(f"video_fps must be in [1, {max_video_fps(spec):g}] (got {meta['video_fps']!r:.60})")
    if path == "/submit" and meta.get("interpolate") is not None and meta["interpolate"] not in INTERPOLATIONS:
        raise ValueError(f"interpolate must be one of {list(INTERPOLATIONS)} (got {meta['interpolate']!r:.60})")


def check_chunk(meta: dict, A, spec: dict) -> None:
    """A chunk with rows covers at most max_chunk_s: rows x dt (dt: the request's, else one control period), for every
    type whose rows are dt apart (not a planner type, PLANNER_TYPES)."""
    if meta.get("type") in PLANNER_TYPES or getattr(A, "ndim", 0) < 1:
        return
    hz = _num(spec.get("control_hz")) or 0.0
    dt = _real(meta, "dt") or (1.0 / hz if hz > 0 else None)
    cap = _num(spec.get("max_chunk_s"))
    if dt is None or cap is None:
        return
    if int(A.shape[0]) * dt > cap + 1e-9:
        raise ValueError(f"the chunk covers {int(A.shape[0]) * dt:g} s ({int(A.shape[0])} rows x {dt:g} s): more than "
                         f"max_chunk_s = {cap:g}")


class StandardRing:
    """The standard recorder (eai-standard/3.0): while a /submit runs (a hold chunk too), every 1 / RCB_CAMERA_FPS of robot
    time the RGB frame of every /spec camera, each camera's extrinsics, the proprio row and the control step go into a
    ring of the last RCB_LOOKBACK_S robot seconds; /observe last_s = n reads it (the world is frozen between submits, so
    nothing is recorded outside them). Fed by Recorder.tick, which hands over what the call's own Recorder grabbed at the
    same step (one render per camera and step); the rest is grabbed with the Recorder's own callables. No depth. A step
    clock that goes back (a reset, a new episode) empties it; a process restart starts it empty."""

    def __init__(self):
        self.cams: list = []; self.hz = 0.0; self.every = 1; self.keep = 0
        self.active = False
        self.enabled = True             # Service(record_frames=False): no recorder, last_s answers the current frame
        self.frames: list = []          # [(step, {cam: uint8 HxWx3}, {cam: (3,4)}, proprio row)], oldest first

    def configure(self, spec: dict) -> None:
        cams = spec.get("cameras") or {}
        self.cams = list(cams.keys() if isinstance(cams, dict) else cams)
        self.hz = float(_num(spec.get("control_hz")) or 0.0)
        fps = min(max(CAMERA_FPS, 1e-3), self.hz) if self.hz > 0 else CAMERA_FPS
        self.every = max(1, int(round(self.hz / fps))) if self.hz > 0 else 1
        self.keep = int(round(LOOKBACK_S * self.hz)) if self.hz > 0 else 0

    @property
    def fps(self) -> float:
        return self.hz / self.every if self.hz > 0 else CAMERA_FPS

    def spec(self) -> dict:
        if not self.enabled:
            return {"cameras": [], "fps": round(self.fps, 3), "buffer_s": LOOKBACK_S,
                    "records": "nothing: last_s returns the current frame", "depth": []}
        return {"cameras": list(self.cams), "fps": round(self.fps, 3), "buffer_s": LOOKBACK_S, "records": "during /submit",
                "depth": []}                 # RGB only: depth comes with the current frame (last_s = 0)

    def clear(self) -> None:
        self.frames = []

    def feed(self, rec, last: bool = False) -> None:
        if not self.active or not self.enabled or not self.cams:
            return
        step = int(rec._clock())
        if self.frames and step < self.frames[-1][0]:
            self.frames = []                 # the step clock went back: another episode
        if self.frames and not last and step - self.frames[-1][0] < self.every:
            return
        if self.frames and step == self.frames[-1][0]:
            self.frames.pop()                # the newest state of that step replaces it
        cap = getattr(rec, "_cap", None)
        imgs, ext, prop = {}, {}, None
        if cap is not None and cap[0] == step:
            imgs = {c: cap[1][c] for c in self.cams if cap[1].get(c) is not None}
            ext = {c: cap[2][c] for c in imgs}
            prop = cap[3]
        miss = [c for c in self.cams if c not in imgs]
        if miss:
            rgb, _ = rec._grab(miss, False)
            e = rec._ext(miss)
            for c in miss:
                img = rgb.get(c)
                if img is None:
                    continue
                imgs[c] = np.ascontiguousarray(np.asarray(img)[..., :3].astype(np.uint8))
                ec = e.get(c)
                ext[c] = np.full((3, 4), np.nan) if ec is None else np.asarray(ec, dtype=np.float64).reshape(3, 4)
        if prop is None:
            prop = np.asarray(rec._prop(), dtype=np.float32).reshape(-1)
        self.frames.append((step, imgs, ext, prop))
        lo = step - self.keep
        while self.frames and self.frames[0][0] < lo:
            self.frames.pop(0)

    def select(self, last_s: float, fps: float) -> list:
        """The frames of the last `last_s` robot seconds, `fps` apart (the newest always), oldest first."""
        if not self.frames:
            return []
        newest = self.frames[-1][0]
        lo = newest - int(round(min(last_s, LOOKBACK_S) * self.hz))
        stride = max(1, int(round(self.hz / fps))) if fps and self.hz > 0 else self.every
        out, prev = [], None
        for f in reversed(self.frames):
            if f[0] < lo:
                break
            if prev is None or prev - f[0] >= stride:
                out.append(f); prev = f[0]
        return out[::-1]


RING = StandardRing()


def _spec_types(spec: dict) -> list:
    return [t for t in (spec.get("action_types") or {}) if t != "not_yet"]


def hold_request(meta: dict, parts: dict, spec: dict):
    """(type, seconds to run, seconds as sent) of a rows-free hold chunk {"type", "interpolate": "hold", "seconds": n}
    (the seconds to run are at least one control step); None for a chunk with rows. ValueError (400) for rows together
    with seconds, or a malformed hold chunk."""
    sec = meta.get("seconds")
    part = parts.get("actions")
    data = part.get("data") if isinstance(part, dict) else part
    rows = ((part is not None and data is not None and np.size(data) > 0)
            or meta.get("actions") not in (None, []) or meta.get("rows") not in (None, []))
    if sec is None:
        return None
    s = _real(meta, "seconds")
    if rows:
        raise ValueError("a chunk with rows takes no `seconds` (its rows and dt say how long it runs); a hold chunk "
                         '{"type": <type>, "interpolate": "hold", "seconds": n} has no rows')
    if meta.get("interpolate") != "hold":
        raise ValueError('a chunk without rows is a hold chunk: {"type": <type>, "interpolate": "hold", "seconds": n}')
    types = _spec_types(spec)
    if meta.get("type") not in types:
        raise ValueError(f"type must be one of {sorted(types)}")
    cap = _num(spec.get("max_chunk_s")) or 10.0
    if not 0.0 < s <= cap + 1e-9:
        raise ValueError(f"seconds must be in (0, {cap:g}] (max_chunk_s)")
    hz = _num(spec.get("control_hz")) or 0.0
    sent = s
    if hz > 0 and round(s * hz) < 1:
        s = 1.0 / hz                         # at least one control step (planned_duration_s stays what was sent)
    return meta["type"], s, sent


def observe_history(spec, observe, meta: dict, last_s: float, ring):
    """/observe last_s = n > 0 from the ring: the adapter answers last_s = 0 (its meta, the current last/ frames and
    last depth), and the ring's frames replace its frames, video, extrinsics, proprio rows and frame steps."""
    cams = meta.get("cameras")
    if cams is None:
        cams = spec.get("default_cameras") or ring.cams
    cams = list(dict.fromkeys(cams))
    unknown = [c for c in cams if c not in ring.cams]
    if unknown:
        raise ValueError(f"unknown camera(s) {unknown}; the recorder records {ring.cams}")
    dmode = depth_mode(meta)
    if dmode in ("frames", "legacy"):
        raise ValueError("depth with last_s > 0: the recorder keeps no depth for these cameras (spec "
                         "timing.recorder.depth lists the cameras it keeps depth for): ask for depth with last_s = 0 "
                         "(depth: \"last\")")
    video = meta.get("video", "frames")
    if video not in VIDEO_MODES:
        raise ValueError(f"video must be one of {list(VIDEO_MODES)}")
    fps = _num(meta.get("video_fps")) or ring.fps
    if fps <= 0:
        raise ValueError("video_fps must be positive")
    sel = ring.select(last_s, fps)
    base = {k: v for k, v in meta.items() if k not in ("last_s", "seconds", "video")}
    out, blobs = observe({**base, "video": "frames"})
    cs = out.get("control_steps")
    if sel and isinstance(cs, (int, float)) and int(cs) < sel[-1][0]:
        ring.clear(); sel = []               # recorded in another episode (a reset): nothing of this one yet
    if not sel:
        return {**out, "last_s": 0.0}, blobs
    keep = [p for p in blobs if p[0].startswith(("last/", "last_depth/"))]
    parts = []
    hz = ring.hz or 1.0
    gap = (sel[-1][0] - sel[0][0]) / (len(sel) - 1) if len(sel) > 1 else 0
    rate = hz / gap if gap and ring.hz else float(max(1, int(round(fps))))   # the frames' real rate, as the sidecar layer's
    for c in cams:
        good = [f[1][c] for f in sel if f[1].get(c) is not None]
        hw = good[-1].shape[:2] if good else (1, 1)
        frames = [f[1][c] if f[1].get(c) is not None else np.zeros(hw + (3,), np.uint8) for f in sel]
        if video in ("mp4", "both"):
            parts.append((f"video/{c}", "mp4", encode_mp4(frames, rate), {"fps": round(rate, 3), "n": len(frames)}))
        if video in ("frames", "both"):
            parts.append(rcb1.frames_part(f"frames/{c}", list(frames)))
        parts.append(rcb1.array_part(f"extrinsic_cv/{c}", np.stack([f[2].get(c, np.full((3, 4), np.nan)) for f in sel])))
    parts += keep
    parts.append(rcb1.array_part("proprio", np.stack([f[3] for f in sel]).astype(np.float32)))
    st = np.asarray([f[0] for f in sel], dtype=np.int64)
    parts.append(rcb1.array_part("frame_step", st))
    parts.append(rcb1.array_part("frame_time_s", st.astype(np.float64) / hz))
    return {**out, "last_s": round((sel[-1][0] - sel[0][0]) / hz, 4), "frame_step": int(sel[-1][0])}, parts


IMAGE_PARTS = ("last/", "frames/", "video/")


def with_frame_step(out: dict, blobs: list) -> tuple[dict, list]:
    """meta.frame_step (eai-standard/3.0) on every answer that carries images: the control step of its newest image (the
    last value of the frame_step part, else the answer's control_steps)."""
    if "frame_step" in out or not any(str(b[0]).startswith(IMAGE_PARTS) for b in blobs):
        return out, blobs
    for b in blobs:
        if b[0] == "frame_step" and b[1] == "array" and b[3].get("shape") and b[3]["shape"][0] > 0:
            return {**out, "frame_step": int(np.frombuffer(b[2], dtype=b[3]["dtype"])[-1])}, blobs
    cs = out.get("control_steps", out.get("step"))
    return ({**out, "frame_step": int(cs)} if isinstance(cs, (int, float)) and not isinstance(cs, bool) else out), blobs


