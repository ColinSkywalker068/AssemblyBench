"""Astra's bounded, public sensor and control interface for AssemblyBench."""
import base64
from io import BytesIO
import json
import math

import numpy as np
from PIL import Image

from .control import WristTarget

SIDES = ("left", "right")
CAMERAS = ("overview", "table", "left_wrist_camera", "right_wrist_camera")
NUMBER = {"type": "number"}
SECONDS = {"type": "number", "minimum": .1, "maximum": 3}
PIXEL = {"type": "integer", "minimum": 0}
WORLD_COORDINATE = {"type": "number", "minimum": -3, "maximum": 3}
QUATERNION_COMPONENT = {"type": "number", "minimum": -2, "maximum": 2}
INSTRUCTIONS = """Reassemble the fractured object on the table using the two robot arms
and dexterous hands. You control the physical robot through one function call
per turn. Infer fragment poses and matching fracture surfaces from the
cameras. Look at the wrist views for contact, and use pixel_to_world to locate
visible surfaces in metres. The camera frame is X right, Y down, Z forward,
and world Z is up. RGB labels identify cameras. Pixel coordinates start at
zero at the top left. The wrist pose is the flange pose, not the fingertip.

Use short motions and verify after each move. move_wrists solves endpoint IK
and interpolates joint targets. It supplies no collision avoidance or straight
Cartesian path. Joints and finger targets are absolute radians in the reported
order. Move the fingers independently through either motion tool. Omitted
groups retain their last target. Physics advances only in motion or wait calls.
Use a fresh observe with depth after motion before querying new pixels.

Use physical fingertip contacts to manipulate pieces. Bringing genuine
mating surfaces together can engage benchmark bonds automatically. Keep the
robot clear of the completed object and let it settle. No object poses,
target transforms, mating graph, or per-fragment scoring are supplied.
Finish when you are done or unable to continue."""


def _array(items, low, high=None):
    return {"type": "array", "items": items, "minItems": low, "maxItems": low if high is None else high}


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def tool_catalog(cameras=CAMERAS, finger_counts=(22, 22)):
    camera = {"type": "string", "enum": list(cameras)}
    fingers = {f"{side}_fingers": _array(NUMBER, count) for side, count in zip(SIDES, finger_counts, strict=True)}
    wrist = _object({"xyz": _array(WORLD_COORDINATE, 3), "quaternion_wxyz": _array(QUATERNION_COMPONENT, 4)}, ("xyz",))
    return {
        "observe": (
            "Read robot state and selected RGB views with calibration. Set depth to enable pixel queries.",
            _object({"cameras": _array(camera, 1, len(cameras)), "depth": {"type": "boolean"}}),
        ),
        "pixel_to_world": (
            "Backproject up to 16 [u,v] pixels from the latest depth observation of this camera.",
            _object({"camera": camera, "pixels": _array(_array(PIXEL, 2), 1, 16),
                     "observation_id": {"type": "integer", "minimum": 0}}, ("camera", "pixels")),
        ),
        "move_joints": (
            "Interpolate the specified absolute joint targets for 0.1–3 simulation seconds.",
            _object({"left_arm": _array(NUMBER, 7), "right_arm": _array(NUMBER, 7), **fingers, "seconds": SECONDS}),
        ),
        "move_wrists": (
            "Use joint-limited endpoint IK for one or both absolute world flange poses, with optional finger targets.",
            _object({**{side: wrist for side in SIDES}, **fingers, "seconds": SECONDS}),
        ),
        "wait": ("Advance physics using the current joint targets.", _object({"seconds": SECONDS}, ("seconds",))),
        "finish_episode": (
            "Stop the episode and record a conclusion. Physics determines the result.",
            _object({"summary": {"type": "string", "maxLength": 2000}}, ("summary",)),
        ),
    }


def _validate(value, schema):
    kind = schema["type"]
    if kind == "object":
        fields = schema["properties"]
        if not isinstance(value, dict) or value.keys() - fields.keys() or not set(schema["required"]) <= value.keys():
            raise ValueError("Unexpected or missing tool arguments")
        for name, item in value.items():
            _validate(item, fields[name])
    elif kind == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError("Tool array has the wrong length")
        for item in value:
            _validate(item, schema["items"])
    elif kind in ("number", "integer"):
        types = (int,) if kind == "integer" else (int, float)
        try:
            valid = type(value) in types and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid or not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError("Tool number is outside bounds or nonfinite")
    elif kind == "string":
        if not isinstance(value, str) or len(value) > schema.get("maxLength", 1000):
            raise ValueError("Invalid tool string")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError("Unknown camera")
    elif kind == "boolean" and type(value) is not bool:
        raise ValueError("Expected a boolean")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate tool argument")
        result[key] = value
    return result


class InvalidArguments(ValueError):
    """A known call can receive a rejection correlated with its call ID."""

    def __init__(self, call_id, name, items, message):
        super().__init__(message)
        self.call_id = call_id
        self.name = name
        self.items = items


def parse_call(response, catalog=None):
    """Validate a complete response before any function can dispatch."""
    if not isinstance(response, dict) or response.get("status") != "completed":
        raise ValueError("Non-completed response; no tool executed")
    items = response.get("output")
    if not isinstance(items, list) or any(
        not isinstance(item, dict) or item.get("type") not in ("function_call", "message", "reasoning")
        for item in items
    ):
        raise ValueError("Unexpected response output")
    calls = [item for item in items if item["type"] == "function_call"]
    if len(calls) != 1:
        raise ValueError("Expected exactly one function call")
    call = calls[0]
    call_id, name, arguments = call.get("call_id"), call.get("name"), call.get("arguments")
    catalog = tool_catalog() if catalog is None else catalog
    if (not isinstance(call_id, str) or not call_id or len(call_id) > 512
            or not isinstance(name, str) or name not in catalog
            or not isinstance(arguments, str) or len(arguments) > 32768
            or call.get("status") not in (None, "completed")):
        raise ValueError("Invalid function call")
    json.dumps(items, allow_nan=False)
    try:
        parsed = json.loads(arguments, object_pairs_hook=_unique_pairs)
    except (RecursionError, ValueError):
        raise InvalidArguments(call_id, name, items, "Invalid tool arguments JSON") from None
    try:
        _validate(parsed, catalog[name][1])
    except ValueError as error:
        raise InvalidArguments(call_id, name, items, str(error)) from None
    return call_id, name, parsed, items


def _image(frame):
    with BytesIO() as buffer:
        Image.fromarray(frame).save(buffer, format="JPEG", quality=85)
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + data, "detail": "high"}


class RobotTools:
    """The model reads selected public fields. Only the runner owns MuJoCo state."""

    def __init__(self, env):
        if env.config.privileged:
            raise ValueError("Astra requires a public environment")
        self.env = env
        self.camera_names = tuple(env.cameras.names)
        self.groups = {f"{side}_{group}": env.action_layout[group][side] for side in SIDES for group in ("arm", "fingers")}
        self.catalog = tool_catalog(self.camera_names, tuple(self.groups[f"{side}_fingers"].stop -
                                                             self.groups[f"{side}_fingers"].start for side in SIDES))
        self.actions = []
        self.observation_id = -1
        self.depth = {}
        self.outcome = None
        self.model_summary = None

    def tool_specs(self):
        return [
            {"type": "function", "name": name, "strict": False, "description": desc, "parameters": schema}
            for name, (desc, schema) in self.catalog.items()
        ]

    def description(self):
        return {
            "cameras": self.camera_names,
            "control_period_s": self.env.control_dt,
            "joint_groups": {
                name: {"order": self.env.action_names[indices], "limits_rad": self.env.action_bounds[indices].tolist()}
                for name, indices in self.groups.items()
            },
        }

    def state(self):
        obs = self.env.observe(images=False)
        return {
            "time_s": obs["time_s"],
            "joint_position_rad": obs["joint_position"].tolist(),
            "joint_velocity_rad_s": obs["joint_velocity"].tolist(),
            "actuator_effort": obs["actuator_effort"].tolist(),
            "commanded_position_rad": self.env.data.ctrl.tolist(),
            "wrist_xyz_wxyz": {side: values.tolist() for side, values in obs["wrist_pose"].items()},
        }

    def observe(self, cameras, depth):
        if len(set(cameras)) != len(cameras):
            raise ValueError("Duplicate cameras")
        self.observation_id += 1
        self.depth.clear()
        frames, images = {}, []
        for camera in cameras:
            frame = self.env.render(camera, rgb=True, depth=depth)
            frames[camera] = {"width": frame["width"], "height": frame["height"], "K": frame["K"].tolist(),
                              "T_world_camera": frame["T_world_camera"].tolist(), "depth_available": depth}
            if depth:
                self.depth[camera] = (frame["depth_m"], np.linalg.inv(frame["K"]), frame["T_world_camera"])
            images += [{"type": "input_text", "text": f"RGB camera {camera}, observation {self.observation_id}"},
                       _image(frame["rgb"])]
        return {"observation_id": self.observation_id, "cameras": frames, "robot": self.state()}, images

    def pixel_to_world(self, camera, pixels, observation_id=None):
        if camera not in self.depth or (observation_id is not None and observation_id != self.observation_id):
            raise ValueError("No current depth for this camera. Observe again with depth enabled.")
        depth, inv_k, world = self.depth[camera]
        height, width = depth.shape
        points = []
        for u, v in pixels:
            if not 0 <= u < width or not 0 <= v < height:
                raise ValueError("Pixel outside the current image")
            z = float(depth[v, u])
            point = world[:3, :3] @ ((inv_k @ [u, v, 1]) * z) + world[:3, 3] if math.isfinite(z) and z > 0 else None
            points.append(point.tolist() if point is not None else None)
        return {"observation_id": self.observation_id, "points_world_m": points}

    def _targets(self, arguments, command):
        for group, indices in self.groups.items():
            if group in arguments:
                target = np.asarray(arguments[group], dtype=float)
                limits = self.env.action_bounds[indices]
                if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
                    raise ValueError(f"{group} target exceeds joint limits")
                command[indices] = target
        return command

    def _move(self, target, seconds):
        current = self.env.data.ctrl.copy()
        self.depth.clear()
        count = round(seconds / self.env.control_dt)
        before = len(self.actions)
        for index in range(count):
            fraction = (index + 1) / count
            weight = fraction**2 * (3 - 2 * fraction)
            command = (1 - weight) * current + weight * target
            _, _, terminated, truncated, info = self.env.step(command, images=False)
            self.actions.append(self.env.data.ctrl.copy())
            if terminated or truncated:
                self.outcome = "success" if info["success"] else "step_limit"
                break
        return {"steps": len(self.actions) - before, "robot": self.state(),
                "terminated": self.outcome is not None, "success": self.outcome == "success"}

    def call(self, name, arguments):
        if self.outcome is not None:
            raise ValueError("Episode already ended")
        if name not in self.catalog:
            raise ValueError("Unknown tool")
        _validate(arguments, self.catalog[name][1])
        if name == "observe":
            return self.observe(arguments.get("cameras", ["overview"]), arguments.get("depth", False))
        if name == "pixel_to_world":
            return self.pixel_to_world(**arguments), []
        if name == "finish_episode":
            self.model_summary = arguments["summary"]
            self.outcome = "agent_finished"
            return {"ended": True}, []
        target = self.env.data.ctrl.copy()
        if name == "move_wrists":
            wrists = {side: WristTarget(np.array(arguments[side]["xyz"]),
                                         np.array(arguments[side]["quaternion_wxyz"])
                                         if "quaternion_wxyz" in arguments[side] else None)
                      for side in SIDES if side in arguments}
            if not wrists:
                raise ValueError("Provide at least one wrist target")
            target, reports = self.env.cartesian_action(wrists=wrists)
            if any(not report.converged for report in reports.values()):
                return {"accepted": False, "executed": False, "error": "Wrist IK did not converge. Try a closer endpoint.",
                        "ik": {side: {"position_error_m": report.position_error_m,
                                      "orientation_error_rad": report.orientation_error_rad}
                               for side, report in reports.items()}, "steps": 0}, []
            target = self._targets(arguments, target)
        if name == "move_joints":
            if not self.groups.keys() & arguments.keys():
                raise ValueError("Provide at least one joint group")
            target = self._targets(arguments, target)
        return self._move(target, arguments.get("seconds", .5)), []
