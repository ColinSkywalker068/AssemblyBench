"""Camera calibration and synchronous offscreen observations."""
import mujoco
import numpy as np


def camera_intrinsics(width, height, fovy):
    """OpenCV-style calibration with integer coordinates at pixel centres."""
    focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])


class Cameras:
    def __init__(self, model, data, names):
        self.model = model
        self.data = data
        self.names = tuple(names)
        self.ids = {name: model.camera(name).id for name in self.names}
        self._renderer = None
        self._resolution = None

    def calibration(self, name, width, height):
        camera = self.ids[name]
        t_world_camera = np.eye(4)
        # MuJoCo uses right/up/back. The returned camera uses right/down/forward.
        t_world_camera[:3, :3] = self.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])
        t_world_camera[:3, 3] = self.data.cam_xpos[camera]
        return {
            "width": width,
            "height": height,
            "K": camera_intrinsics(width, height, self.model.cam_fovy[camera]),
            "T_world_camera": t_world_camera,
            "T_camera_world": np.linalg.inv(t_world_camera),
        }

    def render(self, name, width, height, *, rgb=True, depth=True):
        if name not in self.ids:
            raise ValueError(f"Unknown camera {name!r}. Available cameras are {self.names}")
        frames = self.calibration(name, width, height)
        if not rgb and not depth:
            return frames
        if self._resolution != (width, height):
            self.close()
            self._renderer = mujoco.Renderer(self.model, width=width, height=height)
            self._resolution = (width, height)

        self._renderer.update_scene(self.data, camera=name)
        if rgb:
            frames["rgb"] = self._renderer.render()
        if depth:
            self._renderer.enable_depth_rendering()
            try:
                frames["depth_m"] = self._renderer.render()
            finally:
                self._renderer.disable_depth_rendering()
        return frames

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._resolution = None
