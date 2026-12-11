"""Robot definitions for the standardized benchmark (spec §4).

LIBERO prepends "Mounted" to every robot name ("OnTheGround" in its low rooms) and places
the robot at `base_xpos_offset[<room>]`. This module defines the target robots
in that form, with a Robotiq85 gripper, and reads each robot's frozen base position and
home joint angles from configs/benchmark/robots/<robot>.json when it exists.

Robot IDs: panda (source, LIBERO's own MountedPanda), ur5e, gr1_fixed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .runtime import DATA_ROOT, REPO_ROOT

ROBOT_NAMES = {"panda": "Panda", "ur5e": "UR5e", "gr1_fixed": "GR1FixedRightArm"}
CALIBRATION_DIR = REPO_ROOT / "configs" / "benchmark" / "robots"
GR1_SOURCE = DATA_ROOT / "robot_assets" / "robosuite-1.5.2" / "gr1" / "robot.xml"
GR1_GENERATED = REPO_ROOT / ".cache" / "gr1_fixed_model" / "robot.xml"

# The Panda's LIBERO placement rule, also the starting point for the UR5e.
PANDA_KITCHEN_OFFSET = lambda table_length: (-0.16 - table_length / 2, 0.0, 0.0)  # noqa: E731
PANDA_STUDY_OFFSET = lambda table_length: (-0.25 - table_length / 2, 0.0, 0.0)  # noqa: E731
# Doyoung's fixed-body GR1 setup (src/cross_robot_real2sim/benchmark/gr1.py).
GR1_DEFAULT_BASE = (-0.53, 0.23, 0.95)
GR1_RIGHT_ARM = ("r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch",
                 "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch")
GR1_WELDED_ANGLES = {"l_shoulder_roll": 0.1, "l_elbow_pitch": -1.57, "torso_waist_pitch": 0.45}
GR1_DEFAULT_HOME = (0.0, -0.1, 0.0, -1.57, 0.0, 0.0, 0.0)
GR1_FOREARM_BODY = "r_hand_yaw"  # its collision box overlaps the mounted Robotiq (see add_gripper)


# Scene layout of the env being built (runtime.scene_of): robots are placed per scene. Set by
# runtime.make_task_env before every model build and robot reset of that env.
_ACTIVE_SCENE: str | None = None


def set_active_scene(scene: str | None) -> None:
    global _ACTIVE_SCENE
    _ACTIVE_SCENE = scene


def calibration(robot: str) -> dict | None:
    """Frozen placement for a robot in the active scene, or None.

    Settings files hold `scenes: {scene: {base_xpos, home_qpos, ...}}` (scripts/calibrate_scenes.py).
    Older files hold one `base_xpos`/`home_qpos`, valid for the LIBERO-Goal table only.
    XR2S_IGNORE_ROBOT_CALIBRATION=1 forces the defaults (used by the calibration scripts so a previous
    calibration never biases a new one).
    """
    import os

    if os.environ.get("XR2S_IGNORE_ROBOT_CALIBRATION") == "1":
        return None
    path = CALIBRATION_DIR / f"{robot}.json"
    if not path.exists():
        return None
    settings = json.loads(path.read_text())
    if "scenes" in settings:
        return settings["scenes"].get(_ACTIVE_SCENE)
    return settings if _ACTIVE_SCENE in (None, "libero_goal") else None


def _base(robot: str, table_length: float, default, bottom_offset=None) -> np.ndarray:
    """Value for robosuite's set_base_xpos, which places the model's *bottom* (the mount's foot).

    The calibration stores the robot base body's world position, so add the model's bottom offset back
    (zero for the GR1, which has no mount; the UR5e pedestal makes it about -0.91 m).
    """
    cal = calibration(robot)
    if cal is not None:
        bottom = np.zeros(3) if bottom_offset is None else np.asarray(bottom_offset, dtype=float)
        return np.asarray(cal["base_xpos"], dtype=float) + bottom
    return np.asarray(default(table_length) if callable(default) else default, dtype=float)


def _home(robot: str, default) -> np.ndarray:
    cal = calibration(robot)
    return np.asarray(cal["home_qpos"] if cal is not None else default, dtype=float)


def prepare_gr1_model() -> Path:
    """Weld every GR1 joint except the right arm, as in Doyoung's gr1.prepare_asset()."""
    from scipy.spatial.transform import Rotation

    if not GR1_SOURCE.is_file():
        raise FileNotFoundError(f"{GR1_SOURCE} missing (run scripts/fetch_robot_assets.py)")
    tree = ET.parse(GR1_SOURCE)
    root = tree.getroot()
    welded = []
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "freejoint":
                parent.remove(child)
                welded.append("floating_base")
            elif child.tag == "joint" and parent.tag == "body" and child.get("name") not in GR1_RIGHT_ARM:
                name = child.get("name")
                angle = GR1_WELDED_ANGLES.get(name, 0.0)
                if angle:
                    axis = np.fromstring(child.get("axis", "0 0 1"), sep=" ")
                    r0 = Rotation.from_quat(np.fromstring(parent.get("quat", "1 0 0 0"), sep=" ")[[1, 2, 3, 0]])
                    rj = Rotation.from_rotvec(axis * angle)
                    pivot = np.fromstring(child.get("pos", "0 0 0"), sep=" ")
                    pos = np.fromstring(parent.get("pos", "0 0 0"), sep=" ") + r0.apply(pivot - rj.apply(pivot))
                    parent.set("pos", " ".join(map(str, pos)))
                    parent.set("quat", " ".join(map(str, (r0 * rj).as_quat()[[3, 0, 1, 2]])))
                parent.remove(child)
                welded.append(name)
    worldbody = root.find("worldbody")
    for node in list(worldbody):  # the example floor is replaced by the LIBERO arena
        if node.tag != "body":
            worldbody.remove(node)
    actuators = root.find("actuator")
    for node in list(actuators):
        if node.get("joint") not in GR1_RIGHT_ARM:
            actuators.remove(node)
    for node in root.find("asset"):
        if node.get("file"):
            node.set("file", str((GR1_SOURCE.parent / node.get("file")).resolve()))
    for camera in root.iter("camera"):
        if camera.get("name") == "eye_in_right_hand":
            camera.set("name", "eye_in_hand")
    for i, geom in enumerate(root.iter("geom")):
        if not geom.get("name"):
            geom.set("name", f"gr1_geom_{i}")
    for default in root.findall(".//default"):
        for geom in default.iter("geom"):
            geom.attrib.pop("name", None)
    GR1_GENERATED.parent.mkdir(parents=True, exist_ok=True)
    text = ET.tostring(root, encoding="unicode")
    if not GR1_GENERATED.exists() or GR1_GENERATED.read_text() != text:
        temporary = GR1_GENERATED.with_name(f"robot.xml.{np.random.randint(1 << 30)}.tmp")
        temporary.write_text(text)
        temporary.replace(GR1_GENERATED)
    (GR1_GENERATED.parent / "provenance.json").write_text(json.dumps(dict(
        source=str(GR1_SOURCE), source_sha256=hashlib.sha256(GR1_SOURCE.read_bytes()).hexdigest(),
        generated_sha256=hashlib.sha256(text.encode()).hexdigest(), welded_joints=welded,
        welded_angles=GR1_WELDED_ANGLES, movable_joints=list(GR1_RIGHT_ARM)), indent=2) + "\n")
    return GR1_GENERATED


_REGISTERED = False


def register() -> None:
    """Define MountedUR5e and MountedGR1FixedRightArm for LIBERO. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
    from robosuite.models.robots.manipulators.ur5e_robot import UR5e
    from robosuite.robots import ROBOT_CLASS_MAPPING
    from robosuite.robots.single_arm import SingleArm

    class MountedUR5e(UR5e):  # noqa: F841 - registered by robosuite's model metaclass
        @property
        def default_gripper(self):
            return "Robotiq85Gripper"

        @property
        def init_qpos(self):
            return _home("ur5e", super().init_qpos)

        @property
        def base_xpos_offset(self):
            offsets = dict(super().base_xpos_offset)
            # LIBERO-Goal scenes are arena "table", kitchen scenes "kitchen_table", study scenes "study_table".
            # Defaults (uncalibrated) are the Panda's LIBERO spots, pedestal on the floor (height 0).
            for arena, default in (("table", PANDA_KITCHEN_OFFSET), ("kitchen_table", PANDA_KITCHEN_OFFSET),
                                   ("study_table", PANDA_STUDY_OFFSET)):
                offsets[arena] = (lambda d: lambda length: _base("ur5e", length, d, self.bottom_offset))(default)
            return offsets

    gr1_path = str(prepare_gr1_model())

    class MountedGR1FixedRightArm(ManipulatorModel):  # noqa: F841
        def __init__(self, idn=0):
            super().__init__(gr1_path, idn=idn)

        def add_gripper(self, gripper, arm_name=None):
            """Mount the gripper, and ignore contacts between it and the GR1 forearm.

            The Robotiq sits where the GR1's own hand was. The forearm's collision box (on r_hand_yaw,
            the only collision shape of the forearm) reaches 19 mm into the Robotiq base; left in,
            that contact pushes the wrist and the hand drifts ~10 cm in 3 s while holding still.
            The forearm still collides with the scene and everything else.
            """
            import xml.etree.ElementTree as ET

            super().add_gripper(gripper, arm_name)
            for body in gripper.bodies:
                self.contact.append(ET.Element("exclude", attrib={
                    "body1": f"{self.naming_prefix}{GR1_FOREARM_BODY}", "body2": body}))

        @property
        def default_mount(self):
            return None

        @property
        def default_gripper(self):
            return "Robotiq85Gripper"

        @property
        def default_controller_config(self):
            return "default_panda"

        @property
        def init_qpos(self):
            return _home("gr1_fixed", GR1_DEFAULT_HOME)

        @property
        def base_xpos_offset(self):
            # One spot for every LIBERO room (only the LIBERO-Goal table is calibrated; other rooms are
            # placed by the caller, e.g. scripts/survey_gr1_reach.py). LIBERO reads "empty" (floor
            # room) as a position, the others as functions of the table length.
            offsets = {k: (lambda length: _base("gr1_fixed", length, GR1_DEFAULT_BASE))
                       for k in ("table", "kitchen_table", "study_table", "living_room_table", "coffee_table")}
            offsets["empty"] = _base("gr1_fixed", 0.0, GR1_DEFAULT_BASE)
            return offsets

        @property
        def top_offset(self):
            return np.array([0, 0, 1.0])

        @property
        def _horizontal_radius(self):
            return 0.6

        @property
        def arm_type(self):
            return "single"

        @property
        def _eef_name(self):
            return "right_mount"

    # LIBERO's low rooms (floor, living room, coffee table) ask for "OnTheGround<robot>" instead.
    # The GR1 always stands on the floor, so it is the same robot under both names.
    class OnTheGroundGR1FixedRightArm(MountedGR1FixedRightArm):  # noqa: F841
        pass

    ROBOT_CLASS_MAPPING["MountedUR5e"] = SingleArm
    ROBOT_CLASS_MAPPING["MountedGR1FixedRightArm"] = SingleArm
    ROBOT_CLASS_MAPPING["OnTheGroundGR1FixedRightArm"] = SingleArm
    _REGISTERED = True
