from dataclasses import dataclass
import os


TASK_NAME = "focus_camera_object"
TASK_ID = "ICL009"
TABLE_TOP_Z = 0.765
CAMERA_CATEGORY = "icl009_camera_visual_v50b"
CAMERA_MODEL_INDEX = 0
TARGET_CATEGORY = "icl009_toy"
POOL_SIZE = 15
EPISODES_PER_SPLIT = 75


@dataclass(frozen=True)
class TargetSpec:
    kind: str
    variant: int
    name: str
    instruction_name: str

    @property
    def pool_index(self):
        return TARGET_POOL.index(self)


TARGET_POOL = (
    TargetSpec("car", 0, "red_toy_car", "red toy car"),
    TargetSpec("car", 1, "yellow_toy_car", "yellow toy car"),
    TargetSpec("car", 2, "green_toy_car", "green toy car"),
    TargetSpec("car", 3, "blue_toy_car", "blue toy car"),
    TargetSpec("car", 4, "orange_toy_truck", "orange toy truck"),
    TargetSpec("car", 5, "purple_toy_car", "purple toy car"),
    TargetSpec("car", 6, "pink_toy_racer", "pink toy race car"),
    TargetSpec("car", 7, "mint_toy_racer", "mint toy race car"),
    TargetSpec("car", 8, "black_toy_taxi", "black toy taxi"),
    TargetSpec("car", 9, "white_toy_van", "white toy van"),
    TargetSpec("block", 0, "red_toy_block", "red toy block"),
    TargetSpec("block", 1, "yellow_toy_block", "yellow toy block"),
    TargetSpec("block", 2, "blue_toy_block", "blue toy block"),
    TargetSpec("block", 3, "purple_toy_block", "purple toy block"),
    TargetSpec("duck", 0, "yellow_toy_duck", "yellow toy duck"),
)

def _camera_vector(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return tuple(float(value) for value in default)
    values = tuple(float(value) for value in raw.split(","))
    if len(values) != len(default):
        raise ValueError(f"{name} must contain {len(default)} comma-separated values")
    return values


def _camera_float(name, default):
    return float(os.environ.get(name, default))


CAMERA_GRASP_LOCAL_M = _camera_vector(
    "ICL009_CAMERA_GRASP_LOCAL_M", (0.0, 0.02, 0.04)
)
CAMERA_LENS_CENTER_LOCAL_M = _camera_vector(
    "ICL009_CAMERA_LENS_CENTER_LOCAL_M", (0.0, -0.06, 0.0405243446)
)
CAMERA_LENS_FORWARD_LOCAL = _camera_vector(
    "ICL009_CAMERA_LENS_FORWARD_LOCAL",
    (0.0, -1.0, 0.0),
)
CAMERA_EXTENTS_M = _camera_vector(
    "ICL009_CAMERA_EXTENTS_M", (0.0988764044, 0.12, 0.0810486892)
)
CAMERA_LIFT_HEIGHT_M = _camera_float(
    "ICL009_CAMERA_LIFT_HEIGHT_M", 0.08
)
CAMERA_SERVO_POSITION_TOLERANCE_M = _camera_float(
    "ICL009_CAMERA_SERVO_POSITION_TOLERANCE_M", 0.0015
)
CAMERA_SERVO_ANGLE_TOLERANCE_DEG = _camera_float(
    "ICL009_CAMERA_SERVO_ANGLE_TOLERANCE_DEG", 1.0
)
CAMERA_PLACEMENT_POSITION_TOLERANCE_M = _camera_float(
    "ICL009_CAMERA_PLACEMENT_POSITION_TOLERANCE_M", 0.015
)
CAMERA_PLACEMENT_ANGLE_TOLERANCE_DEG = _camera_float(
    "ICL009_CAMERA_PLACEMENT_ANGLE_TOLERANCE_DEG", 5.0
)
CAMERA_TRACKING_POSITION_TOLERANCE_M = _camera_float(
    "ICL009_CAMERA_TRACKING_POSITION_TOLERANCE_M", 0.004
)
CAMERA_TRACKING_ANGLE_TOLERANCE_DEG = _camera_float(
    "ICL009_CAMERA_TRACKING_ANGLE_TOLERANCE_DEG", 2.0
)
CAMERA_SKIP_WITHDRAW = os.environ.get("ICL009_CAMERA_SKIP_WITHDRAW", "0") == "1"
CAMERA_DIRECT_PARK = os.environ.get("ICL009_CAMERA_DIRECT_PARK", "0") == "1"
CAMERA_RELEASE_YAW_CORRECTION_DEG = _camera_float(
    "ICL009_CAMERA_RELEASE_YAW_CORRECTION_DEG", 0.0
)
CAMERA_VERTICAL_FOV_DEG = _camera_float(
    "ICL009_CAMERA_VERTICAL_FOV_DEG", 45.0
)
CAMERA_HORIZONTAL_FOV_DEG = _camera_float(
    "ICL009_CAMERA_HORIZONTAL_FOV_DEG", 56.0
)
CAMERA_TARGET_ROI_FRACTION = 0.20
CAMERA_ANGLE_THRESHOLD_DEG = 8.0
HELD_STABLE_ACTIONS = 3
FINAL_STABLE_ACTIONS = 3
HOME_POSITION_TOLERANCE_M = 0.04
HOME_ROTATION_TOLERANCE_DEG = 12.0
GRIPPER_OPEN_THRESHOLD_M = 0.035


def target_for_pool_index(index):
    if type(index) is not int or not 0 <= index < len(TARGET_POOL):
        raise ValueError(f"Target pool index must be in [0, {len(TARGET_POOL) - 1}]")
    return TARGET_POOL[index]
