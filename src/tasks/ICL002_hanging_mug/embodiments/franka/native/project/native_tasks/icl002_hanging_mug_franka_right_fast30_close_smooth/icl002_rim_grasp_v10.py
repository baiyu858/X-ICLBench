"""Select the actual inner/outer cup-rim wall, never the cup body centre."""
import math


def rim_grasp(geometry):
    candidates = [dict(p) for p in geometry["rim_grasps"]
                  if abs(float(p["depth_below_rim_m"]) - .010) < 1e-6]
    if not candidates:
        raise RuntimeError("No measured 10 mm rim wall; body-grasp fallback forbidden")
    profile = min(candidates, key=lambda p: abs(math.atan2(
        math.sin(p["angle_rad"] - math.pi), math.cos(p["angle_rad"] - math.pi))))
    center = geometry["body_center_xy_m"]
    grasp = profile["grasp_local_m"]
    radial = math.hypot(grasp[0] - center[0], grasp[1] - center[1])
    thickness = float(profile["wall_thickness_m"])
    if not (.001 <= thickness <= .015 and radial > 2 * thickness):
        raise RuntimeError("Rim profile does not describe a single wall away from body centre")
    if abs(geometry["rim_z_m"] - grasp[2] - .010) > 1e-6:
        raise RuntimeError("Rim profile depth is inconsistent with measured cup lip")
    profile.update(grasp_mode="single_wall_rim_pinch_v10",
                   contact_sides="one_inside_one_outside_same_wall",
                   body_grasp_fallback=False, finger_order_reversed=False)
    return profile
