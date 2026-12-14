"""Measured-pose push proposals for the official, unscaled T footprint."""
import numpy as np
from scipy.spatial.transform import Rotation

POLYGON = np.array([[-.04,-.03],[-.02,-.03],[-.02,-.01],[.04,-.01],
                    [.04,.01],[-.02,.01],[-.02,.03],[-.04,.03]])


def angle_error(current, target):
    return float(np.arctan2(np.sin(target-current), np.cos(target-current)))


def yaw(rotation):
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def junction_contact(direction, junction=None):
    """Exterior entry of a force line through the crossbar/stem junction.

    The local -X crossbar overlaps the +X stem at (-.02, 0). Work at
    (-.025, 0), inside that junction, then trace backwards to the outside.
    The contact is a real boundary point, never an interior pose command.
    """
    junction = np.array([-.025, 0.]) if junction is None else np.asarray(junction)
    backwards = -np.asarray(direction)
    hits = []
    for start, end in zip(POLYGON, np.roll(POLYGON, -1, axis=0)):
        edge = end-start
        matrix = np.column_stack([backwards, -edge])
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        distance, along = np.linalg.solve(matrix, start-junction)
        if distance >= 0 and -1e-9 <= along <= 1+1e-9:
            hits.append(distance)
    if not hits:
        raise ValueError('No exterior T contact along junction force line')
    return junction + backwards * max(hits)


MASS_CENTER = np.array([-.010, 0.])  # Equal-area bar and stem, not the junction.
YAW_WEIGHT_M = .045


def planar_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def contact_candidates():
    """Real side faces with room for the closed fingers; omit notch walls."""
    for edge, (start, end) in enumerate(zip(POLYGON, np.roll(POLYGON, -1, axis=0))):
        if edge in (1, 5):
            continue
        tangent = (end-start)/np.linalg.norm(end-start)
        inward = np.array([-tangent[1], tangent[0]])
        margin = .006
        for along in np.linspace(margin, np.linalg.norm(end-start)-margin, 5):
            contact = start + tangent*along
            if edge in (2, 4) and contact[0] < -.004:
                continue  # Finger width must clear the taller crossbar.
            for angle in (0., -20., 20.):
                direction = planar_rotation(np.radians(angle)) @ inward
                # The whole 8 mm approach must stay outside the T.
                yield contact, direction, edge


def predict_push(position, rotation, contact, direction, travel, *, mobility=.0012):
    """Quasistatic planar contact model, integrated about the footprint centroid."""
    lever = contact-MASS_CENTER
    torque = float(lever[0]*direction[1]-lever[1]*direction[0])
    displacement = travel/(1.+torque*torque/mobility)
    angle = displacement*torque/mobility
    turn = planar_rotation(angle)
    # Midpoint integration follows the rotating body-frame push direction.
    center = np.asarray(position)[:2] + rotation[:2, :2] @ MASS_CENTER
    center += rotation[:2, :2] @ planar_rotation(angle/2.) @ direction * displacement
    new_rotation = rotation[:2, :2] @ turn
    return center-new_rotation @ MASS_CENTER, angle


def push_proposal(position, rotation, target_position, target_rotation, *, fine_max_travel=.008, coarse_yaw_cap_deg=15., medium_max_travel=.025):
    p, goal = np.asarray(position), np.asarray(target_position)
    error = angle_error(yaw(rotation), yaw(target_rotation))
    distance = float(np.linalg.norm(goal[:2]-p[:2]))
    if abs(error) <= np.radians(4) and distance <= .004:
        return None
    # Finish most translation with a few long strokes; keep an approach margin
    # before switching to joint position/orientation correction.
    stage = 'coarse' if distance > .06 else 'medium' if distance > .025 else 'fine'
    weight = .030 if stage == 'coarse' else YAW_WEIGHT_M
    if stage == 'coarse':max_travel = min(.08, .8*(distance-.025))
    elif stage == 'medium':max_travel = min(medium_max_travel, .8*(distance-.012))
    else:max_travel = fine_max_travel
    candidates = []
    initial_cost = distance**2 + weight**2*error**2
    for local_contact, local_direction, edge in contact_candidates():
        # Use the instantaneous derivative for the optimal short stroke.
        tiny, tiny_angle = predict_push(p, rotation, local_contact, local_direction, 1e-5)
        velocity = (tiny-p[:2])/1e-5
        omega = tiny_angle/1e-5
        numerator = np.dot(goal[:2]-p[:2], velocity) + weight**2*error*omega
        denominator = np.dot(velocity, velocity) + weight**2*omega*omega
        travel = float(np.clip(.75*numerator/denominator, .001, max_travel))
        if stage == 'coarse' and abs(omega)>1e-8:
            travel=min(travel,float(np.radians(coarse_yaw_cap_deg)/abs(omega)))
        predicted, delta = predict_push(p, rotation, local_contact, local_direction, travel)
        remaining_angle = angle_error(0., error-delta)
        cost = float(np.sum((predicted-goal[:2])**2) + weight**2*remaining_angle**2)
        # Reject backwards and negligible coarse strokes before route planning.
        if numerator <= 0 or cost >= initial_cost-1e-8 or (stage == 'coarse' and travel < .004):
            continue
        direction = rotation[:2, :2] @ local_direction
        contact = p + rotation @ np.r_[local_contact, 0.]
        edge_vector = POLYGON[(edge+1)%len(POLYGON)]-POLYGON[edge]
        normal = rotation[:2, :2] @ (np.array([-edge_vector[1], edge_vector[0]])/np.linalg.norm(edge_vector))
        phase = 'rotate_t_by_contact' if abs(error) >= np.radians(5) and abs(delta) > .02 else 'translate_t_by_contact'
        down = np.array([0., 0., -1.])
        lateral = np.r_[-direction[1], direction[0], 0.]
        tool_rotation = np.column_stack([down, lateral, np.cross(down, lateral)])
        candidates.append(dict(contact=contact, direction=np.r_[direction, 0.], travel=travel,
                rotation=tool_rotation, phase=phase, contact_normal=np.r_[normal, 0.],
                distance_error_m=distance, yaw_error_rad=error,
                contact_region='edge', coarse=stage=='coarse', stage=stage, optimized_contact=True, contact_edge=edge,
                predicted_position_m=predicted.tolist(), predicted_yaw_change_rad=float(delta),
                predicted_cost=cost))
    candidates.sort(key=lambda candidate: candidate['predicted_cost'])
    if not candidates:
        raise RuntimeError('No predicted improving push candidate')
    selected = dict(candidates[0])
    selected['alternatives'] = candidates[1:]
    return selected


def evaluate_alignment(states, goal_position, goal_rotation, arms_at_origin, grippers_closed):
    distances, angles, lifts, speeds = [], [], [], []
    for state in states:
        distances.append(float(np.linalg.norm(np.asarray(state['position_m'])[:2]-np.asarray(goal_position)[:2])))
        r = Rotation.from_quat(np.roll(state['quaternion_wxyz'], -1)).as_matrix()
        angles.append(float(np.degrees(Rotation.from_matrix(goal_rotation @ r.T).magnitude())))
        lifts.append(float(state['position_m'][2]-.7725))
        speeds.append(float(np.linalg.norm(state['linear_velocity_m_s'])))
    passed = bool(states and max(distances) <= .007 and max(angles) <= 7.
                  and max(np.abs(lifts)) <= .01 and max(speeds) <= .015 and arms_at_origin and grippers_closed)
    return dict(success=passed, version='icl059_push_t_alignment_v1',
                max_xy_error_m=max(distances, default=None), max_orientation_error_deg=max(angles, default=None),
                max_height_error_m=max(np.abs(lifts), default=None), max_linear_speed_m_s=max(speeds, default=None),
                robots_at_origin=bool(arms_at_origin), grippers_closed=bool(grippers_closed),
                xy_tolerance_m=.007, orientation_tolerance_deg=7., stable_samples=len(states))


class PushProgressMonitor:
    """Stop after five measured poses fail to improve the best joint objective."""
    def __init__(self, patience=5, minimum_gain=1e-6):
        self.patience=patience; self.minimum_gain=minimum_gain
        self.best=float('inf'); self.stale=0

    def observe(self, position, rotation, goal_position, goal_rotation):
        distance=float(np.linalg.norm(np.asarray(position)[:2]-np.asarray(goal_position)[:2]))
        angle=angle_error(yaw(rotation), yaw(goal_rotation))
        cost=distance**2+YAW_WEIGHT_M**2*angle**2
        if cost < self.best-self.minimum_gain:
            self.best=cost; self.stale=0
        else:
            self.stale+=1
        if self.stale >= self.patience:
            raise RuntimeError('Measured push alignment made no progress for five strokes')
        return cost
