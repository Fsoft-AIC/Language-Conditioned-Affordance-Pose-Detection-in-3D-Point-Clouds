import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation as R


def affordance_eval(affordance_list, result):
    """Evaluate the affordance detection.

    mIoU is the average over the affordances, weighted by how often each of them appears in `result`.
    `result` is loaded from the result.pkl file produced by detect.py.
    """
    # For each affordance: correct points inside the region, correct points outside, union, all points, appearances
    counts = {affordance: np.zeros(5) for affordance in affordance_list}
    for shape in result:
        for affordance in shape['affordance']:
            label = shape['full_shape']['label'][affordance].squeeze(-1) == 1
            prediction = shape['result'][affordance][0].squeeze(0) == 1
            counts[affordance] += [np.sum(label & prediction), np.sum(~label & ~prediction),
                                   np.sum(label | prediction), len(label), 1]
    correct_fg, correct_bg, union, num_points, num_appearances = np.array(list(counts.values())).T
    mIoU = np.average(correct_fg / union, weights=num_appearances)
    Acc = np.sum(correct_fg + correct_bg) / np.sum(num_points)
    mAcc = np.mean((correct_fg + correct_bg) / num_points)
    return mIoU, Acc, mAcc


def pose_eval(result):
    """Evaluate the pose detection with mESM and mCR.

    `result` is loaded from the result.pkl file produced by detect.py.
    """
    min_distances = []
    rates = []
    for shape in result:
        for affordance in shape['affordance']:
            gt_poses = np.asarray(shape['pose'][affordance])
            gt_poses = np.concatenate((R.from_matrix(gt_poses[:, :3, :3]).as_quat(), gt_poses[:, :3, 3]), axis=1)
            distances = cdist(gt_poses, shape['result'][affordance][1])
            rates.append(np.mean(np.any(distances <= 0.2, axis=1)))
            # discard cases when set of gt poses and set of detected poses too far from each other, to get a stable result
            if np.min(distances) <= 1.0:
                min_distances.append(np.min(distances))
    return np.mean(min_distances), np.mean(rates)


def grasp_eval(result, max_distance=0.03, max_angle=30):
    """Evaluate the detected poses as grasps.

    Two poses match if they are within `max_distance` (m) and `max_angle` (degree).
    A parallel gripper turned by 180 degrees around its axis is the same grasp.
        coverage: rate of ground truth poses with a matching detected pose.
        precision: rate of detected poses with a matching ground truth pose.
    """
    coverage, precision = [], []
    half_turn = np.array([-1., -1., 1.])
    for shape in result:
        for affordance in shape['affordance']:
            gt_poses = np.asarray(shape['pose'][affordance])
            gt_rotation, gt_translation = gt_poses[:, :3, :3], gt_poses[:, :3, 3]
            poses = shape['result'][affordance][1]
            rotation, translation = R.from_quat(poses[:, :4]).as_matrix(), poses[:, 4:]

            distance = cdist(gt_translation, translation)
            trace = np.maximum(*[np.einsum('kij,nij->kn', gt_rotation * turn, rotation) for turn in (1., half_turn)])
            angle = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
            match = (distance <= max_distance) & (angle <= max_angle)
            coverage.append(match.any(axis=1).mean())
            precision.append(match.any(axis=0).mean())
    return np.mean(coverage), np.mean(precision)
