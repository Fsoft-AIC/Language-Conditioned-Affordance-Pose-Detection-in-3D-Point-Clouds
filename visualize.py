import argparse
import pickle

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

from utils.visualization import create_gripper_marker

CATEGORY = 'Bottle'     # category of the objects to visualize
NUM_POSES = 100         # number of poses to visualize per object-affordance pair
AFFORDANCE_COLOR = np.array([0, 0, 255])
GRIPPER_COLOR = np.array([0, 255, 0])
GRIPPER_CENTER = np.array([0., 0., 6.59999996e-02, 1.])     # center of the palm in the gripper frame


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize")
    parser.add_argument("--result_file", required=True, help="result file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.result_file, 'rb') as f:
        result = pickle.load(f)

    for shape in result:
        if shape['semantic class'] != CATEGORY:
            continue
        points = shape['full_shape']['coordinate']
        for affordance in shape['affordance']:
            print(f"Affordance: {affordance}")
            prediction, poses = shape['result'][affordance]
            poses = poses[:NUM_POSES]
            transforms = np.tile(np.eye(4), (len(poses), 1, 1))
            transforms[:, :3, :3] = R.from_quat(poses[:, :4]).as_matrix()
            transforms[:, :3, 3] = poses[:, 4:]
            # only show reliable poses, which are close to the object
            grippers = [create_gripper_marker(color=GRIPPER_COLOR).apply_transform(t) for t in transforms
                        if np.min(np.linalg.norm(points - (t @ GRIPPER_CENTER)[:3], axis=1)) <= 0.03]
            point_cloud = trimesh.points.PointCloud(points, colors=np.transpose(prediction) * AFFORDANCE_COLOR)
            trimesh.Scene([point_cloud, grippers]).show(line_settings={'point_size': 10})
