import argparse
import pickle

from utils.eval import affordance_eval, grasp_eval, pose_eval

AFFORDANCE_LIST = ['grasp to pour', 'grasp to stab', 'stab', 'pourable', 'lift', 'wrap_grasp', 'listen', 'contain',
                   'displaY', 'grasp to cut', 'cut', 'wear', 'openable', 'grasp']


def parse_args():
    parser = argparse.ArgumentParser(description="Test a model")
    parser.add_argument("--result", required=True, help="result file")
    parser.add_argument("--num_poses", type=int, default=200,
                        help="number of poses to evaluate per object-affordance pair; more poses give a higher coverage")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.result, 'rb') as f:
        result = pickle.load(f)
    for shape in result:
        shape['result'] = {affordance: [prediction, poses[:args.num_poses]]
                           for affordance, (prediction, poses) in shape['result'].items()}

    mIoU, Acc, mAcc = affordance_eval(AFFORDANCE_LIST, result)
    mESM, mCR = pose_eval(result)
    coverage, precision = grasp_eval(result)
    print(f"Affordance detection: mIoU (weighted by affordance frequency) {mIoU:.3f}, Acc {Acc:.3f}, mAcc {mAcc:.3f}")
    print(f"Pose detection: mESM {mESM:.3f}, mCR {mCR:.3f}, coverage {coverage:.3f}, precision {precision:.3f}")
