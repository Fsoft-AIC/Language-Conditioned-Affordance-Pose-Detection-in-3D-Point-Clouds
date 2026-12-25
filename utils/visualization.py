import trimesh


def create_gripper_marker(color=(0, 255, 0), tube_radius=0.002, sections=6):
    """Create a 3D mesh visualizing a parallel yaw gripper. It consists of four cylinders.

    Args:
        color (optional): RGB values of the marker. Defaults to green.
        tube_radius (float, optional): Radius of the cylinders. Defaults to 0.002.
        sections (int, optional): Number of sections of each cylinder. Defaults to 6.

    Returns:
        trimesh.Trimesh: A mesh that represents a simple parallel yaw gripper.
    """
    segments = [
        [[0, 0, 0], [0, 0, 6.59999996e-02]],    # handle
        [[-4.10000000e-02, 0, 6.59999996e-02], [4.10000000e-02, 0, 6.59999996e-02]],    # palm
        [[-4.10000000e-02, -7.27595772e-12, 6.59999996e-02], [-4.10000000e-02, -7.27595772e-12, 1.12169998e-01]],   # fingers
        [[4.10000000e-02, -7.27595772e-12, 6.59999996e-02], [4.10000000e-02, -7.27595772e-12, 1.12169998e-01]],
    ]
    marker = trimesh.util.concatenate([
        trimesh.creation.cylinder(radius=tube_radius, sections=sections, segment=segment) for segment in segments
    ])
    marker.visual.face_colors = color
    return marker
