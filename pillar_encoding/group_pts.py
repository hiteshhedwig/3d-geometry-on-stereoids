import numpy as np
from collections import defaultdict

def map_points_to_pillars_vectorized(
    points_xy: np.ndarray,
    grid_min_xy,
    pillar_size_xy
) -> np.ndarray:
    grid_min = np.array(grid_min_xy)
    pillar_size = np.array(pillar_size_xy)
    shifted_coords = points_xy - grid_min
    indices = np.floor(shifted_coords / pillar_size).astype(np.int64)
    return indices

def group_points_by_pillar(
    points: np.ndarray,
    pillar_indices: np.ndarray
) :
    """
    Groups points into pillars based on their calculated indices.

    Args:
        points: The full point cloud, shape (N, D), e.g., (N, 4) for (x, y, z, r).
        pillar_indices: The calculated pillar indices for each point, shape (N, 2).

    Returns:
        A defaultdict where keys are (col, row) pillar indices and
        values are lists of the points (as numpy arrays) belonging to that pillar.
    """
    # Initialize a defaultdict that will automatically create a new list
    # for any new key it encounters. This is perfect for grouping.
    pillars = defaultdict(list)

    for pts, indx in zip(points, indices):
        pillars[tuple(indx)].append(pts)

    return pillars

# --- Test block ---
if __name__ == "__main__":
    # A simple point cloud with 4 features (x, y, z, intensity)
    point_cloud = np.array([
        [3.2, -5.3, -1.0, 0.9],  # Belongs to pillar (46, 29)
        [-10.0, 8.0, -0.5, 0.8],  # Belongs to pillar (20, 56)
        [3.4, -5.1, -1.2, 0.95], # Also belongs to pillar (46, 29)
        [15.0, 18.0, 0.0, 0.7],   # Belongs to pillar (70, 76)
    ])

    # 1. First, calculate the indices for these points
    grid_min = (-20.0, -20.0)
    pillar_size = (0.5, 0.5)
    indices = map_points_to_pillars_vectorized(point_cloud[:, :2], grid_min, pillar_size)

    # 2. Now, group the points using your new function
    grouped_pillars = group_points_by_pillar(point_cloud, indices)

    # 3. Check the result
    print("Pillar grouping result:")
    for key, points_in_pillar in grouped_pillars.items():
        print(f"  Pillar Index {key}: contains {len(points_in_pillar)} points.")

    if len(grouped_pillars[(46, 29)]) == 2 and len(grouped_pillars[(20, 56)]) == 1:
        print("✅ Success! The points were grouped correctly.")
    else:
        print("❌ Almost there! The grouping seems incorrect. Check your loop.")