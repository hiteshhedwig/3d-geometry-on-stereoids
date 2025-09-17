import numpy as np

def map_points_to_pillars_vectorized(
    points_xy,
    grid_min_xy,
    pillar_size_xy
) -> np.ndarray:
    """
    Calculates pillar indices for a batch of 2D points using vectorization.

    Args:
        points_xy: A NumPy array of shape (N, 2) for N points.
        grid_min_xy: A tuple (x_min, y_min) for the grid's origin.
        pillar_size_xy: A tuple (dx, dy) for the pillar size.

    Returns:
        A NumPy array of shape (N, 2) containing (col_idx, row_idx) for each point.
        The data type should be integer (e.g., np.int64).
    """

    grid_min = np.array(grid_min_xy)
    pillar_size = np.array(pillar_size_xy)


    # 1. Calculate the shifted coordinates for ALL points at once.
    # print("grid_min ", grid_min.shape)
    # print("points_xy ", points_xy.shape)
    shifted_coords = points_xy - grid_min
    # print("shifted coords ", shifted_coords)

    # 2. Calculate the pillar indices for ALL points at once.
    # print("shifted coords ", shifted_coords.shape)
    # print("pillar size ", pillar_size.shape)
    indices = np.floor(shifted_coords / pillar_size).astype(int)


    return indices

if __name__ == "__main__":
    # A batch of 3 points
    test_points = np.array([
        [3.2, -5.3],   # Expected: (46, 29)
        [-19.9, -19.9], # Expected: (0, 0)
        [19.9, 19.9]    # Expected: (79, 79)
    ])
    grid_min = (-20.0, -20.0)
    pillar_size = (0.5, 0.5)

    # Call your vectorized function
    pillar_indices = map_points_to_pillars_vectorized(test_points, grid_min, pillar_size)

    print("Batch of points:\n", test_points)
    print("Mapped pillar indices:\n", pillar_indices)

    # Check the result
    expected_indices = np.array([[46, 29], [0, 0], [79, 79]])
    if np.array_equal(pillar_indices, expected_indices):
        print("✅ Success! Your vectorized implementation is correct.")
    else:
        print(f"❌ Almost there! The expected indices were:\n{expected_indices}")