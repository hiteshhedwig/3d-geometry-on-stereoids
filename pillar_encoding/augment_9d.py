import numpy as np

def augment_pillar_features(
    points_in_pillar: list[np.ndarray],
    pillar_idx: tuple[int, int],
    grid_min_xy: tuple[float, float],
    pillar_size_xy: tuple[float, float]
) -> np.ndarray:
    """
    Augments the features for all points within a single pillar.
    Args:
        points_in_pillar: A list of 1D numpy arrays, each representing a point.
        pillar_idx: The (col, row) index of this pillar.
        grid_min_xy: The (x, y) origin of the entire grid.
        pillar_size_xy: The (dx, dy) size of a pillar.

    Returns:
        A NumPy array of shape (Num_points, 9) with the augmented features
        [x, y, z, r, xc, yc, zc, xp, yp].
    """
    points_array = np.array(points_in_pillar)
    if points_array.size == 0:
        # Handle the case of an empty pillar if it ever occurs
        return np.array([]).reshape(0, 9)


    # Part 1: Calculate the centroid and the offsets from it (xc, yc, zc).
    # Step 1.1: Calculate the centroid (mean of x, y, z) of the points in the pillar.
    #           The result should be a 1D array of shape (3,).
    print("points_in_pillar ", points_in_pillar)
    points_mean = np.mean(points_in_pillar, axis = 0)[:3]
    print(points_mean.shape)
    print(points_mean)
    # Step 1.2: Calculate the offsets by subtracting the centroid from each point's (x, y, z).
    #           The result should be a 2D array of shape (Num_points, 3).
    offset_arr = points_array[:,:3] - points_mean
    print(offset_arr)

    # Part 2: Calculate the pillar's ground center and the offsets from it (xp, yp).
    # Step 2.1: Calculate the (x, y) coordinate of the pillar's center on the ground plane.
    #           Use the pillar's index, size, and the grid's minimum corner.
    #           The result should be a 1D array or tuple of shape (2,).
    # Step 2.2: Calculate the offsets by subtracting this pillar center from each point's (x, y).
    #           The result should be a 2D array of shape (Num_points, 2).
    col, row = pillar_idx 
    min_x, min_y = grid_min_xy
    dx, dy = pillar_size_xy
    pillar_cen_x = (col*dx) + min_x + dx/2
    pillar_cen_y = (row*dy) + min_y + dy/2
    offset_from_pill_center = points_array[:, :2] - np.array([pillar_cen_x, pillar_cen_y])

    # Part 3: Concatenate all features into a single (Num_points, 9) array.
    augmented_features = np.hstack(
        (points_array,
        offset_arr,
        offset_from_pill_center)
    )


    return augmented_features

if __name__ == "__main__":
    # Let's test with the points from our known pillar (46, 29)
    pillar_46_29_points = [
        np.array([3.2, -5.3, -1.0, 0.9]),
        np.array([3.4, -5.1, -1.2, 0.95])
    ]
    idx = (46, 29)
    grid_min = (-20.0, -20.0)
    pillar_size = (0.5, 0.5)

    augmented_pillar = augment_pillar_features(pillar_46_29_points, idx, grid_min, pillar_size)

    if augmented_pillar is not None:
        print(f"Augmented features for pillar {idx} (shape: {augmented_pillar.shape}):\n", augmented_pillar)
        # Verify one of the calculations manually
        # Centroid: x = (3.2+3.4)/2 = 3.3.
        # First point's xc should be 3.2 - 3.3 = -0.1
        if np.isclose(augmented_pillar[0, 4], -0.1):
             print("✅ Success! The centroid offset 'xc' is calculated correctly.")
        else:
             print("❌ Something is off in the centroid calculation.")
    else:
        print("❌ Function not yet implemented.")