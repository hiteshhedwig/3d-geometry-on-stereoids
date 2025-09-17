# writing from scratch
# previous one feels like lost event
# pillar_encoder.py

import math
import numpy as np

def map_point_to_pillar(
    point_xy,
    grid_min_xy,
    pillar_size_xy
) :
    """
    Calculates the pillar (grid cell) index for a given 2D point.

    Args:
        point_xy: A tuple (x, y) representing the point's coordinates.
        grid_min_xy: A tuple (x_min, y_min) for the bottom-left corner of the grid.
        pillar_size_xy: A tuple (dx, dy) for the size of each pillar.

    Returns:
        A tuple (column_idx, row_idx) representing the pillar index.
        Returns None if the point is outside the grid boundaries (optional bonus).
    """
    x, y = point_xy
    x_min, y_min = grid_min_xy
    dx, dy = pillar_size_xy

    col_idx, row_idx = 0, 0

    # 1. Calculate the shifted coordinates relative to the grid origin.
    x_shifted = x - x_min
    y_shifted = y - y_min

    # 2. Calculate the pillar index by dividing by the pillar size.
    # np.floor returns float value - need to convert it to int. 
    col_idx = int(np.floor(x_shifted/dx))
    row_idx = int(np.floor(y_shifted/dy))

    return (col_idx, row_idx)

if __name__ == "__main__":
    test_point = (3.2, -5.3)
    grid_min = (-20.0, -20.0)
    pillar_size = (0.5, 0.5)

    # Call your function
    pillar_index = map_point_to_pillar(test_point, grid_min, pillar_size)

    print(f"The point {test_point} was mapped to pillar index: {pillar_index}")

    # Check if your answer is correct
    expected_index = (46, 29)
    if pillar_index == expected_index:
        print("✅ Success! Your implementation is correct.")
    else:
        print(f"❌ Almost there! The expected index was {expected_index}.")
