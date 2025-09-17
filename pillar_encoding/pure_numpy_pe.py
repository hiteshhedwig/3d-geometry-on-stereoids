# pillar encoding imp. in pure numpy
import numpy as np
from collections import defaultdict
import time

class PillarEncoder:
    """
    Implements the Pillar Encoding method for LiDAR point clouds using NumPy.

    This class handles the entire pipeline from raw point cloud to the final
    2D pseudo-image ready for a CNN.
    """
    def __init__(self, grid_x_range: tuple[float, float],
                 grid_y_range: tuple[float, float],
                 pillar_xy_resolution: tuple[float, float],
                 max_points_per_pillar: int,
                 output_channels: int):
        """
        Initializes the PillarEncoder with all necessary configuration.
        """
        self.grid_x_range = grid_x_range
        self.grid_y_range = grid_y_range
        self.pillar_xy_resolution = pillar_xy_resolution
        self.max_points_per_pillar = max_points_per_pillar
        self.output_channels = output_channels # For a real PFN, this would be e.g., 64

        # Calculate grid dimensions
        self.grid_size_x = int((grid_x_range[1] - grid_x_range[0]) / pillar_xy_resolution[0])
        self.grid_size_y = int((grid_y_range[1] - grid_y_range[0]) / pillar_xy_resolution[1])

        # Pre-calculate constants for vectorization
        self.grid_min_xy = np.array([self.grid_x_range[0], self.grid_y_range[0]])
        self.pillar_res_xy = np.array(self.pillar_xy_resolution)

    def encode(self, point_cloud: np.ndarray) -> np.ndarray:
        """
        The main method to encode a point cloud into a pseudo-image.
        """
        start_time = time.time()

        # 1. Assign points to pillars and filter out-of-bounds points
        pillar_indices, valid_mask = self._map_points_to_pillars(point_cloud)
        points_in_bounds = point_cloud[valid_mask]
        indices_in_bounds = pillar_indices[valid_mask]
        print(f"Step 1 (Map): {time.time() - start_time:.4f}s")

        # 2. Group points by their assigned pillar index
        start_step_time = time.time()
        grouped_pillars = self._group_points_by_pillar(points_in_bounds, indices_in_bounds)
        print(f"Step 2 (Group): {time.time() - start_step_time:.4f}s")

        # 3. Create the final pseudo-image from the grouped pillars
        start_step_time = time.time()
        pseudo_image = self._create_pseudo_image(grouped_pillars)
        print(f"Step 3 (Create Image): {time.time() - start_step_time:.4f}s")

        print(f"Total Encoding Time: {time.time() - start_time:.4f}s")
        return pseudo_image

    def _map_points_to_pillars(self, point_cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Vectorized function to map each point to its pillar index.
        Also returns a mask for points that are within the defined grid boundaries.
        """
        # print("point cloud shape ", point_cloud.shape) # (x,y,z,r)

        indices = np.zeros((point_cloud.shape[0], 2), dtype=np.int64)
        valid_mask = np.ones(point_cloud.shape[0], dtype=bool)

        # time to calculate pillar indices
        # print(points_valid.shape)
        # print(self.grid_min_xy.shape)
        indices = np.floor((point_cloud[:,:2] - self.grid_min_xy) / self.pillar_res_xy).astype(np.int64)
        # print(indices.shape)
        # indices matching - should be there
        valid_mask = ((indices[:,0] >= 0) & (indices[:,0] <= self.grid_size_x) & \
                      (indices[:,1] >= 0) & (indices[:,1] <= self.grid_size_y)
                      )
        

        return indices, valid_mask

    def _group_points_by_pillar(self, points: np.ndarray, indices: np.ndarray) -> dict:
        """
        Groups points into a dictionary based on their pillar index.
        """
        # Hint: Use defaultdict(list) and the zip pattern.

        grouped = defaultdict(list)
        for pts, idx in zip(points, indices):
            # print(idx)
            grouped[tuple(idx)].append(pts)
        
        # print(len(grouped))
        return grouped
    
    def create_9d_feature_vec(self, indices, pillar_points) :
        pillar_points = np.array(pillar_points)
        # print("indices ", indices)
        # print("pillar points shape ", (pillar_points.shape))

        # print(pillar_points[:, :2])
        # mean - x,y,z
        mean_xyz = np.mean(pillar_points[:, :3], axis=0)
        # print(mean_xyz)
        # print(mean_xyz.shape) 

        # offset array for - x,y,z
        # print(pillar_points)
        # print(pillar_points.shape)
        offset_arr = pillar_points[:,:3] - mean_xyz
        # print(offset_arr)

        # calculate xp,yp
        col, row = indices
        dx, dy = self.pillar_xy_resolution
        min_x, min_y = self.grid_min_xy

        cen_x = col*dx + min_x + dx/2
        cen_y = row*dy + min_y + dy/2
        # print(cen_x, cen_y) 

        # offset from pillar center
        # points - cenx, ceny
        offset_pillcen = pillar_points[:,:2] - np.array([cen_x, cen_y])
        # print(offset_pillcen)

        # now to stack them
        feat_vec = np.hstack (
            [
                pillar_points, #  N,4
                offset_arr,    #  N,3
                offset_pillcen, # N,2
            ]
        )

        return feat_vec

    def _create_pseudo_image(self, grouped_pillars: dict) -> np.ndarray:
        """
        Processes each pillar to create the final 2D feature map.
        """
        # In a real network, the number of output channels (C) would be learned, e.g., 64.
        # Here, we'll hardcode our feature dimension to 9 for the augmented features.
        C = 9
        H, W = self.grid_size_y, self.grid_size_x
        pseudo_image = np.zeros((H, W, C), dtype=np.float32)

        # Hint: Loop through the grouped_pillars.items(). Inside the loop, you will:
        for indices, points in grouped_pillars.items():
            # 1. Call a helper function (or inline the logic) to augment features.
            feat_vec = self.create_9d_feature_vec(indices, points)
            # print(feat_vec.shape)
            # 2. Sample or pad to self.max_points_per_pillar.
            if feat_vec.shape[0] > self.max_points_per_pillar :
                indices = np.random.choice(feat_vec.shape[0], self.max_points_per_pillar, replace=False)
                final_pillar = feat_vec[indices, :]
            else :
                padding = np.zeros((self.max_points_per_pillar - feat_vec.shape[0], C))
                # print(feat_vec.shape)
                # print(padding.shape)
                final_pillar = np.vstack([feat_vec, padding])
            # 3. Perform the max-pooling operation to get the final feature vector.
            pillar_feature = np.max(final_pillar, axis=0)
            # 4. Slot it into the pseudo_image array.
            col, row = indices
            if 0 <= col < W and 0 <= row < H :
                pseudo_image[row,col,:] = pillar_feature

        # Transpose to the (C, H, W) format expected by CNNs
        return np.transpose(pseudo_image, (2, 0, 1))


# --- Main execution block to test your implementation ---
if __name__ == "__main__":
    # --- Configuration ---
    # These parameters are typical for datasets like KITTI
    X_RANGE = (0, 69.12)
    Y_RANGE = (-34.56, 34.56)
    PILLAR_RES = (0.16, 0.16)
    MAX_POINTS = 32
    # In a real model, this would be 64, but we use 9 for our manual features
    OUTPUT_CHANNELS = 9

    # --- Create Dummy Data ---
    # Simulate a realistic LiDAR scan with ~120,000 points
    num_points = 120000
    np.random.seed(42)
    # Points are (x, y, z, intensity)
    # We'll generate points mostly within the grid, but some outside
    dummy_point_cloud = np.random.rand(num_points, 4).astype(np.float32)
    dummy_point_cloud[:, 0] *= 80  # x-coords in [0, 80]
    dummy_point_cloud[:, 1] = (dummy_point_cloud[:, 1] * 80) - 40 # y-coords in [-40, 40]
    dummy_point_cloud[:, 2] *= 3    # z-coords in [0, 3]
    dummy_point_cloud[:, 3] = np.clip(dummy_point_cloud[:, 3], 0, 1) # intensity in [0, 1]

    print(f"Generated a dummy point cloud with shape: {dummy_point_cloud.shape}")
    print("-" * 30)

    # --- Initialize and run the encoder ---
    encoder = PillarEncoder(
        grid_x_range=X_RANGE,
        grid_y_range=Y_RANGE,
        pillar_xy_resolution=PILLAR_RES,
        max_points_per_pillar=MAX_POINTS,
        output_channels=OUTPUT_CHANNELS
    )

    # This is the main call to your implementation
    pseudo_image_output = encoder.encode(dummy_point_cloud)

    print("-" * 30)
    print(f"Final pseudo-image generated with shape: {pseudo_image_output.shape}")

    # --- Assertions to check your work ---
    expected_H = int((Y_RANGE[1] - Y_RANGE[0]) / PILLAR_RES[1])
    expected_W = int((X_RANGE[1] - X_RANGE[0]) / PILLAR_RES[0])
    expected_C = OUTPUT_CHANNELS
    expected_shape = (expected_C, expected_H, expected_W)

    assert pseudo_image_output.shape == expected_shape, \
        f"Shape mismatch! Expected {expected_shape}, but got {pseudo_image_output.shape}"

    print("✅ Success! The output shape is correct.")