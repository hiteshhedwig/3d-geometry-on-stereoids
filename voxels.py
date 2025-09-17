# Time to cook - Voxels!
import numpy as np

def quantize_and_mask(points, origin, voxel_size, grid_shape):
    # points: (N,3) float32 [x,y,z]
    # origin: (3,)
    # voxel_size: (3,)
    # grid_shape: (3,) = [nx, ny, nz]
    rel = (points - origin) / voxel_size              # (N,3) — broadcasting
    idx = np.floor(rel).astype(np.int32)              # (N,3) integer voxel indices
    # this is idx! value!!
    print(idx)
    print(idx.shape)

    # mask = (
    #             (0 <= idx[:, 0]) &  (idx[:,0] < grid_shape[0]) &
    #             (0 <= idx[:, 1]) & (idx[:,1]< grid_shape[1]) & 
    #             (0 <= idx[:, 2]) & (idx[:,2]< grid_shape[2])
    #         )
    # above one is too big - below one uses broadcasting!
    mask = ((idx >=0 ) & (idx < grid_shape)).all(axis=1)
    idx_valid = idx[mask]

    # print("idx_valid ", idx_valid)
    return idx_valid, mask


def voxel_indices(points, origin, voxel_size):
    # points: (N,3) float32 [x,y,z]
    # origin: (3,) e.g., [0.0, -40.0, -3.0]
    # voxel_size: (3,) e.g., [0.2, 0.2, 0.4]
    rel = (points - origin) / voxel_size
    idx = np.floor(rel).astype(np.int32)   # (N,3)
    return idx

if __name__ == "__main__" :
    points = np.array([
                        [1.2,  5.5,  0.4],
                        [3.1,  2.2,  1.5],
                        [7.8,  0.6,  2.3],
                        [4.5, 10.0,  1.0],
                        [2.0,  8.9,  0.8]
                    ], dtype=np.float32)

    origin = np.array([0.0, -40.0, -3.0], dtype=np.float32)
    voxel_size = np.array([0.2, 0.2, 0.4], dtype=np.float32)

    grid_shape = np.array([350, 400, 15], dtype=np.int32)
    idx_valid, mask = quantize_and_mask(points, origin, voxel_size, grid_shape)

    # lin -> the linearized (flattened) voxel index
    # basically, like representing the 3d voxels in a form of 1D array
    # should be mapped like - lin = (ix * ny + iy) * nz + iz
    print("linearize!")
    # should be one liner?!!
    nx, ny, nz = grid_shape
    ix = idx_valid[:, 0].astype(np.int64)
    iy = idx_valid[:, 1].astype(np.int64)
    iz = idx_valid[:, 2].astype(np.int64)

    lin = (ix*ny + iy) * nz + iz
    print(lin)

    # 1. Get unique voxel keys
    key, invs, count = np.unique(lin, return_counts=True, 
                                                return_inverse=True)
    print(key)
    print("inv " , invs)
    print(count)

    # -------
    # 2. accumulate point coordinates per voxel rows
    points_valid = points[mask]
    V = len(key)
    voxel_sum = np.zeros((V, 3), dtype=np.float64)

    # it works inplace!!!
    # invs tells us that - invs gives us rows where we need to make changes
    print(points_valid)
    np.add.at(voxel_sum, invs, points_valid)
    print(voxel_sum)

    voxel_mean = voxel_sum / count[:, None]
    print(voxel_mean)

