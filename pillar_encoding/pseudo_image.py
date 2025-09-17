import numpy as np
from augment_9d import augment_pillar_features

def create_pseudo_image(
        grouped_pillars ,#: dict,
        grid_min_xy, # tuple
        pillar_size_xy, #tuple
        output_shape , # (c,h,w)
        max_pillars_per_point
    ) : 

    c,h,w = output_shape
    pseudo_image = np.zeros(shape=(h, w, c), dtype=np.float32)

    # 
    for pillar_idx, points_in_pillars in grouped_pillars.items():
        augment_features = augment_pillar_features(points_in_pillars, pillar_idx, grid_min_xy, pillar_size_xy)
        num_points = augment_features.shape[0]
        # augment features shape -> (N, 9)
        if (num_points >= max_pillars_per_point) :
            indices = np.random.choice(num_points, max_pillars_per_point, replace=False)
            standardized_pillar = augment_features[indices, :]
        else :
            # padding!
            padding =  np.zeros((max_pillars_per_point - num_points, c)) # (pad, C), C=9
            # standardized_pillar = augment_features + padding
            # (N, 9) + (K, 9)
            standardized_pillar = np.vstack([augment_features, padding])

    # like PFN -- get max pool -> from (N, 9) to (1,9)
    pillar_feature = np.max(standardized_pillar, axis=0)

    # slot in now
    col, row = pillar_idx
    if 0 <= col < w and 0 <= row < h :
        pseudo_image[row, col, :] = pillar_feature

    return np.transpose(pseudo_image, (2,0,1))
