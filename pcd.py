"""
From-scratch LiDAR point cloud readers/writers
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np 

# ---- Sample tiny PCD (ASCII) for tests ----
PCD_SAMPLE_ASCII = """# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z intensity
SIZE 4 4 4 4
TYPE F F F F
COUNT 1 1 1 1
WIDTH 5
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 5
DATA ascii
0.0 0.0 0.0 12.53123123
0.1 0.0 0.0 10.0
0.2 0.1 0.0 20.0
0.2 0.2 0.2 15.0
0.3 0.2 0.1 11.0
"""

def field_index_map(header: PCDHeader) -> dict:
    return {name: i for i, name in enumerate(header.fields)}

def pcd_ascii_string(points: np.ndarray, fields: List[str]) -> str:
    N, D = points.shape
    if len(fields) != D:
        raise ValueError("fields length must equal points.shape[1]")
    header_lines = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        "FIELDS " + " ".join(fields),
        "SIZE " + " ".join(["4"] * D),
        "TYPE " + " ".join(["F"] * D),
        "COUNT " + " ".join(["1"] * D),
        f"WIDTH {N}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {N}",
        "DATA ascii",
    ]
    body_lines = [" ".join(f"{v:.6f}" for v in row) for row in points]
    return "\n".join(header_lines + body_lines) + "\n"


@dataclass
class PCDHeader:
    version: str
    fields: List[str]
    size: List[int]
    type: List[str]
    count: List[int]
    width: int
    height: int
    viewpoint: Tuple[float, float, float, float, float, float, float]
    points: int
    data: str  # 'ascii' | 'binary' | 'binary_compressed'

    def as_dict(self) -> Dict[str, object]:
        return {
            "version": self.version,
            "fields": self.fields,
            "size": self.size,
            "type": self.type,
            "count": self.count,
            "width": self.width,
            "height": self.height,
            "viewpoint": self.viewpoint,
            "points": self.points,
            "data": self.data,
        }

# ---- Helpers ----

def _is_comment_or_blank(line: str) -> bool:
    s = line.strip()
    return (not s) or s.startswith("#")

EXPECTED_HEADER = ["VERSION", "FIELDS", "SIZE", "TYPE", "COUNT", "WIDTH", "HEIGHT", "VIEWPOINT", "POINTS", "DATA"]

def is_number(s: str) -> bool:
    try:
        float(s)  # Try converting to float
        return True
    except ValueError:
        return False


def validate_header(pcd_header : PCDHeader) :
    # 1. validate lengths -- len(fields) == len(size) == len(type) == len(count) >= 3
    # 2. check points = width * height
    # 3. restrict DATA to {ascii, binary, binary_compressed}
    if not (len(pcd_header.fields) == len(pcd_header.size) \
            == len(pcd_header.type) == len(pcd_header.count) >= 3):
        raise ValueError("One of the headers : fields, size, type, count are not equal or greater than zero")
    if pcd_header.points :
        if not (pcd_header.points == pcd_header.width * pcd_header.height) :
            raise ValueError("Points don't match with PCD header or Height") 
    if pcd_header.data not in ["ascii", "binary", "binary_compressed"] :
        raise ValueError("DATA field is with unexpected value. Should strictly be amongst ascii, binary, binary_compressed")
    
    # validate viewpoint two to be 7 tuple exact!
    if len(pcd_header.viewpoint) != 7:
        raise ValueError("Viewpoint count is not equals to 7. Please check! ")

    print("header validation passed! Woohooo ")


def parse_pcd_header(text: str) -> PCDHeader:
    lines = text.splitlines()
    # 1/ collect keys up to the DATA line
    header_pairs = {}
    data_idx = -1
    for line in lines :
        data_idx+=1
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        # print(toks)
        key = toks[0]
        if key not in EXPECTED_HEADER:
            raise KeyError("Unexpected Key found in the header : ", key)
        # finish the parsing on DATA
        if key.upper() == "DATA":
            header_pairs['DATA'] = [toks[1].lower()]
            break
        header_pairs[key.upper()] = toks[1:]
    print(header_pairs)
    header = PCDHeader(
        version = header_pairs["VERSION"][0],
        fields  = header_pairs["FIELDS"],
        size = [int(x) for x in header_pairs["SIZE"]],
        type = header_pairs["TYPE"],
        count = [int(x) for x in header_pairs["COUNT"]],
        width  = int(header_pairs["WIDTH"][0]),
        height = int(header_pairs["HEIGHT"][0]),
        viewpoint = tuple(float(x) for x in header_pairs["VIEWPOINT"]),
        points = int(header_pairs["POINTS"][0]),
        data = str(header_pairs["DATA"][0])
    )
    validate_header(header)
    print(data_idx)

    # continue after data_idx
    # data_points = lines[data_idx+1:]
    # for data in data_points:
    #     parse_pcd_ascii_points(data, header)
    return header


def parse_pcd_ascii_points(text: str, header: PCDHeader) -> "np.ndarray":
    # 1. Find line after the DATA key 
    # 2. after data line, are rows...you expect exactly header.points rows
    # 3. split each rows. check num of tokens == len of fields. cast to float and fill array
    lines= text.splitlines()
    data_idx = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("DATA") :
            # data = lines[i+1:] #copying data is a big thing.. create idx instead!
            data_idx = i+1
            break

    if data_idx is None:
        raise ValueError("No dataline found in the PCD! ")
    
    # create an array of points
    # it should be like shape (points, len(fields))
    # so something like
        # 0.0 0.0 0.0 12.5
        # 0.1 0.0 0.0 10.0
        # 0.2 0.1 0.0 20.0
        # 0.2 0.2 0.2 15.0
        # 0.3 0.2 0.1 11.0
    
    num_fields = len(header.fields)
    arr = np.empty((header.points, num_fields), dtype=np.float32)
    # now time to fill an array!
    for i, data_line in enumerate(lines[data_idx:]):
        # print(data_line)
        tokns = data_line.split()
        if len(tokns)!=num_fields:
            raise ValueError("Mismatch - total data points in the row do not match provided field in the header ")
        arr[i, : ] = [float(x) for x in tokns]  #forcing dtype to be float 
    
    print("shape of the dataset array created ", arr.shape) 
    return arr


def voxel_downsample(points: np.ndarray, header: PCDHeader, voxel_size: float = 0.1) -> np.ndarray:
    if voxel_size <= 0:
        raise ValueError("voxel_size must be > 0")

    fmap = field_index_map(header)
    for req in ("x", "y", "z"):
        if req not in fmap:
            raise ValueError(f"Required field '{req}' not found")

    xyz = points[:, [fmap["x"], fmap["y"], fmap["z"]]]

    # 1) pick an origin (min per axis is robust for negatives)
    mins = xyz.min(axis=0)

    # 2) compute integer voxel indices for each point
    idx = np.floor((xyz - mins)/voxel_size).astype(int)
    # print(xyz)
    # [[0.  0.  0. ]
    # [0.1 0.  0. ]
    # [0.2 0.1 0. ]
    # [0.2 0.2 0.2]
    # [0.3 0.2 0.1]]
    # [[0 0 0]
    # [0 0 0]
    # [1 0 0]
    # [1 1 1]
    # [2 1 0]]
    # print(idx)

    # print(np.unique(idx, axis=0).shape[0])

    # # 3) make a 1D key per point so equal voxels share a key
    acc = {} # (i,j,k) -> [sum vec, count]
    for p, key in zip(points, map(tuple, idx)) :
        if key in acc.keys() :
            acc[key][0] += p
            acc[key][1] += 1
        else :
            acc[key] = [p.astype(np.float64, copy=True), 1]

    #  4) group-by voxel and compute centroid per group
    out = []
    for sum_vec, cnt in acc.values():
        out.append(sum_vec/ cnt)

    down = np.asarray(out, dtype=np.float32)
    print("down ", down.shape)
    return down


def pcd_ascii_string(points: np.ndarray, fields: List[str]) -> str:
    N, D = points.shape
    if len(fields) != D:
        raise ValueError("fields length must equal points.shape[1]")

    # TODO: build header_lines exactly in this order:
    pcd_info = "# .PCD v0.7 - Point Cloud Data file format"
    version =  "VERSION 0.7"
    field = "FIELDS " + " ".join(fields)
    size =  "SIZE " + " ".join(["4"] * D)
    type_ = "TYPE " + " ".join(["F"] * D)
    count =  "COUNT " + " ".join(["1"] * D)
    width = f"WIDTH {N}"
    height = "HEIGHT 1"
    viewpoint = "VIEWPOINT 0 0 0 1 0 0 0"
    points_r =  f"POINTS {N}"
    datainfo = "DATA ascii"

    header_lines = [pcd_info, version, field, size, type_, count, width,
                    height, viewpoint, points_r, datainfo ]  # <-- fill this list of 11 strings
    
    data_lines = []
    for point in points : 
        data_lines.append(" ".join(str(pt) for pt in point))
        #  [" ".join(f"{v:.6f}" for v in row) for row in points] ?
    # print(points)

    # We’ll add the body next step.
    return "\n".join(header_lines + data_lines) + "\n"


if __name__ == "__main__":
    try:
        hdr = parse_pcd_header(PCD_SAMPLE_ASCII)
        pts = parse_pcd_ascii_points(PCD_SAMPLE_ASCII, hdr)
        down = voxel_downsample(pts, hdr, voxel_size=0.15)
        s = pcd_ascii_string(down,hdr.fields)

        hdr2 = parse_pcd_header(s)
        pts2 = parse_pcd_ascii_points(s, hdr2)
        print(pts.shape, "→", down.shape, "→", pts2.shape)

    except Exception as e:
        print("Error e : ", e)
    else:
        d = hdr.as_dict()
        assert d["version"] == "0.7"
        assert d["fields"] == ["x", "y", "z", "intensity"]
        assert d["size"] == [4, 4, 4, 4]
        assert d["type"] == ["F", "F", "F", "F"]
        assert d["count"] == [1, 1, 1, 1]
        assert d["width"] == 5 and d["height"] == 1 and d["points"] == 5
        assert d["data"] == "ascii"
        print("All header assertions passed!")

        # Preview how we'll use it in Step 2 (not implemented yet):
        # We'll compute per-point byte stride for binary, and field indices for ASCII parsing.
        print("Fields:", d["fields"])
