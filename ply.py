from dataclasses import dataclass
from typing import List, Tuple
import numpy as  np

SAMPLE_DATA = """ply
format ascii 1.0
element vertex 5
property float x
property float y
property float z
property float intensity
end_header
0.0 0.0 0.0 12.5
0.1 0.0 0.0 10.0
0.2 0.1 0.0 20.0
0.2 0.2 0.2 15.0
0.3 0.2 0.1 11.0
"""


@dataclass
class PLYHeader:
    format: str             # "ascii", "binary_little_endian", ...
    version: str            # "1.0"
    vertex_count: int
    properties: List[Tuple[str, str]]  # e.g. [("x","float"), ("y","float"), ...]
    end_idx: int


def parse_ply_ascii_vertices(text: str, header: PLYHeader) -> "np.ndarray":
    # 1) Split lines; start reading at header.end_idx + 1
    # 2) Skip blanks / lines starting with "comment"
    # 3) Read exactly header.vertex_count rows
    # 4) For each row: split, check token count == len(header.properties), cast to float
    # 5) Return a float32 array of shape (vertex_count, len(properties))
    lines = text.strip().splitlines()
    print(lines)
    for s in lines[header.end_idx+1:]:
        if s.startswith("comments"):
            continue
        pkt_len = len(s.split())
        if (pkt_len != len(header.properties)) :
            raise ValueError("Packet Length do not match vertex count mentioned in the header")

    # time to cast to float and get going!
    # the shape is going to be like.. (total num of points recorded, total fields) - standard!
    arr = np.empty((header.vertex_count, len(header.properties)), dtype=np.float32)
    print(arr.shape)
    for i, data_line in enumerate(lines[header.end_idx+1:]):
        if s.startswith("comments"):
            continue
        dl = data_line.strip().split()
        # print(data_line)
        arr[i, :] = [np.float32(i) for i in dl]

    print("final array shape " , arr.shape)
    return arr



def parse_ply_header(text: str) -> PLYHeader:

    lines = text.splitlines()
    # print(text)
    # print(lines)
    file_type = lines[0]
    assert file_type == "ply"
    # # 2) parse "format <fmt> <ver>"
    # format_meta = lines[1].split()
    # # print(format_meta)
    # format_ = lines[1].split()[1]
    # version = float(lines[1].split()[2])
    
    # # 3) find "element vertex N" (ignore other elements for now)
    # vertex_N = int(lines[2].split()[2])

    # # 4) collect successive "property <type> <name>" lines until "end_header"
    # property =  []
    # for p in lines[3:]:
    #     if p.startswith("property") :
    #         # print(p.split()[1:])
    #         property.append((p.split()[2], p.split()[1]))
    format_  = None
    version_ = None
    vertex_N = None
    property = []
    end_idx = None

    for i, line in enumerate(lines) :
        line = line.strip()
        if not line or line.startswith("comment"):
            continue
        if line.startswith("format") :
            fv = line.split()
            format_  = fv[1]
            version_ = float(fv[2])
        if line.startswith("element "):
            in_vertex = line.startswith("element vertex ")
            if in_vertex:
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError("Malformed 'element vertex' line")
                vertex_N = int(parts[2])
        if line.startswith("property")  :
            pv = line.split()
            if len(pv) != 3:
                raise ValueError("Malformed property line")
            property.append((pv[2], pv[1]))
        if line.startswith("end_header") :
            end_idx = i
            break
    
    
    if format_ is None or version_ is None or \
        vertex_N is None or len(property) == 0 or end_idx is None:
        raise ValueError("PLY Header is Incomplete")

    return PLYHeader(
        format=format_,
        version=version_,
        vertex_count=vertex_N,
        properties=property,
        end_idx = end_idx
    )
    
def ply_ascii_string(points: np.ndarray, header: PLYHeader) -> str:
    N, D = points.shape
    if D != len(header.properties):
        raise ValueError("points columns must match number of properties")

    lines = []
    lines.append("ply")
    lines.append(f"format {header.format} {header.version}")
    lines.append(f"element vertex {N}")
    for name, typ in header.properties:  # e.g., ("x","float")
        lines.append(f"property {typ} {name}")
    lines.append("end_header")

    # Body: tokens must follow property order.
    # For now, treat everything as float when printing (okay for ascii round-trip).
    body = [" ".join(f"{v:.6f}" for v in row) for row in points]
    return "\n".join(lines + body) + "\n"


if __name__ == "__main__":
    header = parse_ply_header(SAMPLE_DATA)
    print(header)
    parse_ply_ascii_vertices(SAMPLE_DATA, header)