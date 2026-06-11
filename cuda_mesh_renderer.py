import math

import numpy as np
from numba import cuda, float32, int32


@cuda.jit(device=True)
def _project_vertex(vx, vy, vz, w2c, intrinsic):
    cx = w2c[0, 0] * vx + w2c[0, 1] * vy + w2c[0, 2] * vz + w2c[0, 3]
    cy = w2c[1, 0] * vx + w2c[1, 1] * vy + w2c[1, 2] * vz + w2c[1, 3]
    cz = w2c[2, 0] * vx + w2c[2, 1] * vy + w2c[2, 2] * vz + w2c[2, 3]
    px = intrinsic[0, 0] * cx + intrinsic[0, 1] * cy + intrinsic[0, 2] * cz
    py = intrinsic[1, 0] * cx + intrinsic[1, 1] * cy + intrinsic[1, 2] * cz
    pz = intrinsic[2, 0] * cx + intrinsic[2, 1] * cy + intrinsic[2, 2] * cz
    if pz <= 1e-8:
        return 0.0, 0.0, cz, False
    return px / pz, py / pz, cz, True


@cuda.jit
def _rasterize_vertex_color_kernel(
    vertices,
    faces,
    colors,
    intrinsic,
    w2c,
    out,
    mask,
    zbuf,
    width,
    height,
):
    face_idx = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n_threads = cuda.blockDim.x

    if face_idx >= faces.shape[0]:
        return

    i0 = faces[face_idx, 0]
    i1 = faces[face_idx, 1]
    i2 = faces[face_idx, 2]

    x0, y0, z0, ok0 = _project_vertex(
        vertices[i0, 0], vertices[i0, 1], vertices[i0, 2], w2c, intrinsic
    )
    x1, y1, z1, ok1 = _project_vertex(
        vertices[i1, 0], vertices[i1, 1], vertices[i1, 2], w2c, intrinsic
    )
    x2, y2, z2, ok2 = _project_vertex(
        vertices[i2, 0], vertices[i2, 1], vertices[i2, 2], w2c, intrinsic
    )
    if not (ok0 and ok1 and ok2):
        return

    min_xf = min(x0, min(x1, x2))
    max_xf = max(x0, max(x1, x2))
    min_yf = min(y0, min(y1, y2))
    max_yf = max(y0, max(y1, y2))

    xmin = max(0, int(math.floor(min_xf)))
    xmax = min(width - 1, int(math.ceil(max_xf)))
    ymin = max(0, int(math.floor(min_yf)))
    ymax = min(height - 1, int(math.ceil(max_yf)))
    if xmax < xmin or ymax < ymin:
        return

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-8:
        return

    n_pix = (xmax - xmin + 1) * (ymax - ymin + 1)
    for pix_i in range(tid, n_pix, n_threads):
        local_x = pix_i % (xmax - xmin + 1)
        local_y = pix_i // (xmax - xmin + 1)
        px = xmin + local_x
        py = ymin + local_y

        sx = float32(px) + 0.5
        sy = float32(py) + 0.5
        w0 = ((y1 - y2) * (sx - x2) + (x2 - x1) * (sy - y2)) / denom
        w1 = ((y2 - y0) * (sx - x2) + (x0 - x2) * (sy - y2)) / denom
        w2 = 1.0 - w0 - w1
        if w0 < 0.0 or w1 < 0.0 or w2 < 0.0:
            continue

        depth = w0 * z0 + w1 * z1 + w2 * z2
        if depth <= 1e-8:
            continue

        old = cuda.atomic.min(zbuf, (py, px), depth)
        if depth <= old:
            r = w0 * colors[i0, 0] + w1 * colors[i1, 0] + w2 * colors[i2, 0]
            g = w0 * colors[i0, 1] + w1 * colors[i1, 1] + w2 * colors[i2, 1]
            b = w0 * colors[i0, 2] + w1 * colors[i1, 2] + w2 * colors[i2, 2]
            out[py, px, 0] = min(255, max(0, int(r * 255.0)))
            out[py, px, 1] = min(255, max(0, int(g * 255.0)))
            out[py, px, 2] = min(255, max(0, int(b * 255.0)))
            mask[py, px] = 255


class CudaVertexColorMeshRenderer:
    def __init__(self, faces, vertex_colors, intrinsic, w2c, width, height, threads_per_block=128):
        self.faces_d = cuda.to_device(np.asarray(faces, dtype=np.int32))
        self.colors_d = cuda.to_device(np.asarray(vertex_colors, dtype=np.float32))
        self.intrinsic_d = cuda.to_device(np.asarray(intrinsic, dtype=np.float32))
        self.w2c_d = cuda.to_device(np.asarray(w2c, dtype=np.float32))
        self.width = int(width)
        self.height = int(height)
        self.threads_per_block = int(threads_per_block)
        self.blocks = int(len(faces))
        self.zbuf_d = cuda.device_array((self.height, self.width), dtype=np.float32)
        self.mask_d = cuda.device_array((self.height, self.width), dtype=np.uint8)
        self.out_d = cuda.device_array((self.height, self.width, 3), dtype=np.uint8)

    def render(self, vertices, background_rgb):
        vertices_d = cuda.to_device(np.asarray(vertices, dtype=np.float32))
        self.out_d.copy_to_device(np.ascontiguousarray(background_rgb, dtype=np.uint8))
        self.mask_d.copy_to_device(np.zeros((self.height, self.width), dtype=np.uint8))
        self.zbuf_d.copy_to_device(np.full((self.height, self.width), np.inf, dtype=np.float32))
        _rasterize_vertex_color_kernel[self.blocks, self.threads_per_block](
            vertices_d,
            self.faces_d,
            self.colors_d,
            self.intrinsic_d,
            self.w2c_d,
            self.out_d,
            self.mask_d,
            self.zbuf_d,
            self.width,
            self.height,
        )
        cuda.synchronize()
        return self.out_d.copy_to_host(), self.mask_d.copy_to_host()
