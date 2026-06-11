import json
import os
import pickle

import cv2
import numpy as np
import trimesh
from scipy.spatial import KDTree


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def load_final_data(base_path, case_name):
    with open(os.path.join(base_path, case_name, "final_data.pkl"), "rb") as f:
        return pickle.load(f)


def load_cameras(base_path, case_name):
    with open(os.path.join(base_path, case_name, "calibrate.pkl"), "rb") as f:
        c2ws = pickle.load(f)
    with open(os.path.join(base_path, case_name, "metadata.json"), "r") as f:
        metadata = json.load(f)
    c2ws = np.asarray(c2ws, dtype=np.float64)
    w2cs = np.linalg.inv(c2ws)
    intrinsics = np.asarray(metadata["intrinsics"], dtype=np.float64)
    width, height = metadata["WH"]
    return c2ws, w2cs, intrinsics, int(width), int(height)


def get_zero_safe_object_points(final_data, frame_idx):
    object_points = final_data["object_points"]
    if frame_idx == 0:
        return object_points[0].copy()

    obj0 = object_points[0]
    objt = object_points[frame_idx]
    vis = final_data.get("object_visibilities")
    if vis is None:
        valid = np.linalg.norm(objt, axis=1) > 1e-9
    else:
        valid = vis[frame_idx] & (np.linalg.norm(objt, axis=1) > 1e-9)
    if valid.sum() == 0:
        raise ValueError(f"No valid object points at frame {frame_idx}")

    fixed = obj0.copy()
    fixed[valid] = objt[valid]
    delta = fixed - obj0
    if (~valid).sum() > 0:
        tree = KDTree(obj0[valid])
        _, nn_idx = tree.query(obj0[~valid])
        nearest_valid = np.where(valid)[0][nn_idx]
        fixed[~valid] = obj0[~valid] + delta[nearest_valid]
    return fixed


def deform_points_from_frame0(points, final_data, frame_idx):
    obj0 = final_data["object_points"][0]
    objt = get_zero_safe_object_points(final_data, frame_idx)
    delta = objt - obj0
    tree = KDTree(obj0)
    _, nn_idx = tree.query(points)
    return points + delta[nn_idx]


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [geom for geom in mesh.geometry.values() if len(geom.vertices) > 0]
        )
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh has no vertices/faces: {path}")
    return mesh


def mesh_vertex_colors(mesh):
    colors = None
    visual = getattr(mesh, "visual", None)
    if visual is not None and hasattr(visual, "vertex_colors"):
        vc = np.asarray(visual.vertex_colors)
        if len(vc) == len(mesh.vertices):
            colors = vc[:, :3].astype(np.float32)
            if colors.max() > 1.0:
                colors /= 255.0
    if colors is None and visual is not None and hasattr(visual, "uv"):
        uv = np.asarray(visual.uv)
        material = getattr(visual, "material", None)
        texture = None
        for attr in ("baseColorTexture", "image"):
            if material is not None and hasattr(material, attr):
                texture = getattr(material, attr)
                if texture is not None:
                    break
        if texture is not None and len(uv) == len(mesh.vertices):
            tex = np.asarray(texture.convert("RGB"), dtype=np.float32) / 255.0
            tex_h, tex_w = tex.shape[:2]
            u = np.clip(uv[:, 0], 0.0, 1.0)
            v = np.clip(uv[:, 1], 0.0, 1.0)
            x = np.rint(u * (tex_w - 1)).astype(np.int64)
            y = np.rint((1.0 - v) * (tex_h - 1)).astype(np.int64)
            colors = tex[y, x]
    if colors is None:
        colors = np.ones((len(mesh.vertices), 3), dtype=np.float32) * 0.75
    return np.clip(colors, 0.0, 1.0)


def project_points(points, intrinsic, w2c, width, height):
    points = np.asarray(points, dtype=np.float64)
    points_h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    cam = (w2c @ points_h.T).T[:, :3]
    pix_h = (intrinsic @ cam.T).T
    valid_depth = pix_h[:, 2] > 1e-8
    pixels = np.zeros((len(points), 2), dtype=np.float64)
    pixels[valid_depth] = pix_h[valid_depth, :2] / pix_h[valid_depth, 2:3]
    valid = (
        valid_depth
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    return pixels, cam[:, 2], valid


def draw_points_overlay(image, points, intrinsic, w2c, width, height, color, radius=2):
    pixels, _, valid = project_points(points, intrinsic, w2c, width, height)
    out = image.copy()
    for u, v in pixels[valid]:
        cv2.circle(out, (int(round(u)), int(round(v))), radius, color, -1, cv2.LINE_AA)
    return out


def render_vertex_color_mesh(
    vertices,
    faces,
    vertex_colors,
    background_bgr,
    intrinsic,
    w2c,
    width,
    height,
):
    pixels, depth, valid = project_points(vertices, intrinsic, w2c, width, height)
    out = background_bgr.copy()
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)

    face_depth = depth[faces].mean(axis=1)
    order = np.argsort(face_depth)[::-1]
    for face_idx in order:
        face = faces[face_idx]
        if not valid[face].all():
            continue
        pts = np.round(pixels[face]).astype(np.int32)
        xmin = max(int(pts[:, 0].min()), 0)
        xmax = min(int(pts[:, 0].max()), width - 1)
        ymin = max(int(pts[:, 1].min()), 0)
        ymax = min(int(pts[:, 1].max()), height - 1)
        if xmax < xmin or ymax < ymin:
            continue
        yy, xx = np.mgrid[ymin : ymax + 1, xmin : xmax + 1]
        p0, p1, p2 = pts.astype(np.float32)
        denom = (
            (p1[1] - p2[1]) * (p0[0] - p2[0])
            + (p2[0] - p1[0]) * (p0[1] - p2[1])
        )
        if abs(float(denom)) < 1e-8:
            continue
        w0 = ((p1[1] - p2[1]) * (xx - p2[0]) + (p2[0] - p1[0]) * (yy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (xx - p2[0]) + (p0[0] - p2[0]) * (yy - p2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        tri_depth = w0 * depth[face[0]] + w1 * depth[face[1]] + w2 * depth[face[2]]
        region_z = zbuf[ymin : ymax + 1, xmin : xmax + 1]
        update = inside & (tri_depth < region_z)
        if not update.any():
            continue
        color = (
            w0[..., None] * vertex_colors[face[0]]
            + w1[..., None] * vertex_colors[face[1]]
            + w2[..., None] * vertex_colors[face[2]]
        )
        region = out[ymin : ymax + 1, xmin : xmax + 1]
        region[update] = np.clip(color[update, ::-1] * 255.0, 0, 255).astype(np.uint8)
        region_z[update] = tri_depth[update]
        mask[ymin : ymax + 1, xmin : xmax + 1][update] = 255
    return out, mask
