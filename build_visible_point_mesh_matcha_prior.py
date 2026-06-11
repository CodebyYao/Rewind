import json
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import Delaunay, cKDTree

from build_dataset_mesh_matcha_prior import (
    recolor_vertices_from_views,
    write_prior_mesh_and_manifest,
)
from mesh_render_utils import (
    draw_points_overlay,
    ensure_dir,
    get_zero_safe_object_points,
    load_cameras,
    load_final_data,
)


def parse_args():
    parser = ArgumentParser(
        description=(
            "Build a conservative visible-surface mesh prior from tracked object points. "
            "This is intended for cases without data/different_types/<case>/shape/matching/final_mesh.glb."
        )
    )
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--views", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--mask_dilate", type=int, default=3)
    parser.add_argument("--blend_original", type=float, default=0.0)
    parser.add_argument("--max_points", type=int, default=9000)
    parser.add_argument("--voxel_size", type=float, default=0.0)
    parser.add_argument("--edge_multiplier", type=float, default=4.0)
    parser.add_argument("--max_edge_length", type=float, default=0.0)
    parser.add_argument("--min_component_faces", type=int, default=20)
    parser.add_argument("--plane_axis", type=str, default="pca", choices=["pca", "xy", "xz", "yz"])
    return parser.parse_args()


def valid_object_points_and_colors(final_data, frame_idx):
    points = get_zero_safe_object_points(final_data, frame_idx)
    valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 1e-9)
    vis = final_data.get("object_visibilities")
    if vis is not None:
        valid &= np.asarray(vis[frame_idx], dtype=bool)
    colors = final_data.get("object_colors")
    if colors is None:
        point_colors = np.full((len(points), 3), 0.7, dtype=np.float32)
    else:
        point_colors = np.asarray(colors[frame_idx], dtype=np.float32)
        if point_colors.max() > 1.5:
            point_colors = point_colors / 255.0
    return points[valid].astype(np.float64), np.clip(point_colors[valid], 0.0, 1.0)


def downsample_points(points, colors, max_points, voxel_size):
    if voxel_size > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        pcd = pcd.voxel_down_sample(float(voxel_size))
        points = np.asarray(pcd.points, dtype=np.float64)
        colors = np.asarray(pcd.colors, dtype=np.float32)

    if max_points > 0 and len(points) > max_points:
        # Deterministic stride sampling keeps this script reproducible without a costly FPS pass.
        idx = np.linspace(0, len(points) - 1, int(max_points), dtype=np.int64)
        points = points[idx]
        colors = colors[idx]
    return points, colors


def projection_coordinates(points, plane_axis):
    centered = points - points.mean(axis=0, keepdims=True)
    if plane_axis == "xy":
        return points[:, [0, 1]]
    if plane_axis == "xz":
        return points[:, [0, 2]]
    if plane_axis == "yz":
        return points[:, [1, 2]]

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[:2].T
    return centered @ basis


def nearest_neighbor_scale(points):
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=min(2, len(points)))
    if dists.ndim == 1:
        nn = dists
    else:
        nn = dists[:, 1]
    nn = nn[np.isfinite(nn) & (nn > 1e-9)]
    if len(nn) == 0:
        return 0.01
    return float(np.median(nn))


def remove_long_edge_faces(points, faces, max_edge_length):
    if max_edge_length <= 0 or len(faces) == 0:
        return faces
    tri = points[faces]
    e01 = np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1)
    e12 = np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1)
    e20 = np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1)
    keep = np.maximum.reduce([e01, e12, e20]) <= max_edge_length
    return faces[keep]


def remove_small_components(vertices, faces, min_component_faces):
    if min_component_faces <= 1 or len(faces) == 0:
        return vertices, faces
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    components = mesh.split(only_watertight=False)
    kept = [comp for comp in components if len(comp.faces) >= min_component_faces]
    if not kept:
        return vertices, faces
    merged = trimesh.util.concatenate(kept)
    merged.remove_unreferenced_vertices()
    return np.asarray(merged.vertices, dtype=np.float64), np.asarray(merged.faces, dtype=np.int64)


def build_visible_mesh(points, colors, args):
    if len(points) < 3:
        raise ValueError(f"Need at least 3 object points, got {len(points)}")

    coords = projection_coordinates(points, args.plane_axis)
    # Remove duplicate 2D coordinates before Delaunay.
    rounded = np.round(coords, decimals=8)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    points = points[unique_idx]
    colors = colors[unique_idx]
    coords = coords[unique_idx]

    tri = Delaunay(coords)
    faces = np.asarray(tri.simplices, dtype=np.int64)
    nn_scale = nearest_neighbor_scale(points)
    max_edge = float(args.max_edge_length)
    if max_edge <= 0:
        max_edge = nn_scale * float(args.edge_multiplier)
    faces = remove_long_edge_faces(points, faces, max_edge)

    vertices, faces = remove_small_components(points, faces, int(args.min_component_faces))
    if len(faces) == 0:
        raise ValueError("Visible-point triangulation produced no faces after filtering")

    # Component filtering can compact vertices; transfer colors from nearest original point.
    tree = cKDTree(points)
    _, color_idx = tree.query(vertices, k=1)
    vertex_colors = colors[color_idx].astype(np.float32)
    return vertices, faces, vertex_colors, {
        "triangulation_method": "pca_delaunay",
        "plane_axis": args.plane_axis,
        "nearest_neighbor_median": nn_scale,
        "max_edge_length": max_edge,
        "input_point_count": int(len(points)),
    }


def save_overlay(output_dir, image, vertices, object_points, intrinsic, w2c, width, height):
    overlay = image.copy()
    overlay = draw_points_overlay(
        overlay,
        object_points[:: max(1, len(object_points) // 5000)],
        intrinsic,
        w2c,
        width,
        height,
        color=(0, 255, 0),
        radius=1,
    )
    overlay = draw_points_overlay(
        overlay,
        vertices[:: max(1, len(vertices) // 5000)],
        intrinsic,
        w2c,
        width,
        height,
        color=(255, 0, 255),
        radius=1,
    )
    cv2.imwrite(os.path.join(output_dir, "visible_point_mesh_overlay.png"), overlay)


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    case_dir = os.path.join(args.base_path, args.case_name)
    final_data = load_final_data(args.base_path, args.case_name)
    c2ws, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)

    points, colors = valid_object_points_and_colors(final_data, args.frame_idx)
    points, colors = downsample_points(points, colors, int(args.max_points), float(args.voxel_size))
    vertices, faces, vertex_colors, mesh_stats = build_visible_mesh(points, colors, args)

    recolored, observed, view_reports = recolor_vertices_from_views(
        case_dir,
        vertices,
        vertex_colors,
        args.views,
        args.frame_idx,
        intrinsics,
        w2cs,
        width,
        height,
        args.mask_dilate,
        args.output_dir,
        preview_prefix="visible_point_projection",
    )
    blend_original = float(np.clip(args.blend_original, 0.0, 1.0))
    final_colors = recolored
    if blend_original > 0:
        final_colors[observed] = (
            (1.0 - blend_original) * recolored[observed]
            + blend_original * vertex_colors[observed]
        )

    manifest_path = write_prior_mesh_and_manifest(
        args.output_dir,
        args.case_name,
        args.frame_idx,
        "visible_object_points",
        vertices,
        faces,
        np.clip(final_colors, 0.0, 1.0),
        observed,
        args.views,
        args.mask_dilate,
        blend_original,
        view_reports,
        mesh_source="visible_points",
        description="Visible-surface mesh reconstructed from tracked object points at the PhysTwin init frame.",
        extra_manifest={
            "visible_point_mesh": mesh_stats,
            "max_points": int(args.max_points),
            "voxel_size": float(args.voxel_size),
            "edge_multiplier": float(args.edge_multiplier),
            "min_component_faces": int(args.min_component_faces),
        },
    )

    image_path = os.path.join(case_dir, "color", str(args.views[0]), f"{args.frame_idx}.png")
    image = cv2.imread(image_path)
    if image is not None:
        save_overlay(
            args.output_dir,
            image,
            vertices,
            points,
            intrinsics[args.views[0]],
            w2cs[args.views[0]],
            width,
            height,
        )

    with open(os.path.join(args.output_dir, "visible_point_mesh_diagnostics.json"), "w") as f:
        json.dump(
            {
                "case_name": args.case_name,
                "frame_idx": int(args.frame_idx),
                "point_count": int(len(points)),
                "vertex_count": int(len(vertices)),
                "face_count": int(len(faces)),
                "colored_vertex_count": int(observed.sum()),
                "colored_vertex_ratio": float(observed.mean()),
                **mesh_stats,
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(manifest_path)


if __name__ == "__main__":
    main()
