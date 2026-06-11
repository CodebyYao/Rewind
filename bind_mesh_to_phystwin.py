import json
import os
import pickle
from argparse import ArgumentParser

import cv2
import numpy as np
import trimesh
import open3d as o3d
from scipy.spatial import KDTree

from mesh_render_utils import (
    deform_points_from_frame0,
    draw_points_overlay,
    ensure_dir,
    get_zero_safe_object_points,
    load_cameras,
    load_final_data,
    load_mesh,
    mesh_vertex_colors,
)


def parse_args():
    parser = ArgumentParser(description="Bind a colored mesh to PhysTwin object nodes.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--mesh_source", type=str, choices=["dataset_prior", "matcha"], required=True)
    parser.add_argument("--mesh_path", type=str, default=None)
    parser.add_argument("--matcha_manifest", type=str, default=None)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--knn_k", type=int, default=8)
    parser.add_argument(
        "--max_faces",
        type=int,
        default=0,
        help="Simplify mesh to this many faces before binding. Use 0 to keep the full mesh.",
    )
    parser.add_argument("--view_idx", type=int, default=0)
    return parser.parse_args()


def resolve_mesh_path(args):
    if args.mesh_path is not None:
        return args.mesh_path
    if args.mesh_source == "dataset_prior":
        return os.path.join(
            args.base_path, args.case_name, "shape", "matching", "final_mesh.glb"
        )
    if args.matcha_manifest is None:
        raise ValueError("--matcha_manifest or --mesh_path is required for matcha mesh")
    with open(args.matcha_manifest, "r") as f:
        manifest = json.load(f)
    mesh_path = manifest.get("mesh_path")
    if not mesh_path:
        raise ValueError(f"MAtCha manifest does not contain mesh_path: {args.matcha_manifest}")
    return mesh_path


def mesh_arrays(mesh):
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
        mesh_vertex_colors(mesh).astype(np.float32),
    )


def simplify_mesh_arrays(mesh, max_faces):
    vertices, faces, vertex_colors = mesh_arrays(mesh)
    if max_faces <= 0 or len(faces) <= max_faces:
        return vertices, faces, vertex_colors, False

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(faces)
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vertex_colors, 0.0, 1.0))
    o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
    o3d_mesh.remove_degenerate_triangles()
    o3d_mesh.remove_duplicated_triangles()
    o3d_mesh.remove_duplicated_vertices()
    o3d_mesh.remove_non_manifold_edges()

    simple_vertices = np.asarray(o3d_mesh.vertices, dtype=np.float64)
    simple_faces = np.asarray(o3d_mesh.triangles, dtype=np.int64)
    simple_colors = np.asarray(o3d_mesh.vertex_colors, dtype=np.float32)
    if len(simple_colors) != len(simple_vertices):
        simple_colors = np.ones((len(simple_vertices), 3), dtype=np.float32) * 0.75
    return simple_vertices, simple_faces, np.clip(simple_colors, 0.0, 1.0), True


def main():
    args = parse_args()
    final_data = load_final_data(args.base_path, args.case_name)
    mesh_path = resolve_mesh_path(args)
    mesh = load_mesh(mesh_path)
    original_face_count = int(len(mesh.faces))
    original_vertex_count = int(len(mesh.vertices))
    vertices, faces, vertex_colors, simplified = simplify_mesh_arrays(mesh, int(args.max_faces))

    if args.mesh_source == "dataset_prior":
        vertices = deform_points_from_frame0(vertices, final_data, args.frame_idx)

    object_points = get_zero_safe_object_points(final_data, args.frame_idx)
    k = min(int(args.knn_k), len(object_points))
    tree = KDTree(object_points)
    dists, indices = tree.query(vertices, k=k)
    if k == 1:
        dists = dists[:, None]
        indices = indices[:, None]
    weights = 1.0 / np.maximum(dists, 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)

    object_bbox_min = object_points.min(axis=0)
    object_bbox_max = object_points.max(axis=0)
    mesh_bbox_min = vertices.min(axis=0)
    mesh_bbox_max = vertices.max(axis=0)
    stats = {
        "mean_nearest_distance": float(np.mean(dists[:, 0])),
        "median_nearest_distance": float(np.median(dists[:, 0])),
        "max_nearest_distance": float(np.max(dists[:, 0])),
        "mesh_bbox_min": mesh_bbox_min.tolist(),
        "mesh_bbox_max": mesh_bbox_max.tolist(),
        "object_bbox_min": object_bbox_min.tolist(),
        "object_bbox_max": object_bbox_max.tolist(),
        "mesh_vertex_count": int(len(vertices)),
        "mesh_face_count": int(len(faces)),
        "original_mesh_vertex_count": original_vertex_count,
        "original_mesh_face_count": original_face_count,
        "mesh_simplified": bool(simplified),
        "max_faces": int(args.max_faces),
        "object_node_count": int(len(object_points)),
    }

    payload = {
        "case_name": args.case_name,
        "frame_idx": int(args.frame_idx),
        "mesh_source": args.mesh_source,
        "mesh_path": mesh_path,
        "knn_k": int(k),
        "vertices_init": vertices.astype(np.float32),
        "faces": faces,
        "vertex_colors": vertex_colors.astype(np.float32),
        "node_indices": indices.astype(np.int64),
        "weights": weights.astype(np.float32),
        "node_positions_init": object_points.astype(np.float32),
        "stats": stats,
    }
    ensure_dir(os.path.dirname(args.output_path))
    with open(args.output_path, "wb") as f:
        pickle.dump(payload, f)
    json_path = os.path.splitext(args.output_path)[0] + ".json"
    with open(json_path, "w") as f:
        json.dump(
            {k: v for k, v in payload.items() if k not in {"vertices_init", "faces", "vertex_colors", "node_indices", "weights", "node_positions_init"}},
            f,
            indent=2,
        )
        f.write("\n")

    c2ws, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)
    frame_path = os.path.join(
        args.base_path,
        args.case_name,
        "color",
        str(args.view_idx),
        f"{args.frame_idx}.png",
    )
    image = cv2.imread(frame_path)
    if image is not None:
        overlay = draw_points_overlay(
            image,
            vertices[:: max(1, len(vertices) // 5000)],
            intrinsics[args.view_idx],
            w2cs[args.view_idx],
            width,
            height,
            color=(255, 0, 255),
            radius=1,
        )
        overlay = draw_points_overlay(
            overlay,
            object_points[:: max(1, len(object_points) // 5000)],
            intrinsics[args.view_idx],
            w2cs[args.view_idx],
            width,
            height,
            color=(0, 255, 0),
            radius=1,
        )
        cv2.imwrite(os.path.splitext(args.output_path)[0] + "_overlay.png", overlay)

    bound_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=(np.clip(vertex_colors, 0, 1) * 255).astype(np.uint8),
        process=False,
    )
    bound_mesh.export(os.path.splitext(args.output_path)[0] + "_init_mesh.ply")
    print(args.output_path)


if __name__ == "__main__":
    main()
