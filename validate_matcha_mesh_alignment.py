import json
import os
import pickle
from argparse import ArgumentParser

import numpy as np
import trimesh

from mesh_render_utils import get_zero_safe_object_points, load_final_data, load_mesh


def parse_args():
    parser = ArgumentParser(description="Compare a MAtCha mesh bbox against PhysTwin object nodes.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--matcha_manifest", type=str, required=True)
    parser.add_argument("--output_path", type=str, default=None)
    return parser.parse_args()


def bbox_stats(points):
    points = np.asarray(points, dtype=np.float64)
    bmin = points.min(axis=0)
    bmax = points.max(axis=0)
    extent = bmax - bmin
    center = 0.5 * (bmin + bmax)
    return bmin, bmax, extent, center


def main():
    args = parse_args()
    with open(args.matcha_manifest, "r") as f:
        manifest = json.load(f)
    mesh_path = manifest["mesh_path"]
    mesh = load_mesh(mesh_path)
    mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)

    final_data = load_final_data(args.base_path, args.case_name)
    object_points = get_zero_safe_object_points(final_data, args.frame_idx)

    mesh_min, mesh_max, mesh_extent, mesh_center = bbox_stats(mesh_vertices)
    obj_min, obj_max, obj_extent, obj_center = bbox_stats(object_points)
    extent_ratio = mesh_extent / np.maximum(obj_extent, 1e-8)
    center_offset = np.linalg.norm(mesh_center - obj_center)
    obj_diag = float(np.linalg.norm(obj_extent))
    center_offset_diag_ratio = center_offset / max(obj_diag, 1e-8)

    report = {
        "case_name": args.case_name,
        "frame_idx": int(args.frame_idx),
        "matcha_manifest": args.matcha_manifest,
        "mesh_path": mesh_path,
        "mesh_vertex_count": int(len(mesh_vertices)),
        "mesh_face_count": int(len(mesh.faces)),
        "mesh_bbox_min": mesh_min.tolist(),
        "mesh_bbox_max": mesh_max.tolist(),
        "mesh_bbox_extent": mesh_extent.tolist(),
        "mesh_bbox_center": mesh_center.tolist(),
        "object_bbox_min": obj_min.tolist(),
        "object_bbox_max": obj_max.tolist(),
        "object_bbox_extent": obj_extent.tolist(),
        "object_bbox_center": obj_center.tolist(),
        "mesh_to_object_extent_ratio": extent_ratio.tolist(),
        "center_offset": float(center_offset),
        "object_bbox_diag": obj_diag,
        "center_offset_object_diag_ratio": float(center_offset_diag_ratio),
        "looks_object_sized": bool(
            np.all(extent_ratio > 0.2)
            and np.all(extent_ratio < 5.0)
            and center_offset_diag_ratio < 2.0
        ),
    }

    print(json.dumps(report, indent=2))
    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
