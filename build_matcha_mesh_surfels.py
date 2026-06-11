import json
import os
import pickle
from argparse import ArgumentParser

import numpy as np

from mesh_render_utils import ensure_dir


def parse_args():
    parser = ArgumentParser(description="Create MAtCha-style 2D Gaussian surfels attached to a bound mesh.")
    parser.add_argument("--binding_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument(
        "--barycentric_level",
        type=int,
        default=2,
        help="Triangular surfel grid level per face. 1=center, 2=3 surfels, 3=6 surfels.",
    )
    parser.add_argument("--normalized_scale", type=float, default=0.5)
    parser.add_argument("--opacity", type=float, default=0.95)
    parser.add_argument("--include_edge_surfels", action="store_true")
    parser.add_argument(
        "--edge_scale_multiplier",
        type=float,
        default=0.8,
        help="Scale multiplier for extra edge surfels used to reduce seams.",
    )
    parser.add_argument(
        "--edge_samples",
        type=int,
        default=1,
        help="Number of seam-covering surfels to place along each triangle edge.",
    )
    parser.add_argument(
        "--edge_inset",
        type=float,
        default=0.0,
        help="Barycentric inset from the edge toward the opposite vertex for seam surfels.",
    )
    return parser.parse_args()


def regular_triangle_bary_coords(level):
    if level <= 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float32)
    coords = []
    for i in range(level):
        for j in range(level - i):
            k = level - 1 - i - j
            coords.append([(i + 0.5) / (level + 0.5), (j + 0.5) / (level + 0.5), (k + 0.5) / (level + 0.5)])
    coords = np.asarray(coords, dtype=np.float32)
    coords /= coords.sum(axis=1, keepdims=True)
    return coords


def edge_bary_coords(edge_samples, edge_inset):
    samples = max(1, int(edge_samples))
    inset = float(np.clip(edge_inset, 0.0, 0.45))
    if samples == 1:
        ts = np.array([0.5], dtype=np.float32)
    else:
        ts = np.linspace(0.0, 1.0, samples + 2, dtype=np.float32)[1:-1]

    coords = []
    for opposite in range(3):
        edge_vertices = [idx for idx in range(3) if idx != opposite]
        for t in ts:
            bary = np.zeros(3, dtype=np.float32)
            bary[opposite] = inset
            bary[edge_vertices[0]] = (1.0 - inset) * (1.0 - t)
            bary[edge_vertices[1]] = (1.0 - inset) * t
            coords.append(bary)
    return np.asarray(coords, dtype=np.float32)


def main():
    args = parse_args()
    with open(args.binding_path, "rb") as f:
        binding = pickle.load(f)

    faces = np.asarray(binding["faces"], dtype=np.int64)
    vertex_colors = np.asarray(binding["vertex_colors"], dtype=np.float32)
    bary = regular_triangle_bary_coords(int(args.barycentric_level))
    scale_multipliers_per_bary = np.ones((len(bary), 1), dtype=np.float32)
    if args.include_edge_surfels:
        edge_bary = edge_bary_coords(args.edge_samples, args.edge_inset)
        bary = np.concatenate([bary, edge_bary], axis=0)
        edge_scale = np.ones((len(edge_bary), 1), dtype=np.float32) * float(args.edge_scale_multiplier)
        scale_multipliers_per_bary = np.concatenate([scale_multipliers_per_bary, edge_scale], axis=0)
    n_faces = len(faces)
    n_per_face = len(bary)

    face_indices = np.repeat(np.arange(n_faces, dtype=np.int64), n_per_face)
    barycentric_coords = np.tile(bary, (n_faces, 1)).astype(np.float32)
    scale_multipliers = np.tile(scale_multipliers_per_bary, (n_faces, 1)).astype(np.float32)
    face_vertex_colors = vertex_colors[faces[face_indices]]
    surfel_colors = np.sum(face_vertex_colors * barycentric_coords[:, :, None], axis=1)

    payload = {
        "binding_path": args.binding_path,
        "case_name": binding.get("case_name"),
        "frame_idx": int(binding.get("frame_idx", -1)),
        "face_indices": face_indices,
        "barycentric_coords": barycentric_coords,
        "colors": np.clip(surfel_colors, 0.0, 1.0).astype(np.float32),
        "opacity": float(args.opacity),
        "normalized_scale": float(args.normalized_scale),
        "scale_multipliers": scale_multipliers,
        "barycentric_level": int(args.barycentric_level),
        "include_edge_surfels": bool(args.include_edge_surfels),
        "edge_scale_multiplier": float(args.edge_scale_multiplier),
        "edge_samples": int(args.edge_samples),
        "edge_inset": float(args.edge_inset),
        "surfel_count": int(len(face_indices)),
        "face_count": int(n_faces),
    }
    ensure_dir(os.path.dirname(args.output_path))
    with open(args.output_path, "wb") as f:
        pickle.dump(payload, f)
    with open(os.path.splitext(args.output_path)[0] + ".json", "w") as f:
        json.dump({k: v for k, v in payload.items() if k not in {"face_indices", "barycentric_coords", "colors", "scale_multipliers"}}, f, indent=2)
        f.write("\n")
    print(args.output_path)


if __name__ == "__main__":
    main()
