import json
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from build_dataset_mesh_matcha_prior import (
    recolor_vertices_from_views,
    write_prior_mesh_and_manifest,
)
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
    parser = ArgumentParser(
        description="Build a densified, conservatively point-fit dataset mesh prior for MAtCha surfels."
    )
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--views", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--mesh_path", type=str, default=None)
    parser.add_argument("--mask_dilate", type=int, default=3)
    parser.add_argument("--blend_original", type=float, default=0.0)
    parser.add_argument("--face_multiplier", type=float, default=8.0)
    parser.add_argument("--max_displacement", type=float, default=0.015)
    parser.add_argument("--fit_distance_threshold", type=float, default=0.025)
    parser.add_argument("--fit_strength", type=float, default=0.65)
    parser.add_argument("--smoothing_iterations", type=int, default=5)
    parser.add_argument("--smoothing_lambda", type=float, default=0.35)
    parser.add_argument("--contact_z_quantile", type=float, default=0.08)
    parser.add_argument("--contact_weight", type=float, default=0.15)
    parser.add_argument("--min_visible_views", type=int, default=1)
    return parser.parse_args()


def interpolate_vertex_colors(old_vertices, old_colors, new_vertices):
    tree = cKDTree(np.asarray(old_vertices, dtype=np.float64))
    dists, idx = tree.query(np.asarray(new_vertices, dtype=np.float64), k=min(4, len(old_vertices)))
    if idx.ndim == 1:
        idx = idx[:, None]
        dists = dists[:, None]
    weights = 1.0 / np.maximum(dists, 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.sum(np.asarray(old_colors, dtype=np.float32)[idx] * weights[..., None], axis=1)


def subdivide_to_face_multiplier(vertices, faces, colors, face_multiplier):
    target_faces = max(int(round(len(faces) * float(face_multiplier))), len(faces))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    current_colors = colors
    iterations = 0
    while len(mesh.faces) < target_faces:
        next_vertices, next_faces = trimesh.remesh.subdivide(
            np.asarray(mesh.vertices), np.asarray(mesh.faces)
        )
        current_colors = interpolate_vertex_colors(mesh.vertices, current_colors, next_vertices)
        mesh = trimesh.Trimesh(vertices=next_vertices, faces=next_faces, process=False)
        iterations += 1
        if iterations >= 4:
            break
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
        np.asarray(current_colors, dtype=np.float32),
        iterations,
        target_faces,
    )


def visible_object_points(final_data, frame_idx):
    points = get_zero_safe_object_points(final_data, frame_idx)
    valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 1e-9)
    vis = final_data.get("object_visibilities")
    if vis is not None:
        valid &= vis[frame_idx]
    return points[valid], valid


def vertex_visible_counts(vertices, views, intrinsics, w2cs, width, height, case_dir, frame_idx, mask_dilate):
    counts = np.zeros(len(vertices), dtype=np.int32)
    for view_idx in views:
        from build_dataset_mesh_matcha_prior import load_object_mask
        from mesh_render_utils import project_points

        mask, _ = load_object_mask(case_dir, view_idx, frame_idx, width, height, mask_dilate)
        pixels, _, valid = project_points(vertices, intrinsics[view_idx], w2cs[view_idx], width, height)
        px = np.rint(pixels[:, 0]).astype(np.int64)
        py = np.rint(pixels[:, 1]).astype(np.int64)
        valid_idx = np.where(valid)[0]
        in_mask = np.zeros(len(vertices), dtype=bool)
        in_mask[valid_idx] = mask[py[valid_idx], px[valid_idx]]
        counts += (valid & in_mask).astype(np.int32)
    return counts


def smooth_displacements(vertices, faces, displacements, movable, iterations, smoothing_lambda):
    if iterations <= 0:
        return displacements
    adjacency = [[] for _ in range(len(vertices))]
    for tri in faces:
        a, b, c = tri
        adjacency[a].extend((b, c))
        adjacency[b].extend((a, c))
        adjacency[c].extend((a, b))
    adjacency = [np.unique(nbrs).astype(np.int64) for nbrs in adjacency]
    out = displacements.copy()
    movable = movable.astype(bool)
    lam = float(np.clip(smoothing_lambda, 0.0, 1.0))
    for _ in range(int(iterations)):
        new_out = out.copy()
        for idx, nbrs in enumerate(adjacency):
            if not movable[idx] or len(nbrs) == 0:
                continue
            nbr_disp = out[nbrs].mean(axis=0)
            new_out[idx] = (1.0 - lam) * out[idx] + lam * nbr_disp
        out = new_out
    return out


def chamfer_stats(a, b):
    if len(a) == 0 or len(b) == 0:
        return {"mean": None, "median": None, "p95": None}
    tree_b = cKDTree(b)
    tree_a = cKDTree(a)
    dist_ab = tree_b.query(a, k=1)[0]
    dist_ba = tree_a.query(b, k=1)[0]
    both = np.concatenate([dist_ab, dist_ba])
    return {
        "mean": float(np.mean(both)),
        "median": float(np.median(both)),
        "p95": float(np.quantile(both, 0.95)),
    }


def conservative_fit(vertices, faces, object_points, visible_counts, args):
    tree = cKDTree(object_points)
    dists, idx = tree.query(vertices, k=1)
    target = object_points[idx]
    raw_delta = target - vertices
    max_disp = float(args.max_displacement)
    norms = np.linalg.norm(raw_delta, axis=1)
    clipped_delta = raw_delta.copy()
    large = norms > max_disp
    clipped_delta[large] *= (max_disp / np.maximum(norms[large], 1e-9))[:, None]

    close = dists <= float(args.fit_distance_threshold)
    visible = visible_counts >= int(args.min_visible_views)
    z_contact = np.quantile(vertices[:, 2], float(np.clip(args.contact_z_quantile, 0.0, 1.0)))
    contact_like = vertices[:, 2] <= z_contact
    weights = close.astype(np.float32) * visible.astype(np.float32) * float(args.fit_strength)
    weights[contact_like] *= float(np.clip(args.contact_weight, 0.0, 1.0))
    displacement = clipped_delta * weights[:, None]
    displacement = smooth_displacements(
        vertices,
        faces,
        displacement,
        weights > 0,
        int(args.smoothing_iterations),
        float(args.smoothing_lambda),
    )
    disp_norm = np.linalg.norm(displacement, axis=1)
    over = disp_norm > max_disp
    displacement[over] *= (max_disp / np.maximum(disp_norm[over], 1e-9))[:, None]
    fitted = vertices + displacement
    return fitted, {
        "nearest_distance_mean": float(np.mean(dists)),
        "nearest_distance_median": float(np.median(dists)),
        "nearest_distance_p95": float(np.quantile(dists, 0.95)),
        "eligible_vertex_count": int((close & visible).sum()),
        "contact_like_vertex_count": int(contact_like.sum()),
        "contact_z_threshold": float(z_contact),
        "displacement_mean": float(np.mean(np.linalg.norm(displacement, axis=1))),
        "displacement_median": float(np.median(np.linalg.norm(displacement, axis=1))),
        "displacement_p95": float(np.quantile(np.linalg.norm(displacement, axis=1), 0.95)),
        "displacement_max": float(np.max(np.linalg.norm(displacement, axis=1))),
        "contact_displacement_mean": float(np.mean(np.linalg.norm(displacement[contact_like], axis=1))) if contact_like.any() else 0.0,
        "contact_displacement_max": float(np.max(np.linalg.norm(displacement[contact_like], axis=1))) if contact_like.any() else 0.0,
    }


def save_fit_overlay(output_dir, image, before_vertices, after_vertices, object_points, intrinsic, w2c, width, height):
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
        before_vertices[:: max(1, len(before_vertices) // 5000)],
        intrinsic,
        w2c,
        width,
        height,
        color=(255, 0, 0),
        radius=1,
    )
    overlay = draw_points_overlay(
        overlay,
        after_vertices[:: max(1, len(after_vertices) // 5000)],
        intrinsic,
        w2c,
        width,
        height,
        color=(255, 0, 255),
        radius=1,
    )
    path = os.path.join(output_dir, "dense_fit_overlay_view0.png")
    cv2.imwrite(path, overlay)
    return path


def main():
    args = parse_args()
    case_dir = os.path.join(args.base_path, args.case_name)
    mesh_path = args.mesh_path or os.path.join(case_dir, "shape", "matching", "final_mesh.glb")
    ensure_dir(args.output_dir)

    final_data = load_final_data(args.base_path, args.case_name)
    _, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)
    object_points, _ = visible_object_points(final_data, args.frame_idx)
    if len(object_points) == 0:
        raise ValueError(f"No visible object points at frame {args.frame_idx}")

    mesh = load_mesh(mesh_path)
    vertices0 = np.asarray(mesh.vertices, dtype=np.float64)
    faces0 = np.asarray(mesh.faces, dtype=np.int64)
    base_colors0 = mesh_vertex_colors(mesh).astype(np.float32)
    deformed_vertices = deform_points_from_frame0(vertices0, final_data, args.frame_idx)

    dense_vertices, dense_faces, dense_colors, subdiv_iters, target_faces = subdivide_to_face_multiplier(
        deformed_vertices,
        faces0,
        base_colors0,
        args.face_multiplier,
    )
    visible_counts = vertex_visible_counts(
        dense_vertices,
        args.views,
        intrinsics,
        w2cs,
        width,
        height,
        case_dir,
        args.frame_idx,
        args.mask_dilate,
    )
    fitted_vertices, fit_report = conservative_fit(
        dense_vertices,
        dense_faces,
        object_points,
        visible_counts,
        args,
    )
    fit_report["chamfer_before"] = chamfer_stats(dense_vertices, object_points)
    fit_report["chamfer_after"] = chamfer_stats(fitted_vertices, object_points)

    observed_colors, observed, view_reports = recolor_vertices_from_views(
        case_dir,
        fitted_vertices,
        dense_colors,
        args.views,
        args.frame_idx,
        intrinsics,
        w2cs,
        width,
        height,
        args.mask_dilate,
        args.output_dir,
        preview_prefix="dense_projection",
    )
    blend_original = float(np.clip(args.blend_original, 0.0, 1.0))
    vertex_colors = observed_colors
    if blend_original > 0:
        vertex_colors[observed] = (
            (1.0 - blend_original) * observed_colors[observed]
            + blend_original * dense_colors[observed]
        )
    vertex_colors = np.clip(vertex_colors, 0.0, 1.0)

    frame_path = os.path.join(case_dir, "color", str(args.views[0]), f"{args.frame_idx}.png")
    image = cv2.imread(frame_path)
    overlay_path = None
    if image is not None:
        overlay_path = save_fit_overlay(
            args.output_dir,
            image,
            dense_vertices,
            fitted_vertices,
            object_points,
            intrinsics[args.views[0]],
            w2cs[args.views[0]],
            width,
            height,
        )

    diagnostics = {
        "mesh_source": "dense_dataset_mesh_matcha_prior",
        "source_vertex_count": int(len(vertices0)),
        "source_face_count": int(len(faces0)),
        "target_face_count": int(target_faces),
        "subdivision_iterations": int(subdiv_iters),
        "face_multiplier": float(args.face_multiplier),
        "max_displacement": float(args.max_displacement),
        "fit_distance_threshold": float(args.fit_distance_threshold),
        "fit_strength": float(args.fit_strength),
        "smoothing_iterations": int(args.smoothing_iterations),
        "smoothing_lambda": float(args.smoothing_lambda),
        "contact_z_quantile": float(args.contact_z_quantile),
        "contact_weight": float(args.contact_weight),
        "min_visible_views": int(args.min_visible_views),
        "visible_object_point_count": int(len(object_points)),
        "visible_vertex_count": int((visible_counts >= int(args.min_visible_views)).sum()),
        "fit_report": fit_report,
        "dense_fit_overlay": overlay_path,
    }
    with open(os.path.join(args.output_dir, "dense_fit_diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)
        f.write("\n")

    write_prior_mesh_and_manifest(
        args.output_dir,
        args.case_name,
        args.frame_idx,
        mesh_path,
        fitted_vertices,
        dense_faces,
        vertex_colors,
        observed,
        args.views,
        args.mask_dilate,
        blend_original,
        view_reports,
        "dense_dataset_mesh_matcha_prior",
        (
            "Dataset/PhysTwin geometry deformed to the init frame, Loop-subdivided, "
            "conservatively fit to visible tracked object points, and recolored from "
            "object-only multi-view images."
        ),
        extra_manifest=diagnostics,
    )


if __name__ == "__main__":
    main()
