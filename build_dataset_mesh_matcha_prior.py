import json
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import trimesh

from mesh_render_utils import (
    deform_points_from_frame0,
    draw_points_overlay,
    ensure_dir,
    load_cameras,
    load_final_data,
    load_mesh,
    mesh_vertex_colors,
    project_points,
)


def parse_args():
    parser = ArgumentParser(
        description=(
            "Build a trusted-geometry mesh prior for the MAtCha experiment by recoloring "
            "the dataset mesh from object-only PhysTwin views."
        )
    )
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--views", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--mesh_path", type=str, default=None)
    parser.add_argument("--mask_dilate", type=int, default=3)
    parser.add_argument(
        "--blend_original",
        type=float,
        default=0.25,
        help="Blend weight for the original dataset mesh texture colors.",
    )
    return parser.parse_args()


def find_object_mask_path(case_dir, view_idx, frame_idx):
    info_path = os.path.join(case_dir, "mask", f"mask_info_{view_idx}.json")
    with open(info_path, "r") as f:
        mask_info = json.load(f)
    object_indices = [
        int(key)
        for key, value in mask_info.items()
        if str(value).lower() not in {"hand", "human", "controller"}
    ]
    if len(object_indices) != 1:
        raise ValueError(
            f"Expected exactly one object mask for view {view_idx}, got {object_indices}"
        )
    return os.path.join(case_dir, "mask", str(view_idx), str(object_indices[0]), f"{frame_idx}.png")


def load_object_mask(case_dir, view_idx, frame_idx, width, height, dilate_radius):
    mask_path = find_object_mask_path(case_dir, view_idx, frame_idx)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = mask > 127
    if dilate_radius > 0:
        kernel = np.ones((2 * int(dilate_radius) + 1, 2 * int(dilate_radius) + 1), dtype=np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0
    return mask, mask_path


def bilinear_sample_rgb(image_bgr, pixels):
    h, w = image_bgr.shape[:2]
    x = np.clip(pixels[:, 0], 0, w - 1)
    y = np.clip(pixels[:, 1], 0, h - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]

    image_rgb = image_bgr[..., ::-1].astype(np.float32) / 255.0
    c00 = image_rgb[y0, x0]
    c10 = image_rgb[y0, x1]
    c01 = image_rgb[y1, x0]
    c11 = image_rgb[y1, x1]
    return (
        (1.0 - wx) * (1.0 - wy) * c00
        + wx * (1.0 - wy) * c10
        + (1.0 - wx) * wy * c01
        + wx * wy * c11
    )


def recolor_vertices_from_views(
    case_dir,
    vertices,
    base_colors,
    views,
    frame_idx,
    intrinsics,
    w2cs,
    width,
    height,
    mask_dilate,
    output_dir,
    preview_prefix="projection",
):
    color_sum = np.zeros_like(base_colors, dtype=np.float64)
    color_weight = np.zeros((len(vertices), 1), dtype=np.float64)
    view_reports = []

    for view_idx in views:
        image_path = os.path.join(case_dir, "color", str(view_idx), f"{frame_idx}.png")
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(image_path)
        mask, mask_path = load_object_mask(
            case_dir, view_idx, frame_idx, width, height, mask_dilate
        )
        pixels, _, valid = project_points(
            vertices,
            intrinsics[view_idx],
            w2cs[view_idx],
            width,
            height,
        )
        px = np.rint(pixels[:, 0]).astype(np.int64)
        py = np.rint(pixels[:, 1]).astype(np.int64)
        in_mask = np.zeros(len(vertices), dtype=bool)
        valid_idx = np.where(valid)[0]
        in_mask[valid_idx] = mask[py[valid_idx], px[valid_idx]]
        selected = valid & in_mask
        if selected.any():
            sampled = bilinear_sample_rgb(image, pixels[selected])
            color_sum[selected] += sampled
            color_weight[selected] += 1.0

        preview = image.copy()
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(preview, contours, -1, (0, 255, 255), 1)
        preview = draw_points_overlay(
            preview,
            vertices[:: max(1, len(vertices) // 5000)],
            intrinsics[view_idx],
            w2cs[view_idx],
            width,
            height,
            color=(255, 0, 255),
            radius=1,
        )
        preview_path = os.path.join(output_dir, f"{preview_prefix}_view{view_idx}.png")
        cv2.imwrite(preview_path, preview)
        view_reports.append(
            {
                "view_idx": int(view_idx),
                "image_path": image_path,
                "mask_path": mask_path,
                "projection_preview": preview_path,
                "colored_vertex_count": int(selected.sum()),
            }
        )

    observed = color_weight[:, 0] > 0
    observed_colors = base_colors.copy()
    observed_colors[observed] = (color_sum[observed] / color_weight[observed]).astype(np.float32)
    return observed_colors, observed, view_reports


def write_prior_mesh_and_manifest(
    output_dir,
    case_name,
    frame_idx,
    mesh_path,
    vertices,
    faces,
    vertex_colors,
    observed,
    views,
    mask_dilate,
    blend_original,
    view_reports,
    mesh_source,
    description,
    extra_manifest=None,
):
    out_mesh_path = os.path.join(output_dir, "dataset_mesh_matcha_prior.ply")
    out_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=(vertex_colors * 255.0).astype(np.uint8),
        process=False,
    )
    out_mesh.export(out_mesh_path)

    manifest = {
        "case_name": case_name,
        "frame_idx": int(frame_idx),
        "mesh_path": out_mesh_path,
        "source_mesh_path": mesh_path,
        "mesh_source": mesh_source,
        "description": description,
        "views": [int(v) for v in views],
        "mask_dilate": int(mask_dilate),
        "blend_original": float(blend_original),
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "colored_vertex_count": int(observed.sum()),
        "uncolored_vertex_count": int((~observed).sum()),
        "colored_vertex_ratio": float(observed.mean()),
        "view_reports": view_reports,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    manifest_path = os.path.join(output_dir, "mesh_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(manifest_path)
    return manifest_path


def build_dataset_mesh_prior(args):
    case_dir = os.path.join(args.base_path, args.case_name)
    mesh_path = args.mesh_path or os.path.join(case_dir, "shape", "matching", "final_mesh.glb")
    ensure_dir(args.output_dir)

    final_data = load_final_data(args.base_path, args.case_name)
    c2ws, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)

    mesh = load_mesh(mesh_path)
    vertices0 = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    base_colors = mesh_vertex_colors(mesh).astype(np.float32)
    vertices = deform_points_from_frame0(vertices0, final_data, args.frame_idx)

    observed_colors, observed, view_reports = recolor_vertices_from_views(
        case_dir,
        vertices,
        base_colors,
        args.views,
        args.frame_idx,
        intrinsics,
        w2cs,
        width,
        height,
        args.mask_dilate,
        args.output_dir,
    )

    blend_original = float(np.clip(args.blend_original, 0.0, 1.0))
    vertex_colors = observed_colors
    if blend_original > 0:
        vertex_colors[observed] = (
            (1.0 - blend_original) * observed_colors[observed]
            + blend_original * base_colors[observed]
        )
    vertex_colors = np.clip(vertex_colors, 0.0, 1.0)

    write_prior_mesh_and_manifest(
        args.output_dir,
        args.case_name,
        args.frame_idx,
        mesh_path,
        vertices,
        faces,
        vertex_colors,
        observed,
        args.views,
        args.mask_dilate,
        blend_original,
        view_reports,
        "dataset_mesh_matcha_prior",
        (
            "Dataset/PhysTwin geometry deformed to the init frame and recolored from "
            "object-only multi-view images. This avoids MAtCha geometry reconstruction."
        ),
    )


def main():
    build_dataset_mesh_prior(parse_args())


if __name__ == "__main__":
    main()
