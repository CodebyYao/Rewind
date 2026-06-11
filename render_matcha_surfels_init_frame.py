import json
import math
import os
import pickle
import sys
from argparse import ArgumentParser

import cv2
import numpy as np
import torch

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MATCHA_2DGS = os.path.join(REPO_DIR, "MAtCha", "2d-gaussian-splatting")
if MATCHA_2DGS not in sys.path:
    sys.path.insert(0, MATCHA_2DGS)

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from mesh_render_utils import (
    draw_points_overlay,
    ensure_dir,
    load_cameras,
    render_vertex_color_mesh,
)
from render_matcha_mesh_surfels import load_pickle, make_camera, surfels_from_vertices


def parse_args():
    parser = ArgumentParser(description="Render a static init-frame sanity image for mesh-attached MAtCha surfels.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--binding_path", type=str, required=True)
    parser.add_argument("--surfel_path", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--output_image", type=str, required=True)
    parser.add_argument("--debug_image", type=str, required=True)
    parser.add_argument("--mask_image", type=str, required=True)
    parser.add_argument("--view_idx", type=int, default=0)
    parser.add_argument("--alpha_threshold", type=float, default=0.05)
    parser.add_argument("--hybrid_mesh_base", action="store_true")
    parser.add_argument("--clip_to_mesh_mask", action="store_true")
    parser.add_argument("--hybrid_strength", type=float, default=0.65)
    parser.add_argument("--hybrid_erode", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("MAtCha surfel init-frame rendering requires CUDA.")

    binding = load_pickle(args.binding_path)
    surfels = load_pickle(args.surfel_path)
    _, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)
    intrinsic = intrinsics[args.view_idx]
    w2c = w2cs[args.view_idx]

    frame_path = os.path.join(args.base_path, args.case_name, "color", str(args.view_idx), f"{args.frame_idx}.png")
    bg = cv2.imread(frame_path)
    if bg is None:
        raise FileNotFoundError(frame_path)

    mesh_vertices_np = np.asarray(binding["vertices_init"], dtype=np.float32)
    faces_np = np.asarray(binding["faces"], dtype=np.int64)
    vertex_colors_np = np.asarray(binding["vertex_colors"], dtype=np.float32)

    if args.hybrid_mesh_base or args.clip_to_mesh_mask:
        mesh_base_bgr, mesh_mask = render_vertex_color_mesh(
            mesh_vertices_np,
            faces_np,
            vertex_colors_np,
            bg if args.hybrid_mesh_base else np.zeros_like(bg),
            intrinsic,
            w2c,
            width,
            height,
        )
        base_bgr = mesh_base_bgr if args.hybrid_mesh_base else bg
        clip_mask = mesh_mask
        if args.hybrid_erode > 0:
            kernel = np.ones((2 * int(args.hybrid_erode) + 1, 2 * int(args.hybrid_erode) + 1), dtype=np.uint8)
            clip_mask = cv2.erode(clip_mask, kernel, iterations=1)
    else:
        base_bgr = bg
        mesh_mask = None
        clip_mask = None

    faces = torch.as_tensor(faces_np, dtype=torch.long, device="cuda")
    face_indices = torch.as_tensor(surfels["face_indices"], dtype=torch.long, device="cuda")
    barycentric_coords = torch.as_tensor(surfels["barycentric_coords"], dtype=torch.float32, device="cuda")
    colors = torch.as_tensor(surfels["colors"], dtype=torch.float32, device="cuda")
    if "opacities" in surfels:
        opacities = torch.as_tensor(surfels["opacities"], dtype=torch.float32, device="cuda")
        if opacities.ndim == 1:
            opacities = opacities[:, None]
    else:
        opacities = torch.full((len(colors), 1), float(surfels["opacity"]), dtype=torch.float32, device="cuda")
    scale_multipliers = None
    if "scale_multipliers" in surfels:
        scale_multipliers = torch.as_tensor(surfels["scale_multipliers"], dtype=torch.float32, device="cuda")
        if scale_multipliers.ndim == 1:
            scale_multipliers = scale_multipliers[:, None]

    camera = make_camera(w2c, intrinsic, width, height, bg)
    vertices = torch.as_tensor(mesh_vertices_np, dtype=torch.float32, device="cuda")
    means, scales, quats = surfels_from_vertices(
        vertices,
        faces,
        face_indices,
        barycentric_coords,
        float(surfels["normalized_scale"]),
    )
    if scale_multipliers is not None:
        scales = scales * scale_multipliers
    means2d = torch.zeros((len(colors), 3), dtype=torch.float32, device="cuda")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(height),
        image_width=int(width),
        tanfovx=math.tan(camera.FoVx * 0.5),
        tanfovy=math.tan(camera.FoVy * 0.5),
        bg=torch.zeros(3, dtype=torch.float32, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=0,
        campos=camera.camera_center,
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    rendered, _, allmap = rasterizer(
        means3D=means,
        means2D=means2d,
        shs=None,
        colors_precomp=colors,
        opacities=opacities,
        scales=scales,
        rotations=quats,
        cov3D_precomp=None,
    )
    alpha = allmap[1:2].clamp(0.0, 1.0)
    base_rgb = torch.from_numpy(base_bgr[..., ::-1].copy()).float().permute(2, 0, 1).cuda() / 255.0
    if clip_mask is not None:
        clip = torch.from_numpy((clip_mask > 0).astype(np.float32))[None].cuda()
        rendered = rendered * clip
        alpha = alpha * clip
    if args.hybrid_mesh_base:
        strength = float(np.clip(args.hybrid_strength, 0.0, 1.0))
        rgb = strength * rendered.clamp(0.0, 1.0) + (1.0 - strength * alpha) * base_rgb
    else:
        rgb = rendered.clamp(0.0, 1.0) + (1.0 - alpha) * base_rgb

    out = (rgb.permute(1, 2, 0).detach().cpu().numpy()[..., ::-1] * 255.0).clip(0, 255).astype(np.uint8)
    mask = (alpha[0].detach().cpu().numpy() > args.alpha_threshold).astype(np.uint8) * 255
    if (args.hybrid_mesh_base or args.clip_to_mesh_mask) and mesh_mask is not None:
        mask = mesh_mask

    debug = draw_points_overlay(
        bg,
        mesh_vertices_np[:: max(1, len(mesh_vertices_np) // 5000)],
        intrinsic,
        w2c,
        width,
        height,
        color=(255, 0, 255),
        radius=1,
    )
    cv2.putText(debug, "init frame sanity: static mesh vertices + MAtCha surfels", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(debug, "init frame sanity: static mesh vertices + MAtCha surfels", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    ensure_dir(os.path.dirname(args.output_image))
    ensure_dir(os.path.dirname(args.debug_image))
    ensure_dir(os.path.dirname(args.mask_image))
    cv2.imwrite(args.output_image, out)
    cv2.imwrite(args.debug_image, debug)
    cv2.imwrite(args.mask_image, mask)
    with open(os.path.splitext(args.output_image)[0] + "_manifest.json", "w") as f:
        json.dump(
            {
                "case_name": args.case_name,
                "frame_idx": int(args.frame_idx),
                "view_idx": int(args.view_idx),
                "binding_path": args.binding_path,
                "surfel_path": args.surfel_path,
                "output_image": args.output_image,
                "debug_image": args.debug_image,
                "mask_image": args.mask_image,
                "hybrid_mesh_base": bool(args.hybrid_mesh_base),
                "clip_to_mesh_mask": bool(args.clip_to_mesh_mask),
                "hybrid_strength": float(args.hybrid_strength),
                "hybrid_erode": int(args.hybrid_erode),
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(args.output_image)


if __name__ == "__main__":
    main()
