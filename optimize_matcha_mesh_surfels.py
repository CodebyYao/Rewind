import json
import math
import os
import pickle
import sys
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MATCHA_2DGS = os.path.join(REPO_DIR, "MAtCha", "2d-gaussian-splatting")
if MATCHA_2DGS not in sys.path:
    sys.path.insert(0, MATCHA_2DGS)

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from mesh_render_utils import ensure_dir, load_cameras
from render_matcha_mesh_surfels import load_pickle, make_camera, surfels_from_vertices


def parse_args():
    parser = ArgumentParser(description="Optimize mesh-attached MAtCha surfel appearance at the init frame.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--binding_path", type=str, required=True)
    parser.add_argument("--surfel_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--views", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr_color", type=float, default=0.04)
    parser.add_argument("--lr_opacity", type=float, default=0.02)
    parser.add_argument("--lr_scale", type=float, default=0.01)
    parser.add_argument("--optimize_opacity", action="store_true")
    parser.add_argument("--optimize_scale", action="store_true")
    parser.add_argument(
        "--smooth_normals",
        action="store_true",
        help="Use interpolated vertex normals for surfel orientation during optimization.",
    )
    parser.add_argument("--mask_dilate", type=int, default=3)
    parser.add_argument("--lambda_mask", type=float, default=0.2)
    parser.add_argument("--lambda_bg", type=float, default=0.02)
    parser.add_argument("--lambda_color_reg", type=float, default=0.01)
    parser.add_argument("--lambda_scale_reg", type=float, default=0.01)
    parser.add_argument("--log_every", type=int, default=50)
    return parser.parse_args()


def inverse_sigmoid(x, eps=1e-6):
    x = torch.clamp(x, eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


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
        raise ValueError(f"Expected one object mask for view {view_idx}, got {object_indices}")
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
    return torch.from_numpy(mask.astype(np.float32))[None].cuda(), mask_path


def render_surfels(camera, means, means2d, colors, opacities, scales, quats, width, height):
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
    rendered, radii, allmap = rasterizer(
        means3D=means,
        means2D=means2d,
        shs=None,
        colors_precomp=colors,
        opacities=opacities,
        scales=scales,
        rotations=quats,
        cov3D_precomp=None,
    )
    return rendered.clamp(0.0, 1.0), allmap[1:2].clamp(0.0, 1.0)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Surfel optimization requires CUDA.")

    binding = load_pickle(args.binding_path)
    surfels = load_pickle(args.surfel_path)
    case_dir = os.path.join(args.base_path, args.case_name)
    _, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)

    vertices = torch.as_tensor(binding["vertices_init"], dtype=torch.float32, device="cuda")
    faces = torch.as_tensor(binding["faces"], dtype=torch.long, device="cuda")
    face_indices = torch.as_tensor(surfels["face_indices"], dtype=torch.long, device="cuda")
    barycentric_coords = torch.as_tensor(surfels["barycentric_coords"], dtype=torch.float32, device="cuda")
    means, base_scales, quats = surfels_from_vertices(
        vertices,
        faces,
        face_indices,
        barycentric_coords,
        float(surfels["normalized_scale"]),
        smooth_normals=args.smooth_normals,
    )
    means = means.detach()
    base_scales = base_scales.detach()
    quats = quats.detach()
    means2d = torch.zeros((len(means), 3), dtype=torch.float32, device="cuda")

    init_colors = torch.as_tensor(surfels["colors"], dtype=torch.float32, device="cuda").clamp(1e-4, 1 - 1e-4)
    color_logits = torch.nn.Parameter(inverse_sigmoid(init_colors))
    opacity_init = surfels.get("opacities", None)
    if opacity_init is None:
        opacity_init = np.full((len(init_colors), 1), float(surfels["opacity"]), dtype=np.float32)
    opacity_logits = torch.nn.Parameter(
        inverse_sigmoid(torch.as_tensor(opacity_init, dtype=torch.float32, device="cuda")),
        requires_grad=bool(args.optimize_opacity),
    )
    log_scale_multiplier = torch.nn.Parameter(
        torch.zeros((len(init_colors), 1), dtype=torch.float32, device="cuda"),
        requires_grad=bool(args.optimize_scale),
    )

    cameras = []
    gt_images = []
    masks = []
    mask_paths = []
    for view_idx in args.views:
        image_path = os.path.join(case_dir, "color", str(view_idx), f"{args.frame_idx}.png")
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(image_path)
        cameras.append(make_camera(w2cs[view_idx], intrinsics[view_idx], width, height, image_bgr))
        gt_images.append(torch.from_numpy(image_bgr[..., ::-1].copy()).float().permute(2, 0, 1).cuda() / 255.0)
        mask, mask_path = load_object_mask(case_dir, view_idx, args.frame_idx, width, height, args.mask_dilate)
        masks.append(mask)
        mask_paths.append(mask_path)

    param_groups = [{"params": [color_logits], "lr": args.lr_color}]
    if args.optimize_opacity:
        param_groups.append({"params": [opacity_logits], "lr": args.lr_opacity})
    if args.optimize_scale:
        param_groups.append({"params": [log_scale_multiplier], "lr": args.lr_scale})
    optimizer = torch.optim.Adam(param_groups)
    history = []
    pbar = tqdm(range(1, args.iterations + 1), desc="Optimize MAtCha surfels")
    for iteration in pbar:
        view_i = (iteration - 1) % len(cameras)
        colors = torch.sigmoid(color_logits)
        opacities = torch.sigmoid(opacity_logits)
        scale_mult = torch.exp(log_scale_multiplier).clamp(0.25, 4.0)
        rendered, alpha = render_surfels(
            cameras[view_i],
            means,
            means2d,
            colors,
            opacities,
            base_scales * scale_mult,
            quats,
            width,
            height,
        )
        mask = masks[view_i]
        gt = gt_images[view_i]
        fg_denom = mask.sum().clamp_min(1.0)
        bg = 1.0 - mask
        rgb_loss = ((rendered - gt).abs() * mask).sum() / (3.0 * fg_denom)
        mask_loss = (alpha - mask).abs().mean()
        bg_loss = (alpha * bg).mean()
        color_reg = (colors - init_colors).abs().mean()
        scale_reg = log_scale_multiplier.square().mean()
        loss = (
            rgb_loss
            + args.lambda_mask * mask_loss
            + args.lambda_bg * bg_loss
            + args.lambda_color_reg * color_reg
            + args.lambda_scale_reg * scale_reg
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if iteration % args.log_every == 0 or iteration == 1:
            record = {
                "iteration": int(iteration),
                "loss": float(loss.detach().cpu()),
                "rgb_loss": float(rgb_loss.detach().cpu()),
                "mask_loss": float(mask_loss.detach().cpu()),
                "bg_loss": float(bg_loss.detach().cpu()),
            }
            history.append(record)
            pbar.set_postfix({k: f"{v:.4f}" for k, v in record.items() if k != "iteration"})

    optimized = dict(surfels)
    optimized["colors"] = torch.sigmoid(color_logits).detach().cpu().numpy().astype(np.float32)
    optimized["opacities"] = torch.sigmoid(opacity_logits).detach().cpu().numpy().astype(np.float32)
    optimized["scale_multipliers"] = torch.exp(log_scale_multiplier).clamp(0.25, 4.0).detach().cpu().numpy().astype(np.float32)
    optimized["optimization"] = {
        "frame_idx": int(args.frame_idx),
        "views": [int(v) for v in args.views],
        "iterations": int(args.iterations),
        "optimize_opacity": bool(args.optimize_opacity),
        "optimize_scale": bool(args.optimize_scale),
        "smooth_normals": bool(args.smooth_normals),
        "lr_color": float(args.lr_color),
        "lr_opacity": float(args.lr_opacity),
        "lr_scale": float(args.lr_scale),
        "mask_dilate": int(args.mask_dilate),
        "mask_paths": mask_paths,
        "history": history,
    }

    ensure_dir(os.path.dirname(args.output_path))
    with open(args.output_path, "wb") as f:
        pickle.dump(optimized, f)
    with open(os.path.splitext(args.output_path)[0] + ".json", "w") as f:
        json.dump(
            {k: v for k, v in optimized.items() if k not in {"face_indices", "barycentric_coords", "colors", "opacities", "scale_multipliers"}},
            f,
            indent=2,
        )
        f.write("\n")
    print(args.output_path)


if __name__ == "__main__":
    main()
