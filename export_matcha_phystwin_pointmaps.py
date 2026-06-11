import json
import os
from argparse import ArgumentParser

import cv2
import numpy as np

from export_matcha_data import (
    apply_object_mask,
    crop_bbox_from_mask,
    load_object_mask,
    rotmat_to_qvec,
    write_colmap_binary,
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
        description="Export PhysTwin RGB, masks, cameras, and depth-derived pointmaps in MAtCha mast3r_sfm format."
    )
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--views", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--mask_dilate", type=int, default=3)
    parser.add_argument("--mask_background", type=int, nargs=3, default=[0, 0, 0], metavar=("B", "G", "R"))
    parser.add_argument("--crop_to_mask", action="store_true")
    parser.add_argument("--crop_padding", type=int, default=48)
    parser.add_argument("--depth_scale", type=float, default=0.001)
    parser.add_argument("--confidence_value", type=float, default=10.0)
    parser.add_argument(
        "--object_bbox_margin",
        type=float,
        default=0.05,
        help="World-space margin around tracked object bbox. Negative disables bbox filtering.",
    )
    parser.add_argument("--max_ply_points", type=int, default=200000)
    return parser.parse_args()


def backproject_depth_to_world(depth_raw, intrinsic, c2w, depth_scale):
    height, width = depth_raw.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    z = depth_raw.astype(np.float32) * float(depth_scale)
    x = (xx.astype(np.float32) - intrinsic[0, 2]) * z / intrinsic[0, 0]
    y = (yy.astype(np.float32) - intrinsic[1, 2]) * z / intrinsic[1, 1]
    cam = np.stack([x, y, z], axis=-1)
    world = cam @ c2w[:3, :3].T + c2w[:3, 3]
    return world.astype(np.float32), z > 1e-8


def write_points_ply(path, points, colors, max_points):
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors = colors[valid]
    if len(points) > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(points), size=max_points, replace=False)
        points = points[idx]
        colors = colors[idx]
    colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors_u8):
            f.write(f"{p[0]:.8g} {p[1]:.8g} {p[2]:.8g} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def sample_points(points, colors, max_points):
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors = colors[valid]
    if len(points) > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(points), size=max_points, replace=False)
        points = points[idx]
        colors = colors[idx]
    return points, colors


def write_colmap_points3d(points, colors, sparse_dir):
    colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    bin_path = os.path.join(sparse_dir, "points3D.bin")
    txt_path = os.path.join(sparse_dir, "points3D.txt")
    ply_cache_path = os.path.join(sparse_dir, "points3D.ply")
    if os.path.exists(ply_cache_path):
        os.remove(ply_cache_path)
    with open(bin_path, "wb") as fid:
        fid.write(np.uint64(len(points)).tobytes())
        for point_id, (point, color) in enumerate(zip(points, colors_u8), start=1):
            fid.write(np.uint64(point_id).tobytes())
            fid.write(np.asarray(point, dtype="<f8").tobytes())
            fid.write(np.asarray(color, dtype=np.uint8).tobytes())
            fid.write(np.float64(0.0).tobytes())
            fid.write(np.uint64(0).tobytes())
    with open(txt_path, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        for point_id, (point, color) in enumerate(zip(points, colors_u8), start=1):
            f.write(
                f"{point_id} {point[0]:.12g} {point[1]:.12g} {point[2]:.12g} "
                f"{int(color[0])} {int(color[1])} {int(color[2])} 0\n"
            )


def main():
    args = parse_args()
    case_dir = os.path.join(args.base_path, args.case_name)
    image_dir = os.path.join(args.output_path, "images")
    pointmap_dir = os.path.join(args.output_path, "pointmaps")
    sparse_dir = os.path.join(args.output_path, "sparse", "0")
    overlay_dir = os.path.join(args.output_path, "debug_overlays")
    mask_dir = os.path.join(args.output_path, "masks")
    for path in [image_dir, pointmap_dir, sparse_dir, overlay_dir, mask_dir]:
        ensure_dir(path)

    final_data = load_final_data(args.base_path, args.case_name)
    object_points = get_zero_safe_object_points(final_data, args.frame_idx)
    if args.object_bbox_margin >= 0:
        obj_min = object_points.min(axis=0) - float(args.object_bbox_margin)
        obj_max = object_points.max(axis=0) + float(args.object_bbox_margin)
    else:
        obj_min = None
        obj_max = None
    c2ws, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)

    crop_plans = {}
    if args.crop_to_mask:
        max_crop_width = 0
        max_crop_height = 0
        for view_idx in args.views:
            mask, mask_path = load_object_mask(
                case_dir, view_idx, args.frame_idx, width, height, args.mask_dilate
            )
            x0, y0, x1, y1 = crop_bbox_from_mask(mask, args.crop_padding)
            crop_width = x1 - x0
            crop_height = y1 - y0
            max_crop_width = max(max_crop_width, crop_width)
            max_crop_height = max(max_crop_height, crop_height)
            crop_plans[view_idx] = {
                "mask": mask,
                "mask_path": mask_path,
                "bbox": (x0, y0, x1, y1),
                "crop_width": crop_width,
                "crop_height": crop_height,
            }
        common_size = (int(max_crop_width), int(max_crop_height))
    else:
        common_size = (int(width), int(height))

    cameras_json = {"filepaths": [], "focals": [], "cams2world": []}
    cameras_lines = []
    images_lines = []
    cameras_binary = []
    images_binary = []
    all_points = []
    all_colors = []
    manifest = {
        "case_name": args.case_name,
        "frame_idx": int(args.frame_idx),
        "views": [int(v) for v in args.views],
        "depth_scale": float(args.depth_scale),
        "mask_background_bgr": [int(v) for v in args.mask_background],
        "crop_to_mask": bool(args.crop_to_mask),
        "crop_padding": int(args.crop_padding),
        "common_crop_size_wh": [int(common_size[0]), int(common_size[1])],
        "pointmaps": [],
    }

    for out_idx, view_idx in enumerate(args.views, start=1):
        image_name = f"{view_idx:03d}.png"
        src_image = os.path.join(case_dir, "color", str(view_idx), f"{args.frame_idx}.png")
        src_depth = os.path.join(case_dir, "depth", str(view_idx), f"{args.frame_idx}.npy")
        image_bgr = cv2.imread(src_image)
        if image_bgr is None:
            raise FileNotFoundError(src_image)
        depth = np.load(src_depth)
        if depth.shape[:2] != image_bgr.shape[:2]:
            depth = cv2.resize(depth, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

        mask, mask_path = load_object_mask(case_dir, view_idx, args.frame_idx, width, height, args.mask_dilate)
        K = intrinsics[view_idx].copy()
        image_bgr = apply_object_mask(image_bgr, mask, args.mask_background)

        crop_bbox = None
        pad_x = 0
        pad_y = 0
        if args.crop_to_mask:
            x0, y0, x1, y1 = crop_plans[view_idx]["bbox"]
            target_width, target_height = common_size
            crop_bbox = [int(x0), int(y0), int(x1), int(y1)]
            image_bgr = image_bgr[y0:y1, x0:x1]
            depth = depth[y0:y1, x0:x1]
            mask = mask[y0:y1, x0:x1]
            crop_height, crop_width = image_bgr.shape[:2]
            pad_x = (target_width - crop_width) // 2
            pad_y = (target_height - crop_height) // 2

            padded_image = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            padded_image[:, :] = np.asarray(args.mask_background, dtype=np.uint8)
            padded_depth = np.zeros((target_height, target_width), dtype=depth.dtype)
            padded_mask = np.zeros((target_height, target_width), dtype=bool)
            padded_image[pad_y : pad_y + crop_height, pad_x : pad_x + crop_width] = image_bgr
            padded_depth[pad_y : pad_y + crop_height, pad_x : pad_x + crop_width] = depth
            padded_mask[pad_y : pad_y + crop_height, pad_x : pad_x + crop_width] = mask
            image_bgr = padded_image
            depth = padded_depth
            mask = padded_mask
            K[0, 2] = K[0, 2] - x0 + pad_x
            K[1, 2] = K[1, 2] - y0 + pad_y

        export_height, export_width = image_bgr.shape[:2]
        world_points, valid_depth = backproject_depth_to_world(depth, K, c2ws[view_idx], args.depth_scale)
        valid = mask & valid_depth
        if obj_min is not None:
            in_object_bbox = ((world_points >= obj_min) & (world_points <= obj_max)).all(axis=-1)
            valid &= in_object_bbox
        conf = np.zeros((export_height, export_width), dtype=np.float32)
        conf[valid] = float(args.confidence_value)
        pointmap_points = np.zeros((export_height, export_width, 3), dtype=np.float32)
        pointmap_points[valid] = world_points[valid]

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        pointmap_json = {
            "rgb": image_rgb.tolist(),
            "points": pointmap_points.reshape(-1, 3).tolist(),
            "confs": conf.tolist(),
        }
        with open(os.path.join(pointmap_dir, f"{view_idx:03d}.json"), "w") as f:
            json.dump(pointmap_json, f)

        cv2.imwrite(os.path.join(image_dir, image_name), image_bgr)
        cv2.imwrite(os.path.join(mask_dir, image_name), (mask.astype(np.uint8) * 255))
        depth_vis = np.zeros_like(image_bgr)
        if valid.any():
            z_valid = depth.astype(np.float32) * args.depth_scale
            z_min, z_max = np.percentile(z_valid[valid], [2, 98])
            norm = np.clip((z_valid - z_min) / max(z_max - z_min, 1e-6), 0, 1)
            depth_vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            depth_vis[~valid] = np.asarray(args.mask_background, dtype=np.uint8)
        cv2.imwrite(os.path.join(overlay_dir, f"{view_idx:03d}_depth.png"), depth_vis)
        overlay = draw_points_overlay(
            image_bgr, object_points, K, w2cs[view_idx], export_width, export_height, color=(0, 255, 0), radius=1
        )
        cv2.imwrite(os.path.join(overlay_dir, image_name), overlay)

        focal = [float(K[0, 0]), float(K[1, 1])]
        image_path = os.path.abspath(os.path.join(image_dir, image_name))
        cameras_json["filepaths"].append(image_path)
        cameras_json["focals"].append(focal)
        cameras_json["cams2world"].append(c2ws[view_idx].tolist())

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        cameras_lines.append(
            f"{out_idx} PINHOLE {export_width} {export_height} {fx:.12g} {fy:.12g} {cx:.12g} {cy:.12g}\n"
        )
        cameras_binary.append(
            (out_idx, export_width, export_height, np.array([fx, fy, cx, cy], dtype=np.float64))
        )
        w2c = w2cs[view_idx]
        qvec = rotmat_to_qvec(w2c[:3, :3])
        tvec = w2c[:3, 3]
        images_lines.append(
            f"{out_idx} "
            f"{qvec[0]:.12g} {qvec[1]:.12g} {qvec[2]:.12g} {qvec[3]:.12g} "
            f"{tvec[0]:.12g} {tvec[1]:.12g} {tvec[2]:.12g} "
            f"{out_idx} {image_name}\n\n"
        )
        images_binary.append((out_idx, qvec.astype(np.float64), tvec.astype(np.float64), out_idx, image_name))

        all_points.append(pointmap_points[valid])
        all_colors.append(image_rgb[valid])
        manifest["pointmaps"].append(
            {
                "view_idx": int(view_idx),
                "image_name": image_name,
                "mask_path": mask_path,
                "crop_bbox_xyxy": crop_bbox,
                "valid_point_count": int(valid.sum()),
                "object_bbox_margin": float(args.object_bbox_margin),
            }
        )

    with open(os.path.join(args.output_path, "cameras.json"), "w") as f:
        json.dump(cameras_json, f, indent=2)
        f.write("\n")
    with open(os.path.join(sparse_dir, "cameras.txt"), "w") as f:
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.writelines(cameras_lines)
    with open(os.path.join(sparse_dir, "images.txt"), "w") as f:
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.writelines(images_lines)
    write_colmap_binary(cameras_binary, images_binary, sparse_dir)

    if all_points:
        sparse_points, sparse_colors = sample_points(
            np.concatenate(all_points, axis=0),
            np.concatenate(all_colors, axis=0),
            args.max_ply_points,
        )
        write_points_ply(os.path.join(args.output_path, "points.ply"), sparse_points, sparse_colors, args.max_ply_points)
        write_colmap_points3d(sparse_points, sparse_colors, sparse_dir)
    with open(os.path.join(args.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(args.output_path)


if __name__ == "__main__":
    main()
