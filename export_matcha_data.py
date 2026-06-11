import json
import os
import pickle
import shutil
import struct
from argparse import ArgumentParser

import cv2
import numpy as np

from mesh_render_utils import (
    draw_points_overlay,
    ensure_dir,
    get_zero_safe_object_points,
    load_cameras,
    load_final_data,
)


def rotmat_to_qvec(R):
    K = np.array(
        [
            [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
            [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
            [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
            [R[1, 2] - R[2, 1], R[2, 0] - R[0, 2], R[0, 1] - R[1, 0], R.trace()],
        ],
        dtype=np.float64,
    )
    K /= 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def write_next_bytes(fid, data, fmt):
    if isinstance(data, (list, tuple, np.ndarray)):
        fid.write(struct.pack("<" + fmt, *data))
    else:
        fid.write(struct.pack("<" + fmt, data))


def write_colmap_binary(cameras, images, sparse_dir):
    with open(os.path.join(sparse_dir, "cameras.bin"), "wb") as fid:
        write_next_bytes(fid, len(cameras), "Q")
        for camera in cameras:
            camera_id, width, height, params = camera
            write_next_bytes(fid, [camera_id, 1, width, height], "iiQQ")
            for param in params:
                write_next_bytes(fid, float(param), "d")

    with open(os.path.join(sparse_dir, "images.bin"), "wb") as fid:
        write_next_bytes(fid, len(images), "Q")
        for image in images:
            image_id, qvec, tvec, camera_id, image_name = image
            write_next_bytes(fid, int(image_id), "i")
            write_next_bytes(fid, qvec, "dddd")
            write_next_bytes(fid, tvec, "ddd")
            write_next_bytes(fid, int(camera_id), "i")
            for char in image_name:
                write_next_bytes(fid, char.encode("utf-8"), "c")
            write_next_bytes(fid, b"\x00", "c")
            write_next_bytes(fid, 0, "Q")

    with open(os.path.join(sparse_dir, "points3D.bin"), "wb") as fid:
        write_next_bytes(fid, 0, "Q")


def parse_args():
    parser = ArgumentParser(description="Export a PhysTwin frame as a posed COLMAP dataset for MAtCha.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--frame_idx", type=int, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--views", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--copy_masks", action="store_true")
    parser.add_argument(
        "--object_only",
        action="store_true",
        help="Mask each exported RGB image to the object instance before running MAtCha.",
    )
    parser.add_argument(
        "--mask_dilate",
        type=int,
        default=3,
        help="Dilation radius in pixels for object-only masks.",
    )
    parser.add_argument(
        "--mask_background",
        type=int,
        nargs=3,
        default=[255, 255, 255],
        metavar=("B", "G", "R"),
        help="BGR background color used outside object-only masks.",
    )
    parser.add_argument(
        "--crop_to_mask",
        action="store_true",
        help="Crop exported images to the object mask bbox and adjust camera intrinsics.",
    )
    parser.add_argument(
        "--crop_padding",
        type=int,
        default=32,
        help="Pixel padding around the object bbox when --crop_to_mask is enabled.",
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
            f"Expected exactly one object mask for view {view_idx}, got {object_indices} "
            f"from {info_path}"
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
        kernel_size = 2 * int(dilate_radius) + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0
    return mask, mask_path


def apply_object_mask(image, mask, background_bgr):
    bg = np.zeros_like(image)
    bg[:, :] = np.asarray(background_bgr, dtype=np.uint8)
    return np.where(mask[..., None], image, bg)


def crop_bbox_from_mask(mask, padding):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Cannot crop an empty object mask.")
    height, width = mask.shape[:2]
    x0 = max(int(xs.min()) - int(padding), 0)
    x1 = min(int(xs.max()) + int(padding) + 1, width)
    y0 = max(int(ys.min()) - int(padding), 0)
    y1 = min(int(ys.max()) + int(padding) + 1, height)
    return x0, y0, x1, y1


def main():
    args = parse_args()
    case_dir = os.path.join(args.base_path, args.case_name)
    image_dir = os.path.join(args.output_path, "images")
    mask_dir = os.path.join(args.output_path, "masks")
    sparse_dir = os.path.join(args.output_path, "sparse", "0")
    overlay_dir = os.path.join(args.output_path, "debug_overlays")
    ensure_dir(image_dir)
    ensure_dir(mask_dir)
    ensure_dir(sparse_dir)
    ensure_dir(overlay_dir)

    final_data = load_final_data(args.base_path, args.case_name)
    object_points = get_zero_safe_object_points(final_data, args.frame_idx)
    c2ws, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)

    cameras_lines = []
    images_lines = []
    cameras_binary = []
    images_binary = []
    manifest = {
        "case_name": args.case_name,
        "frame_idx": int(args.frame_idx),
        "views": args.views,
        "object_only": bool(args.object_only),
        "mask_dilate": int(args.mask_dilate),
        "mask_background_bgr": [int(x) for x in args.mask_background],
        "crop_to_mask": bool(args.crop_to_mask),
        "crop_padding": int(args.crop_padding),
        "images": [],
        "camera_convention": "COLMAP world-to-camera exported from PhysTwin calibrate.pkl inverse(c2w)",
    }

    crop_plans = {}
    if args.object_only and args.crop_to_mask:
        max_crop_width = 0
        max_crop_height = 0
        for view_idx in args.views:
            mask, mask_path = load_object_mask(
                case_dir,
                view_idx,
                args.frame_idx,
                width,
                height,
                args.mask_dilate,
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
        manifest["common_crop_size_wh"] = [int(max_crop_width), int(max_crop_height)]

    for out_idx, view_idx in enumerate(args.views, start=1):
        src = os.path.join(case_dir, "color", str(view_idx), f"{args.frame_idx}.png")
        image_name = f"{view_idx:03d}.png"
        dst = os.path.join(image_dir, image_name)
        image = cv2.imread(src)
        if image is None:
            raise FileNotFoundError(src)
        mask_path = None
        crop_bbox = None
        export_width = width
        export_height = height
        K = intrinsics[view_idx].copy()
        if args.object_only:
            if view_idx in crop_plans:
                plan = crop_plans[view_idx]
                mask = plan["mask"]
                mask_path = plan["mask_path"]
            else:
                mask, mask_path = load_object_mask(
                    case_dir,
                    view_idx,
                    args.frame_idx,
                    width,
                    height,
                    args.mask_dilate,
                )
            image = apply_object_mask(image, mask, args.mask_background)
            if args.crop_to_mask:
                if view_idx in crop_plans:
                    x0, y0, x1, y1 = crop_plans[view_idx]["bbox"]
                    target_width, target_height = manifest["common_crop_size_wh"]
                else:
                    x0, y0, x1, y1 = crop_bbox_from_mask(mask, args.crop_padding)
                    target_width = x1 - x0
                    target_height = y1 - y0
                crop_bbox = [int(x0), int(y0), int(x1), int(y1)]
                image = image[y0:y1, x0:x1]
                mask = mask[y0:y1, x0:x1]
                crop_height, crop_width = image.shape[:2]
                pad_x = (int(target_width) - crop_width) // 2
                pad_y = (int(target_height) - crop_height) // 2
                padded_image = np.zeros((int(target_height), int(target_width), 3), dtype=np.uint8)
                padded_image[:, :] = np.asarray(args.mask_background, dtype=np.uint8)
                padded_mask = np.zeros((int(target_height), int(target_width)), dtype=bool)
                padded_image[pad_y : pad_y + crop_height, pad_x : pad_x + crop_width] = image
                padded_mask[pad_y : pad_y + crop_height, pad_x : pad_x + crop_width] = mask
                image = padded_image
                mask = padded_mask
                K[0, 2] = K[0, 2] - x0 + pad_x
                K[1, 2] = K[1, 2] - y0 + pad_y
                export_height, export_width = image.shape[:2]
            cv2.imwrite(os.path.join(mask_dir, image_name), (mask.astype(np.uint8) * 255))
            preview = image.copy()
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(preview, contours, -1, (0, 255, 255), 1)
            cv2.imwrite(os.path.join(overlay_dir, f"{view_idx:03d}_masked.png"), preview)
        cv2.imwrite(dst, image)

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        cameras_lines.append(
            f"{out_idx} PINHOLE {export_width} {export_height} {fx:.12g} {fy:.12g} {cx:.12g} {cy:.12g}\n"
        )
        cameras_binary.append(
            (out_idx, export_width, export_height, np.array([fx, fy, cx, cy], dtype=np.float64))
        )

        w2c = w2cs[view_idx]
        R = w2c[:3, :3]
        T = w2c[:3, 3]
        qvec = rotmat_to_qvec(R)
        images_lines.append(
            f"{out_idx} "
            f"{qvec[0]:.12g} {qvec[1]:.12g} {qvec[2]:.12g} {qvec[3]:.12g} "
            f"{T[0]:.12g} {T[1]:.12g} {T[2]:.12g} "
            f"{out_idx} {image_name}\n\n"
        )
        images_binary.append((out_idx, qvec.astype(np.float64), T.astype(np.float64), out_idx, image_name))

        overlay = draw_points_overlay(
            image,
            object_points,
            K,
            w2c,
            export_width,
            export_height,
            color=(0, 255, 0),
            radius=1,
        )
        cv2.imwrite(os.path.join(overlay_dir, image_name), overlay)
        manifest["images"].append(
            {
                "view_idx": int(view_idx),
                "image_name": image_name,
                "source_path": src,
                "mask_path": mask_path,
                "crop_bbox_xyxy": crop_bbox,
                "overlay_path": os.path.join(overlay_dir, image_name),
            }
        )

    with open(os.path.join(sparse_dir, "cameras.txt"), "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.writelines(cameras_lines)
    with open(os.path.join(sparse_dir, "images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.writelines(images_lines)
    with open(os.path.join(sparse_dir, "points3D.txt"), "w") as f:
        f.write("# Empty sparse point set exported by PhysTwin.\n")
    write_colmap_binary(cameras_binary, images_binary, sparse_dir)
    with open(os.path.join(args.output_path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(args.output_path)


if __name__ == "__main__":
    main()
