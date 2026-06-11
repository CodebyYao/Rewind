import argparse
import csv
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import KDTree
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "gaussian_splatting"))

from lpipsPyTorch.modules.lpips import LPIPS
from utils.image_utils import psnr
from utils.loss_utils import ssim


CONTROLLER_NAME = "hand"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate backward.mp4 against source RGB frames."
    )
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--experiments_path", type=str, default="./experiments")
    parser.add_argument(
        "--human_mask_path", type=str, default="./data/different_types_human_mask"
    )
    parser.add_argument("--case_name", type=str, default=None)
    parser.add_argument("--view_idx", type=int, default=0)
    parser.add_argument("--video_name", type=str, default="backward.mp4")
    parser.add_argument("--trajectory_name", type=str, default="backward.pkl")
    parser.add_argument("--mask_dir_name", type=str, default="backward_masks")
    parser.add_argument("--start_frame", type=int, default=None)
    parser.add_argument("--end_frame", type=int, default=0)
    parser.add_argument("--fallback_mask_diff_threshold", type=float, default=15.0)
    parser.add_argument(
        "--output_name",
        type=str,
        default="backward_metrics",
        help="Output basename inside experiments/<case>/inference.",
    )
    parser.add_argument(
        "--skip_lpips",
        action="store_true",
        help="Only compute PSNR/SSIM. Useful for quick CPU-only checks.",
    )
    return parser.parse_args()


def load_cases(base_path, case_filter):
    if case_filter is not None:
        return [case_filter]

    cases = []
    if os.path.exists("data_config.csv"):
        with open("data_config.csv", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                case_name = row[0].strip()
                if case_name and os.path.exists(
                    os.path.join(base_path, case_name, "final_data.pkl")
                ):
                    cases.append(case_name)
    else:
        for case_name in sorted(os.listdir(base_path)):
            if os.path.exists(os.path.join(base_path, case_name, "final_data.pkl")):
                cases.append(case_name)
    return cases


def get_object_mask_id(base_path, case_name, view_idx):
    info_path = os.path.join(base_path, case_name, "mask", f"mask_info_{view_idx}.json")
    with open(info_path, "r") as f:
        info = json.load(f)

    obj_idx = None
    for key, value in info.items():
        if value != CONTROLLER_NAME:
            if obj_idx is not None:
                raise ValueError(f"{case_name}: more than one object mask in {info_path}")
            obj_idx = int(key)
    if obj_idx is None:
        raise ValueError(f"{case_name}: object mask not found in {info_path}")
    return obj_idx


def read_rgb(path):
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32)


def read_mask(path, shape=None):
    mask = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    if shape is not None and mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def img2tensor(img, device):
    img = np.asarray(img, dtype=np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return torch.from_numpy(img).unsqueeze(0).to(device)


def compute_metrics(pred, gt, device, lpips_model):
    pred_tensor = img2tensor(pred, device)
    gt_tensor = img2tensor(gt, device)
    values = {
        "psnr": float(psnr(pred_tensor, gt_tensor).item()),
        "ssim": float(ssim(pred_tensor, gt_tensor).item()),
    }
    if lpips_model is not None:
        values["lpips"] = float(lpips_model(pred_tensor, gt_tensor).item())
    return values


def compute_iou(mask1, mask2):
    mask1 = np.asarray(mask1) > 0
    mask2 = np.asarray(mask2) > 0
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return float(intersection / union) if union > 0 else 1.0


def estimate_render_mask_from_video(pred, gt, threshold):
    # Fallback for old backward videos created before backward_masks were saved.
    diff = np.max(np.abs(pred.astype(np.float32) - gt.astype(np.float32)), axis=2)
    return diff > threshold


def mean_or_none(values):
    return float(np.mean(values)) if len(values) > 0 else None


def format_metric_value(value):
    if isinstance(value, str):
        return value
    if value is None:
        return "None"
    return f"{value:.6f}"


def summarize(frame_metrics, key, skip_lpips):
    summary = {
        "psnr": mean_or_none([m[key]["psnr"] for m in frame_metrics]),
        "ssim": mean_or_none([m[key]["ssim"] for m in frame_metrics]),
    }
    if not skip_lpips:
        summary["lpips"] = mean_or_none([m[key]["lpips"] for m in frame_metrics])
    return summary


def chamfer_single_direction_l1(source_points, target_points):
    if len(source_points) == 0 or len(target_points) == 0:
        return None
    tree = KDTree(target_points)
    distances, _ = tree.query(source_points, p=1)
    return float(np.mean(distances))


def evaluate_backward_chamfer(frame_indices, vertices, final_data, device):
    object_points = final_data["object_points"]
    object_visibilities = final_data["object_visibilities"]
    num_original_points = object_points.shape[1]
    num_surface_points = num_original_points + final_data["surface_points"].shape[0]

    errors = []
    frame_metrics = []
    for frame_idx in sorted(set(frame_indices)):
        if frame_idx <= 0 or frame_idx >= len(vertices) or frame_idx >= len(object_points):
            continue
        visible = object_visibilities[frame_idx]
        gt_points = object_points[frame_idx][visible]
        pred_points = vertices[frame_idx][:num_surface_points]
        error = chamfer_single_direction_l1(gt_points, pred_points)
        if error is None:
            continue
        errors.append(error)
        frame_metrics.append({"frame_idx": int(frame_idx), "chamfer_l1": error})

    return {
        "frame_len": len(errors),
        "chamfer_l1": mean_or_none(errors),
        "frames": frame_metrics,
        "definition": "mean one-way L1 nearest-neighbor distance from visible GT object points to predicted surface nodes",
    }


def evaluate_backward_tracking(frame_indices, vertices, gt_track_3d):
    valid_at_zero = ~np.isnan(gt_track_3d[0]).any(axis=1)
    if valid_at_zero.sum() == 0:
        return {
            "frame_len": 0,
            "track_error": None,
            "frames": [],
            "definition": "mean Euclidean distance between predicted nodes and gt_track_3d points",
        }

    kdtree = KDTree(vertices[0])
    _, idx = kdtree.query(gt_track_3d[0][valid_at_zero])

    errors = []
    frame_metrics = []
    for frame_idx in sorted(set(frame_indices)):
        if frame_idx <= 0 or frame_idx >= len(vertices) or frame_idx >= len(gt_track_3d):
            continue
        valid = ~np.isnan(gt_track_3d[frame_idx][valid_at_zero]).any(axis=1)
        gt_points = gt_track_3d[frame_idx][valid_at_zero][valid]
        pred_points = vertices[frame_idx][idx][valid]
        if len(pred_points) == 0:
            continue
        error = float(np.mean(np.linalg.norm(pred_points - gt_points, axis=1)))
        errors.append(error)
        frame_metrics.append({"frame_idx": int(frame_idx), "track_error": error})

    return {
        "frame_len": len(errors),
        "track_error": mean_or_none(errors),
        "frames": frame_metrics,
        "definition": "mean Euclidean distance between predicted nodes and gt_track_3d points",
    }


def evaluate_case(args, case_name, device, lpips_model):
    case_dir = os.path.join(args.base_path, case_name)
    inference_dir = os.path.join(args.experiments_path, case_name, "inference")
    video_path = os.path.join(inference_dir, args.video_name)
    trajectory_path = os.path.join(inference_dir, args.trajectory_name)
    pred_mask_dir = os.path.join(inference_dir, args.mask_dir_name)
    split_path = os.path.join(case_dir, "split.json")

    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    if not os.path.exists(split_path):
        raise FileNotFoundError(split_path)

    with open(split_path, "r") as f:
        split = json.load(f)

    start_frame = args.start_frame
    if start_frame is None:
        start_frame = int(split["train"][0])
    end_frame = int(args.end_frame)

    frame_indices = list(range(start_frame - 1, end_frame - 1, -1))
    if len(frame_indices) == 0:
        raise ValueError(
            f"{case_name}: empty frame range for start_frame={start_frame}, "
            f"end_frame={end_frame}"
        )

    obj_idx = get_object_mask_id(args.base_path, case_name, args.view_idx)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    eval_count = min(frame_count, len(frame_indices))
    if frame_count != len(frame_indices):
        print(
            f"{case_name}: video has {frame_count} frames, expected "
            f"{len(frame_indices)} from frame mapping; evaluating {eval_count}."
        )

    frame_metrics = []
    ious = []
    iou_source = (
        "saved_backward_masks" if os.path.isdir(pred_mask_dir) else "estimated_from_video_difference"
    )

    for video_i in tqdm(range(eval_count), desc=f"Evaluating {case_name}"):
        ok, frame_bgr = cap.read()
        if not ok:
            break

        frame_idx = frame_indices[video_i]
        pred = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

        gt_path = os.path.join(
            case_dir, "color", str(args.view_idx), f"{frame_idx}.png"
        )
        mask_path = os.path.join(
            case_dir, "mask", str(args.view_idx), str(obj_idx), f"{frame_idx}.png"
        )
        gt = read_rgb(gt_path)
        if pred.shape[:2] != gt.shape[:2]:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)

        object_mask = read_mask(mask_path, gt.shape[:2])
        pred_mask_path = os.path.join(pred_mask_dir, f"{frame_idx}.png")
        if os.path.exists(pred_mask_path):
            pred_object_mask = read_mask(pred_mask_path, gt.shape[:2]) > 0.5
        else:
            pred_object_mask = estimate_render_mask_from_video(
                pred, gt, args.fallback_mask_diff_threshold
            )
        human_mask_file = os.path.join(
            args.human_mask_path,
            case_name,
            "mask",
            str(args.view_idx),
            "0",
            f"{frame_idx}.png",
        )
        if os.path.exists(human_mask_file):
            eval_mask = 1.0 - read_mask(human_mask_file, gt.shape[:2])
        else:
            eval_mask = np.ones(gt.shape[:2], dtype=np.float32)

        object_eval_mask = object_mask * eval_mask
        pred_object_eval_mask = pred_object_mask & (eval_mask > 0.5)
        object_iou = compute_iou(object_eval_mask > 0.5, pred_object_eval_mask)
        ious.append(object_iou)

        full_pred = pred * eval_mask[..., None]
        full_gt = gt * eval_mask[..., None]
        object_pred = pred * object_eval_mask[..., None]
        object_gt = gt * object_eval_mask[..., None]

        frame_metrics.append(
            {
                "frame_idx": int(frame_idx),
                "video_frame_idx": int(video_i),
                "full_no_human": compute_metrics(
                    full_pred, full_gt, device, lpips_model
                ),
                "object_only": compute_metrics(
                    object_pred, object_gt, device, lpips_model
                ),
                "iou": object_iou,
            }
        )

    cap.release()

    metrics_3d = {}
    if os.path.exists(trajectory_path):
        with open(trajectory_path, "rb") as f:
            vertices = pickle.load(f)
        vertices = np.asarray(vertices)
        with open(os.path.join(case_dir, "final_data.pkl"), "rb") as f:
            final_data = pickle.load(f)
        metrics_3d["chamfer"] = evaluate_backward_chamfer(
            frame_indices[: len(frame_metrics)], vertices, final_data, device
        )
        gt_track_path = os.path.join(case_dir, "gt_track_3d.pkl")
        if os.path.exists(gt_track_path):
            with open(gt_track_path, "rb") as f:
                gt_track_3d = pickle.load(f)
            metrics_3d["tracking"] = evaluate_backward_tracking(
                frame_indices[: len(frame_metrics)], vertices, gt_track_3d
            )
        else:
            metrics_3d["tracking"] = {
                "frame_len": 0,
                "track_error": None,
                "missing": gt_track_path,
            }
    else:
        metrics_3d["chamfer"] = {
            "frame_len": 0,
            "chamfer_l1": None,
            "missing": trajectory_path,
        }
        metrics_3d["tracking"] = {
            "frame_len": 0,
            "track_error": None,
            "missing": trajectory_path,
        }

    result = {
        "case_name": case_name,
        "video_path": video_path,
        "view_idx": args.view_idx,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "evaluated_frames": len(frame_metrics),
        "frame_mapping": "video frame i -> source frame start_frame - 1 - i",
        "iou_source": iou_source,
        "summary": {
            "full_no_human": summarize(
                frame_metrics, "full_no_human", args.skip_lpips
            ),
            "object_only": summarize(frame_metrics, "object_only", args.skip_lpips),
            "mask_iou": {
                "iou": mean_or_none(ious),
                "source": iou_source,
            },
            "chamfer": {
                "chamfer_l1": metrics_3d["chamfer"]["chamfer_l1"],
                "frame_len": metrics_3d["chamfer"]["frame_len"],
            },
            "tracking": {
                "track_error": metrics_3d["tracking"]["track_error"],
                "frame_len": metrics_3d["tracking"]["frame_len"],
            },
        },
        "metrics_3d": metrics_3d,
        "frames": frame_metrics,
    }

    os.makedirs(inference_dir, exist_ok=True)
    json_path = os.path.join(inference_dir, f"{args.output_name}.json")
    txt_path = os.path.join(inference_dir, f"{args.output_name}.txt")

    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    with open(txt_path, "w") as f:
        f.write(f"Backward render metrics for {case_name}\n")
        f.write(f"Video: {video_path}\n")
        f.write(f"Frame range: {start_frame - 1} down to {end_frame}\n")
        f.write(f"Evaluated frames: {len(frame_metrics)}\n\n")
        for region, metrics in result["summary"].items():
            f.write(f"{region}\n")
            for metric_name, value in metrics.items():
                if isinstance(value, str):
                    f.write(f"  {metric_name}: {value}\n")
                elif value is None:
                    f.write(f"  {metric_name.upper()}: None\n")
                else:
                    f.write(f"  {metric_name.upper()}: {value:.6f}\n")
            f.write("\n")

    return result, json_path, txt_path


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = None if args.skip_lpips else LPIPS().to(device).eval()
    cases = load_cases(args.base_path, args.case_name)

    overall = {}
    for case_name in cases:
        try:
            result, json_path, txt_path = evaluate_case(args, case_name, device, lpips_model)
        except FileNotFoundError as exc:
            print(f"Skipping {case_name}: missing {exc}")
            continue

        overall[case_name] = result["summary"]
        print(f"===== Backward Render: {case_name} =====")
        for region, metrics in result["summary"].items():
            print(f"  {region}")
            for metric_name, value in metrics.items():
                print(f"    {metric_name.upper()}: {format_metric_value(value)}")
        print(f"  saved: {json_path}")
        print(f"  saved: {txt_path}")

    if args.case_name is None and overall:
        print("===== Overall Scene Means =====")
        for region in ["full_no_human", "object_only"]:
            region_metrics = {}
            for metric_name in next(iter(overall.values()))[region].keys():
                values = [case_summary[region][metric_name] for case_summary in overall.values()]
                region_metrics[metric_name] = float(np.mean(values))
            print(f"  {region}")
            for metric_name, value in region_metrics.items():
                print(f"    {metric_name.upper()}: {value:.6f}")
        for region in ["mask_iou", "chamfer", "tracking"]:
            print(f"  {region}")
            for metric_name in next(iter(overall.values()))[region].keys():
                values = [
                    case_summary[region][metric_name]
                    for case_summary in overall.values()
                    if isinstance(case_summary[region][metric_name], (int, float))
                ]
                if len(values) > 0:
                    print(f"    {metric_name.upper()}: {float(np.mean(values)):.6f}")


if __name__ == "__main__":
    main()
