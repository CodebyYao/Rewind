import argparse
import csv
import glob
import json
import os
import pickle

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare controller prediction error with backward render metrics."
    )
    parser.add_argument("--experiments_path", type=str, default="./experiments")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, default=None)
    parser.add_argument("--split_tag", type=str, default="split50_50")
    parser.add_argument(
        "--include_gt",
        action="store_true",
        help="Include backward_metrics_<split_tag>.json as a zero-control-error row.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Defaults to experiments/control_prediction_vs_render.",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Defaults to control_prediction_vs_render_<split_tag>.",
    )
    return parser.parse_args()


def load_cases(base_path, case_name):
    if case_name is not None:
        return [case_name]
    cases = []
    if os.path.exists("data_config.csv"):
        with open("data_config.csv", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                case = row[0].strip()
                if case and os.path.exists(os.path.join(base_path, case, "final_data.pkl")):
                    cases.append(case)
    else:
        for case in sorted(os.listdir(base_path)):
            if os.path.exists(os.path.join(base_path, case, "final_data.pkl")):
                cases.append(case)
    return cases


def mean_or_none(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def flatten_metric_summary(metrics):
    summary = metrics.get("summary", {})
    return {
        "render_full_psnr": summary.get("full_no_human", {}).get("psnr"),
        "render_full_ssim": summary.get("full_no_human", {}).get("ssim"),
        "render_full_lpips": summary.get("full_no_human", {}).get("lpips"),
        "render_object_psnr": summary.get("object_only", {}).get("psnr"),
        "render_object_ssim": summary.get("object_only", {}).get("ssim"),
        "render_object_lpips": summary.get("object_only", {}).get("lpips"),
        "render_mask_iou": summary.get("mask_iou", {}).get("iou"),
        "render_chamfer_l1": summary.get("chamfer", {}).get("chamfer_l1"),
        "render_track_error": summary.get("tracking", {}).get("track_error"),
        "render_evaluated_frames": metrics.get("evaluated_frames"),
    }


def velocity(points):
    return np.diff(points, axis=0)


def acceleration(points):
    return np.diff(points, n=2, axis=0)


def l2_stats(delta):
    if delta.size == 0:
        return {
            "mean": None,
            "median": None,
            "rmse": None,
            "max": None,
            "last": None,
        }
    dist = np.linalg.norm(delta, axis=-1)
    return {
        "mean": float(np.mean(dist)),
        "median": float(np.median(dist)),
        "rmse": float(np.sqrt(np.mean(np.sum(delta * delta, axis=-1)))),
        "max": float(np.max(dist)),
        "last": float(np.mean(dist[0])),
    }


def compute_control_errors(payload):
    pred = np.asarray(payload["controller_points"], dtype=np.float64)
    gt = np.asarray(payload["gt_controller_points"], dtype=np.float64)
    train_start = int(payload["train_start"])
    end_frame = int(payload.get("end_frame", 0))
    lo = max(0, end_frame)
    hi = min(train_start, len(pred), len(gt))

    pred_interval = pred[lo:hi]
    gt_interval = gt[lo:hi]
    pos_stats = l2_stats(pred_interval - gt_interval)

    vel_stats = l2_stats(velocity(pred_interval) - velocity(gt_interval))
    acc_stats = l2_stats(acceleration(pred_interval) - acceleration(gt_interval))

    return {
        "control_frames": int(max(hi - lo, 0)),
        "control_pos_mean_l2": pos_stats["mean"],
        "control_pos_median_l2": pos_stats["median"],
        "control_pos_rmse": pos_stats["rmse"],
        "control_pos_max_l2": pos_stats["max"],
        "control_pos_frame0_mean_l2": pos_stats["last"],
        "control_vel_mean_l2": vel_stats["mean"],
        "control_vel_rmse": vel_stats["rmse"],
        "control_acc_mean_l2": acc_stats["mean"],
        "control_acc_rmse": acc_stats["rmse"],
    }


def add_gt_row(case, split_tag, inference_dir):
    metrics_path = os.path.join(inference_dir, f"backward_metrics_{split_tag}.json")
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    row = {
        "case_name": case,
        "split_tag": split_tag,
        "inference_tag": split_tag,
        "method": "gt",
        "prediction_tag": "gt",
        "prediction_path": "",
        "metrics_path": metrics_path,
        "control_frames": int(metrics.get("start_frame", 0) - metrics.get("end_frame", 0)),
        "control_pos_mean_l2": 0.0,
        "control_pos_median_l2": 0.0,
        "control_pos_rmse": 0.0,
        "control_pos_max_l2": 0.0,
        "control_pos_frame0_mean_l2": 0.0,
        "control_vel_mean_l2": 0.0,
        "control_vel_rmse": 0.0,
        "control_acc_mean_l2": 0.0,
        "control_acc_rmse": 0.0,
    }
    row.update(flatten_metric_summary(metrics))
    return row


def collect_rows(args):
    rows = []
    missing_metrics = []
    for case in load_cases(args.base_path, args.case_name):
        inference_dir = os.path.join(args.experiments_path, case, "inference")
        if not os.path.isdir(inference_dir):
            continue

        if args.include_gt:
            gt_row = add_gt_row(case, args.split_tag, inference_dir)
            if gt_row is not None:
                rows.append(gt_row)

        pattern = os.path.join(
            inference_dir, f"predicted_controls_{args.split_tag}_*.pkl"
        )
        for prediction_path in sorted(glob.glob(pattern)):
            inference_tag = os.path.basename(prediction_path)[
                len("predicted_controls_") : -len(".pkl")
            ]
            metrics_path = os.path.join(
                inference_dir, f"backward_metrics_{inference_tag}.json"
            )
            if not os.path.exists(metrics_path):
                missing_metrics.append(
                    {
                        "case_name": case,
                        "inference_tag": inference_tag,
                        "prediction_path": prediction_path,
                        "expected_metrics_path": metrics_path,
                    }
                )
                continue

            with open(prediction_path, "rb") as f:
                payload = pickle.load(f)
            with open(metrics_path, "r") as f:
                metrics = json.load(f)

            row = {
                "case_name": case,
                "split_tag": args.split_tag,
                "inference_tag": inference_tag,
                "method": payload.get("method"),
                "prediction_tag": payload.get("tag"),
                "prediction_path": prediction_path,
                "metrics_path": metrics_path,
            }
            row.update(compute_control_errors(payload))
            row.update(flatten_metric_summary(metrics))
            rows.append(row)
    return rows, missing_metrics


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def corr_pair(rows, x_key, y_key):
    pairs = [
        (row.get(x_key), row.get(y_key))
        for row in rows
        if isinstance(row.get(x_key), (int, float))
        and isinstance(row.get(y_key), (int, float))
        and np.isfinite(row.get(x_key))
        and np.isfinite(row.get(y_key))
    ]
    if len(pairs) < 2:
        return {"n": len(pairs), "pearson": None, "spearman": None}
    x = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    pearson = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else None
    rx = rankdata(x)
    ry = rankdata(y)
    spearman = (
        float(np.corrcoef(rx, ry)[0, 1])
        if np.std(rx) > 0 and np.std(ry) > 0
        else None
    )
    return {"n": len(pairs), "pearson": pearson, "spearman": spearman}


def build_summary(rows, missing_metrics):
    control_keys = [
        "control_pos_mean_l2",
        "control_pos_rmse",
        "control_pos_max_l2",
        "control_vel_mean_l2",
        "control_acc_mean_l2",
    ]
    render_keys = [
        "render_full_psnr",
        "render_full_ssim",
        "render_full_lpips",
        "render_object_psnr",
        "render_object_ssim",
        "render_object_lpips",
        "render_mask_iou",
        "render_chamfer_l1",
        "render_track_error",
    ]
    correlations = {
        x_key: {y_key: corr_pair(rows, x_key, y_key) for y_key in render_keys}
        for x_key in control_keys
    }

    by_method = {}
    for method in sorted(set(row.get("method") for row in rows)):
        method_rows = [row for row in rows if row.get("method") == method]
        by_method[method] = {
            "count": len(method_rows),
            "control_pos_mean_l2": mean_or_none(
                [row.get("control_pos_mean_l2") for row in method_rows]
            ),
            "render_mask_iou": mean_or_none(
                [row.get("render_mask_iou") for row in method_rows]
            ),
            "render_chamfer_l1": mean_or_none(
                [row.get("render_chamfer_l1") for row in method_rows]
            ),
            "render_track_error": mean_or_none(
                [row.get("render_track_error") for row in method_rows]
            ),
            "render_object_lpips": mean_or_none(
                [row.get("render_object_lpips") for row in method_rows]
            ),
        }
    return {
        "num_rows": len(rows),
        "num_missing_metrics": len(missing_metrics),
        "missing_metrics": missing_metrics,
        "by_method": by_method,
        "correlations": correlations,
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()
    output_dir = args.output_dir or os.path.join(
        args.experiments_path, "control_prediction_vs_render"
    )
    output_name = args.output_name or f"control_prediction_vs_render_{args.split_tag}"
    os.makedirs(output_dir, exist_ok=True)

    rows, missing_metrics = collect_rows(args)
    summary = build_summary(rows, missing_metrics)

    csv_path = os.path.join(output_dir, f"{output_name}.csv")
    json_path = os.path.join(output_dir, f"{output_name}.json")
    write_csv(csv_path, rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "summary": summary}, f, indent=2)
        f.write("\n")

    print(f"Collected {len(rows)} row(s).")
    if missing_metrics:
        print(f"Missing metric files for {len(missing_metrics)} prediction file(s).")
    print(f"saved: {csv_path}")
    print(f"saved: {json_path}")

    key = "control_pos_mean_l2"
    for metric in ["render_mask_iou", "render_chamfer_l1", "render_track_error"]:
        corr = summary["correlations"][key][metric]
        print(
            f"{key} vs {metric}: n={corr['n']} "
            f"pearson={corr['pearson']} spearman={corr['spearman']}"
        )


if __name__ == "__main__":
    main()
