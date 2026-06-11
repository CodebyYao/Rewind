from qqtt import InvPhyTrainerWarp
from qqtt.utils import logger, cfg
from datetime import datetime
import random
import numpy as np
import torch
from argparse import ArgumentParser
import glob
import os
import pickle
import json


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed = 42
set_all_seeds(seed)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--base_path", type=str, required=True)
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument(
        "--backward", action="store_true", help="Enable backward rendering"
    )
    parser.add_argument("--start_frame", type=int, default=31, help="Start frame for backward rendering")
    parser.add_argument("--end_frame", type=int, default=0, help="End frame for backward rendering")
    parser.add_argument("--train_start", type=int, default=None, help="Override train split start frame")
    parser.add_argument("--train_end", type=int, default=None, help="Override train split end frame")
    parser.add_argument(
        "--experiment_dir",
        type=str,
        default=None,
        help="Directory containing train/best_*.pth and train/gaussian_final.ply. Defaults to experiments/<case_name>.",
    )
    parser.add_argument(
        "--optimal_dir",
        type=str,
        default=None,
        help="Directory containing optimal_params.pkl. Defaults to experiments_optimization/<case_name>.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for inference outputs. Defaults to <experiment_dir>/inference.",
    )
    parser.add_argument(
        "--output_tag",
        type=str,
        default=None,
        help="Optional suffix for backward output files, e.g. backward_<tag>.mp4.",
    )
    parser.add_argument(
        "--object_control",
        action="store_true",
        help="Use a sparse set of tracked object points as extra inference-time controls.",
    )
    parser.add_argument("--object_control_ratio", type=float, default=0.01)
    parser.add_argument(
        "--object_control_mode",
        type=str,
        default="hard",
        choices=["hard", "soft"],
        help="Hard sets selected nodes to tracked targets; soft blends toward targets.",
    )
    parser.add_argument("--object_control_alpha", type=float, default=0.2)
    parser.add_argument("--object_control_seed", type=int, default=42)
    parser.add_argument(
        "--controller_points_path",
        type=str,
        default=None,
        help="Optional pickle/npz/npy file containing predicted controller_points for inference.",
    )
    args = parser.parse_args()

    base_path = args.base_path
    case_name = args.case_name

    if "cloth" in case_name or "package" in case_name:
        cfg.load_from_yaml("configs/cloth.yaml")
    else:
        cfg.load_from_yaml("configs/real.yaml")

    logger.info(f"[DATA TYPE]: {cfg.data_type}")

    base_dir = args.experiment_dir or f"experiments/{case_name}"
    inference_dir = args.output_dir or f"{base_dir}/inference"
    output_suffix = f"_{args.output_tag}" if args.output_tag else ""

    # Read the first-satage optimized parameters to set the indifferentiable parameters
    optimal_dir = args.optimal_dir or f"experiments_optimization/{case_name}"
    optimal_path = f"{optimal_dir}/optimal_params.pkl"
    logger.info(f"Load optimal parameters from: {optimal_path}")
    assert os.path.exists(
        optimal_path
    ), f"{case_name}: Optimal parameters not found: {optimal_path}"
    with open(optimal_path, "rb") as f:
        optimal_params = pickle.load(f)
    cfg.set_optimal_params(optimal_params)

    # Set the intrinsic and extrinsic parameters for visualization
    with open(f"{base_path}/{case_name}/calibrate.pkl", "rb") as f:
        c2ws = pickle.load(f)
    w2cs = [np.linalg.inv(c2w) for c2w in c2ws]
    cfg.c2ws = np.array(c2ws)
    cfg.w2cs = np.array(w2cs)
    with open(f"{base_path}/{case_name}/metadata.json", "r") as f:
        data = json.load(f)
    cfg.intrinsics = np.array(data["intrinsics"])
    cfg.WH = data["WH"]
    cfg.overlay_path = f"{base_path}/{case_name}/color"

    logger.set_log_file(path=base_dir, name="inference_log")
    # Read train range from split.json and pass to trainer so structure matches training
    split_path = f"{base_path}/{case_name}/split.json"
    if os.path.exists(split_path):
        with open(split_path, "r") as f:
            split = json.load(f)
        train_start, train_end = split.get("train", [0, None])
    else:
        train_start, train_end = 0, None
    if args.train_start is not None:
        train_start = args.train_start
    if args.train_end is not None:
        train_end = args.train_end

    trainer = InvPhyTrainerWarp(
        data_path=f"{base_path}/{case_name}/final_data.pkl",
        base_dir=base_dir,
        pure_inference_mode=True,
        train_start=train_start,
        train_end=train_end,
    )

    if args.controller_points_path is not None:
        logger.info(f"Load inference controller points from: {args.controller_points_path}")
        if args.controller_points_path.endswith(".npz"):
            loaded = np.load(args.controller_points_path)
            controller_points = loaded["controller_points"]
        elif args.controller_points_path.endswith(".npy"):
            controller_points = np.load(args.controller_points_path)
        else:
            with open(args.controller_points_path, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict):
                controller_points = loaded["controller_points"]
            else:
                controller_points = loaded
        controller_points = torch.as_tensor(
            controller_points, dtype=trainer.controller_points.dtype, device=cfg.device
        )
        if controller_points.shape != trainer.controller_points.shape:
            raise ValueError(
                "Predicted controller_points shape mismatch: "
                f"got {tuple(controller_points.shape)}, "
                f"expected {tuple(trainer.controller_points.shape)}"
            )
        trainer.controller_points = controller_points
        trainer.simulator.controller_points = controller_points
        trainer.controller_points_are_predicted = True

    best_model_paths = glob.glob(f"{base_dir}/train/best_*.pth")
    assert len(best_model_paths) > 0
    compatible_model_paths = []
    for model_path in best_model_paths:
        checkpoint = torch.load(model_path, map_location=cfg.device)
        if len(checkpoint["spring_Y"]) == trainer.simulator.n_springs:
            compatible_model_paths.append((checkpoint.get("epoch", -1), model_path))

    assert (
        len(compatible_model_paths) > 0
    ), "No best checkpoint matches the current simulator spring topology"
    best_model_path = sorted(compatible_model_paths)[-1][1]
    logger.info(f"Load compatible best model from: {best_model_path}")

    # Load Gaussian model path
    gs_path = f"{base_dir}/train/gaussian_final.ply"

    if args.backward:
        logger.info(f"Rendering backward from frame {args.start_frame} to {args.end_frame}")
        trainer.render_backward(
            model_path=best_model_path,
            gs_path=gs_path,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            video_path=f"{inference_dir}/backward{output_suffix}.mp4",
            debug_video_path=f"{inference_dir}/backward{output_suffix}_debug.mp4",
            mask_dir=f"{inference_dir}/backward{output_suffix}_masks",
            save_trajectory=True,
            save_path=f"{inference_dir}/backward{output_suffix}.pkl",
            object_control=args.object_control,
            object_control_ratio=args.object_control_ratio,
            object_control_mode=args.object_control_mode,
            object_control_alpha=args.object_control_alpha,
            object_control_seed=args.object_control_seed,
            object_control_indices_path=(
                f"{inference_dir}/object_control_indices{output_suffix}.json"
            ),
        )
    else:
        trainer.test(best_model_path)
