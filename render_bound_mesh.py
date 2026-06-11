import json
import os
import pickle
from argparse import ArgumentParser

import cv2
import numpy as np
from tqdm import tqdm

from mesh_render_utils import (
    draw_points_overlay,
    ensure_dir,
    load_cameras,
    load_final_data,
    render_vertex_color_mesh,
)


def parse_args():
    parser = ArgumentParser(description="Render a bound colored mesh with a PhysTwin trajectory.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--binding_path", type=str, required=True)
    parser.add_argument("--trajectory_path", type=str, required=True)
    parser.add_argument("--start_frame", type=int, required=True)
    parser.add_argument("--end_frame", type=int, default=0)
    parser.add_argument("--output_video", type=str, required=True)
    parser.add_argument("--debug_video", type=str, required=True)
    parser.add_argument("--output_trajectory", type=str, required=True)
    parser.add_argument("--mask_dir", type=str, required=True)
    parser.add_argument("--view_idx", type=int, default=0)
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Output video FPS. Defaults to metadata.json fps.",
    )
    return parser.parse_args()


def load_binding(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def deform_vertices(binding, object_nodes):
    idx = binding["node_indices"]
    weights = binding["weights"][..., None]
    node_init = binding["node_positions_init"]
    disp = object_nodes[idx] - node_init[idx]
    return binding["vertices_init"] + np.sum(weights * disp, axis=1)


def load_metadata_fps(base_path, case_name):
    with open(os.path.join(base_path, case_name, "metadata.json"), "r") as f:
        metadata = json.load(f)
    return int(metadata.get("fps", 30))


def main():
    args = parse_args()
    binding = load_binding(args.binding_path)
    with open(args.trajectory_path, "rb") as f:
        sim_vertices = np.asarray(pickle.load(f), dtype=np.float32)

    final_data = load_final_data(args.base_path, args.case_name)
    num_object_nodes = int(final_data["object_points"].shape[1])
    c2ws, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)
    intrinsic = intrinsics[args.view_idx]
    w2c = w2cs[args.view_idx]

    ensure_dir(os.path.dirname(args.output_video))
    ensure_dir(os.path.dirname(args.debug_video))
    ensure_dir(os.path.dirname(args.output_trajectory))
    ensure_dir(args.mask_dir)

    output_fps = int(args.fps) if args.fps is not None else load_metadata_fps(args.base_path, args.case_name)
    print(f"[INFO] Writing videos at {output_fps} FPS")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output_video, fourcc, output_fps, (width, height))
    debug_writer = cv2.VideoWriter(args.debug_video, fourcc, output_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {args.output_video}")
    if not debug_writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {args.debug_video}")

    faces = np.asarray(binding["faces"], dtype=np.int64)
    colors = np.asarray(binding["vertex_colors"], dtype=np.float32)
    frame_indices = list(range(args.start_frame - 1, args.end_frame - 1, -1))
    mesh_traj = np.zeros(
        (max(args.start_frame + 1, sim_vertices.shape[0]), len(binding["vertices_init"]), 3),
        dtype=np.float32,
    )

    for frame_idx in tqdm(frame_indices, desc="Mesh render"):
        if frame_idx < 0 or frame_idx >= sim_vertices.shape[0]:
            continue
        object_nodes = sim_vertices[frame_idx, :num_object_nodes]
        mesh_vertices = deform_vertices(binding, object_nodes).astype(np.float32)
        mesh_traj[frame_idx] = mesh_vertices

        frame_path = os.path.join(
            args.base_path,
            args.case_name,
            "color",
            str(args.view_idx),
            f"{frame_idx}.png",
        )
        bg = cv2.imread(frame_path)
        if bg is None:
            bg = np.ones((height, width, 3), dtype=np.uint8) * 255

        rendered, mask = render_vertex_color_mesh(
            mesh_vertices,
            faces,
            colors,
            bg,
            intrinsic,
            w2c,
            width,
            height,
        )
        writer.write(rendered)
        cv2.imwrite(os.path.join(args.mask_dir, f"{frame_idx}.png"), mask)

        debug = draw_points_overlay(
            bg,
            object_nodes[:: max(1, len(object_nodes) // 5000)],
            intrinsic,
            w2c,
            width,
            height,
            color=(0, 255, 255),
            radius=1,
        )
        debug = draw_points_overlay(
            debug,
            mesh_vertices[:: max(1, len(mesh_vertices) // 5000)],
            intrinsic,
            w2c,
            width,
            height,
            color=(255, 0, 255),
            radius=1,
        )
        cv2.putText(
            debug,
            f"frame {frame_idx} cyan: PhysTwin nodes magenta: bound mesh",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            debug,
            f"frame {frame_idx} cyan: PhysTwin nodes magenta: bound mesh",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        debug_writer.write(debug)

    writer.release()
    debug_writer.release()
    with open(args.output_trajectory, "wb") as f:
        pickle.dump(mesh_traj, f)

    manifest = {
        "case_name": args.case_name,
        "binding_path": args.binding_path,
        "trajectory_path": args.trajectory_path,
        "start_frame": int(args.start_frame),
        "end_frame": int(args.end_frame),
        "output_video": args.output_video,
        "debug_video": args.debug_video,
        "output_trajectory": args.output_trajectory,
        "mask_dir": args.mask_dir,
        "render_mode": "vertex_color_mesh",
    }
    with open(os.path.splitext(args.output_video)[0] + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(args.output_video)


if __name__ == "__main__":
    main()
