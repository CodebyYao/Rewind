import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


VIDEOS = [
    ("3DGS Render", "backward_{split_tag}.mp4"),
    ("Mesh Surfels Render", "gtmesh_matcha_{mesh_tag}.mp4"),
    ("3DGS Debug", "backward_{split_tag}_debug.mp4"),
    ("Mesh Surfels Debug", "gtmesh_matcha_{mesh_tag}_debug.mp4"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build an all-case 3DGS vs dense mesh-surfels showcase video."
    )
    parser.add_argument("--cases_csv", default="data_config.csv")
    parser.add_argument("--experiments_dir", default="experiments")
    parser.add_argument(
        "--output", default="experiments/split50_50_mesh_comparison_showcase.mp4"
    )
    parser.add_argument("--split_tag", default="split50_50")
    parser.add_argument(
        "--mesh_tag", default="split50_50_gtmesh_densefit8x_fixedalpha"
    )
    parser.add_argument("--cases", nargs="*", help="Optional subset of case names.")
    parser.add_argument(
        "--available_only",
        action="store_true",
        default=True,
        help="Use cases that have all four required videos.",
    )
    parser.add_argument("--tile_width", type=int, default=640)
    parser.add_argument("--tile_height", type=int, default=362)
    parser.add_argument("--banner_height", type=int, default=72)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def read_cases(cases_csv, selected_cases=None):
    if selected_cases:
        return list(selected_cases)
    cases = []
    with open(cases_csv, newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                cases.append(row[0].strip())
    return cases


def expected_inputs(experiments_dir, case_name, split_tag, mesh_tag):
    inference_dir = Path(experiments_dir) / case_name / "inference"
    return [
        (label, inference_dir / template.format(split_tag=split_tag, mesh_tag=mesh_tag))
        for label, template in VIDEOS
    ]


def get_video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def validate_inputs(cases, args):
    missing = []
    unreadable = []
    valid_cases = []
    infos_by_case = {}
    for case in cases:
        case_missing = []
        infos = []
        for label, path in expected_inputs(
            args.experiments_dir, case, args.split_tag, args.mesh_tag
        ):
            if not path.exists():
                case_missing.append(str(path))
                continue
            info = get_video_info(path)
            if info is None or info["frames"] <= 0:
                unreadable.append(str(path))
                continue
            infos.append((label, path, info))

        if case_missing and args.available_only and not args.cases:
            continue
        if case_missing:
            missing.extend(case_missing)
            continue
        valid_cases.append(case)
        infos_by_case[case] = infos

    if missing or unreadable:
        if missing:
            print("Missing videos:")
            for path in missing:
                print(f"  {path}")
        if unreadable:
            print("Unreadable videos:")
            for path in unreadable:
                print(f"  {path}")
        raise SystemExit(1)

    if not valid_cases:
        raise SystemExit("No cases have all required videos.")

    return valid_cases, infos_by_case


def draw_label(image, text):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    margin = 10
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = image.shape[1] - tw - 2 * margin
    y = margin + th + 2
    box_left = max(0, x - margin)
    box_top = max(0, y - th - margin)
    box_right = min(image.shape[1], x + tw + margin)
    box_bottom = min(image.shape[0], y + baseline + margin)
    overlay = image.copy()
    cv2.rectangle(overlay, (box_left, box_top), (box_right, box_bottom), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)
    cv2.putText(image, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return image


def make_banner(width, height, case_name, split_tag):
    banner = np.full((height, width, 3), (246, 248, 250), dtype=np.uint8)
    cv2.rectangle(banner, (0, 0), (width, height), (233, 238, 244), -1)
    cv2.rectangle(banner, (0, height - 4), (width, height), (124, 73, 176), -1)
    cv2.putText(
        banner,
        f"Case: {case_name}",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (22, 33, 48),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        f"{split_tag}: original 3D Gaussian rendering vs dense mesh + MAtCha surfels",
        (20, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (78, 88, 102),
        1,
        cv2.LINE_AA,
    )
    return banner


def open_case_readers(case_name, args):
    readers = []
    for label, path in expected_inputs(
        args.experiments_dir, case_name, args.split_tag, args.mesh_tag
    ):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {path}")
        readers.append(
            {
                "label": label,
                "path": path,
                "cap": cap,
                "last": None,
                "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            }
        )
    return readers


def close_readers(readers):
    for reader in readers:
        reader["cap"].release()


def read_or_hold(reader):
    ok, frame = reader["cap"].read()
    if ok:
        reader["last"] = frame
        return frame
    if reader["last"] is not None:
        return reader["last"]
    raise RuntimeError(f"Could not read first frame from {reader['path']}")


def build_case_frame(case_name, readers, frame_index, args):
    tiles = []
    for reader in readers:
        tile = cv2.resize(
            read_or_hold(reader),
            (args.tile_width, args.tile_height),
            interpolation=cv2.INTER_AREA,
        )
        draw_label(tile, reader["label"])
        tiles.append(tile)
    body = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    banner = make_banner(body.shape[1], args.banner_height, case_name, args.split_tag)
    frame = np.vstack([banner, body])
    cv2.putText(
        frame,
        f"frame {frame_index + 1}",
        (frame.shape[1] - 136, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (78, 88, 102),
        1,
        cv2.LINE_AA,
    )
    return frame


def print_dry_run(cases, infos_by_case):
    total_frames = 0
    print(f"Validated {len(cases)} available cases.")
    for case in cases:
        info = infos_by_case[case][0][2]
        total_frames += info["frames"]
        print(
            f"{case}: {info['frames']} frames, "
            f"{info['frames'] / max(info['fps'], 1e-6):.3f}s, "
            f"{info['width']}x{info['height']} @ {info['fps']:.3f} fps"
        )
    print(f"Total estimated frames: {total_frames}")
    print(f"Total estimated duration at 30 FPS: {total_frames / 30.0:.3f}s")


def main():
    args = parse_args()
    requested_cases = read_cases(args.cases_csv, args.cases)
    cases, infos_by_case = validate_inputs(requested_cases, args)
    print_dry_run(cases, infos_by_case)
    if args.dry_run:
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_width = args.tile_width * 2
    frame_height = args.banner_height + args.tile_height * 2
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    try:
        for case_idx, case in enumerate(cases, start=1):
            readers = open_case_readers(case, args)
            case_frames = readers[0]["frames"]
            print(f"[{case_idx}/{len(cases)}] Writing {case}: {case_frames} frames")
            try:
                for frame_index in range(case_frames):
                    writer.write(build_case_frame(case, readers, frame_index, args))
            finally:
                close_readers(readers)
    finally:
        writer.release()

    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
