import os
import csv
import json
import pickle
import numpy as np
import open3d as o3d
import trimesh
from argparse import ArgumentParser
from scipy.spatial import KDTree

base_path = "./data/different_types"
output_path = "./data/gaussian_data"
CONTROLLER_NAME = "hand"


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--base_path", type=str, default=base_path)
    parser.add_argument("--output_path", type=str, default=output_path)
    parser.add_argument("--case_name", type=str, default=None)
    parser.add_argument("--frame_idx", type=int, default=0)
    parser.add_argument("--skip_upscale", action="store_true")
    parser.add_argument("--skip_seg", action="store_true")
    return parser.parse_args()


def existDir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def get_zero_safe_object_points(final_data, frame_idx):
    object_points = final_data["object_points"]
    if frame_idx == 0:
        return object_points[0].copy()

    obj0 = object_points[0]
    objt = object_points[frame_idx]
    object_visibilities = final_data.get("object_visibilities")
    if object_visibilities is None:
        valid = np.linalg.norm(objt, axis=1) > 1e-9
    else:
        valid = object_visibilities[frame_idx] & (np.linalg.norm(objt, axis=1) > 1e-9)
    if valid.sum() == 0:
        raise ValueError(f"No valid object points at frame {frame_idx}")

    fixed = obj0.copy()
    fixed[valid] = objt[valid]
    delta = fixed - obj0
    if (~valid).sum() > 0:
        tree = KDTree(obj0[valid])
        _, nn_idx = tree.query(obj0[~valid])
        nearest_valid = np.where(valid)[0][nn_idx]
        fixed[~valid] = obj0[~valid] + delta[nearest_valid]
    return fixed


def deform_shape_prior_to_frame(shape_prior_path, output_path, final_data, frame_idx):
    mesh = trimesh.load(shape_prior_path, force="mesh")
    vertices = np.asarray(mesh.vertices)
    if vertices.size == 0:
        raise ValueError(f"Shape prior has no vertices: {shape_prior_path}")

    obj0 = final_data["object_points"][0]
    objt = get_zero_safe_object_points(final_data, frame_idx)
    delta = objt - obj0
    tree = KDTree(obj0)
    _, nn_idx = tree.query(vertices)
    deformed_vertices = vertices + delta[nn_idx]
    mesh.vertices = deformed_vertices
    mesh.export(output_path)


args = parse_args()
base_path = args.base_path
output_path = args.output_path
frame_idx = args.frame_idx
case_filter = args.case_name
skip_upscale = args.skip_upscale
skip_seg = args.skip_seg

existDir(output_path)

with open("data_config.csv", newline="", encoding="utf-8") as csvfile:
    reader = csv.reader(csvfile)
    for row in reader:
        case_name = row[0]
        category = row[1]
        shape_prior = row[2]

        if case_filter is not None and case_name != case_filter:
            continue

        if not os.path.exists(f"{base_path}/{case_name}"):
            continue

        print(f"Processing {case_name} (frame {frame_idx})")

        # Create the directory for the case
        existDir(f"{output_path}/{case_name}")
        for i in range(3):
            # Copy the original RGB image
            os.system(
                f"cp {base_path}/{case_name}/color/{i}/{frame_idx}.png {output_path}/{case_name}/{i}.png"
            )
            # Copy the original mask image
            # Get the mask path for the image
            with open(f"{base_path}/{case_name}/mask/mask_info_{i}.json", "r") as f:
                data = json.load(f)
            obj_idx = None
            for key, value in data.items():
                if value != CONTROLLER_NAME:
                    if obj_idx is not None:
                        raise ValueError("More than one object detected.")
                    obj_idx = int(key)
            mask_path = f"{base_path}/{case_name}/mask/{i}/{obj_idx}/{frame_idx}.png"
            os.system(f"cp {mask_path} {output_path}/{case_name}/mask_{i}.png")
            if not skip_upscale:
                # Prepare the high-resolution image
                os.system(
                    f"python ./data_process/image_upscale.py --img_path {base_path}/{case_name}/color/{i}/{frame_idx}.png --output_path {output_path}/{case_name}/{i}_high.png --category {category}"
                )
            if not skip_seg:
                # Prepare the segmentation mask of the high-resolution image
                os.system(
                    f"python ./data_process/segment_util_image.py --img_path {output_path}/{case_name}/{i}_high.png --TEXT_PROMPT {category} --output_path {output_path}/{case_name}/mask_{i}_high.png"
                )

            # Copy the original depth image
            os.system(
                f"cp {base_path}/{case_name}/depth/{i}/{frame_idx}.npy {output_path}/{case_name}/{i}_depth.npy"
            )

            if not skip_seg:
                # Prepare the human mask for the low-resolution image and high-resolution image
                os.system(
                    f"python ./data_process/segment_util_image.py --img_path {output_path}/{case_name}/{i}.png --TEXT_PROMPT 'human' --output_path {output_path}/{case_name}/mask_human_{i}.png"
                )
                os.system(
                    f"python ./data_process/segment_util_image.py --img_path {output_path}/{case_name}/{i}_high.png --TEXT_PROMPT 'human' --output_path {output_path}/{case_name}/mask_human_{i}_high.png"
                )

        # Prepare the intrinsic and extrinsic parameters
        with open(f"{base_path}/{case_name}/calibrate.pkl", "rb") as f:
            c2ws = pickle.load(f)
        with open(f"{base_path}/{case_name}/metadata.json", "r") as f:
            intrinsics = json.load(f)["intrinsics"]
        data = {}
        data["c2ws"] = c2ws
        data["intrinsics"] = intrinsics
        with open(f"{output_path}/{case_name}/camera_meta.pkl", "wb") as f:
            pickle.dump(data, f)

        # Prepare the shape initialization data
        # If with shape prior, then copy the shape prior data
        if shape_prior.lower() == "true":
            shape_prior_path = f"{base_path}/{case_name}/shape/matching/final_mesh.glb"
            shape_prior_output_path = f"{output_path}/{case_name}/shape_prior.glb"
            final_data_path = f"{base_path}/{case_name}/final_data.pkl"
            if frame_idx == 0:
                os.system(f"cp {shape_prior_path} {shape_prior_output_path}")
            else:
                if not os.path.exists(final_data_path):
                    raise FileNotFoundError(
                        f"Need {final_data_path} to deform shape prior to frame {frame_idx}"
                    )
                with open(final_data_path, "rb") as f:
                    final_data = pickle.load(f)
                print(f"Deforming shape prior to frame {frame_idx}")
                deform_shape_prior_to_frame(
                    shape_prior_path,
                    shape_prior_output_path,
                    final_data,
                    frame_idx,
                )
                frame_pcd = o3d.geometry.PointCloud()
                frame_pcd.points = o3d.utility.Vector3dVector(
                    get_zero_safe_object_points(final_data, frame_idx)
                )
                o3d.io.write_point_cloud(
                    f"{output_path}/{case_name}/shape_prior_frame_{frame_idx}.ply",
                    frame_pcd,
                )
        # Save the original pcd data into the world coordinate system
        obs_points = []
        obs_colors = []
        pcd_path = f"{base_path}/{case_name}/pcd/{frame_idx}.npz"
        if not os.path.exists(pcd_path):
            final_data_path = f"{base_path}/{case_name}/final_data.pkl"
            if not os.path.exists(final_data_path):
                raise FileNotFoundError(
                    f"Missing both {pcd_path} and {final_data_path}"
                )
            print(
                f"PCD not found for frame {frame_idx}; using final_data.pkl for observation.ply"
            )
            with open(final_data_path, "rb") as f:
                final_data = pickle.load(f)
            object_points = final_data.get("object_points")
            object_colors = final_data.get("object_colors")
            object_visibilities = final_data.get("object_visibilities")
            if object_points is None:
                raise KeyError("final_data.pkl missing object_points")
            frame_points = object_points[frame_idx]
            if object_colors is not None:
                frame_colors = object_colors[frame_idx]
            else:
                frame_colors = np.ones_like(frame_points)
            if object_visibilities is not None:
                vis_mask = object_visibilities[frame_idx]
                frame_points = frame_points[vis_mask]
                frame_colors = frame_colors[vis_mask]
            obs_points.append(frame_points)
            obs_colors.append(frame_colors)
        else:
            processed_mask_path = f"{base_path}/{case_name}/mask/processed_masks.pkl"
            data = np.load(pcd_path)
            with open(processed_mask_path, "rb") as f:
                processed_masks = pickle.load(f)
            for i in range(3):
                points = data["points"][i]
                colors = data["colors"][i]
                mask = processed_masks[frame_idx][i]["object"]
                obs_points.append(points[mask])
                obs_colors.append(colors[mask])

        obs_points = np.vstack(obs_points)
        obs_colors = np.vstack(obs_colors)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(obs_points)
        pcd.colors = o3d.utility.Vector3dVector(obs_colors)
        # coordinate = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        # o3d.visualization.draw_geometries([pcd, coordinate])
        o3d.io.write_point_cloud(f"{output_path}/{case_name}/observation.ply", pcd)
