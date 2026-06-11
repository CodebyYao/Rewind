import json
import math
import os
import pickle
import sys
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from tqdm import tqdm

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MATCHA_2DGS = os.path.join(REPO_DIR, "MAtCha", "2d-gaussian-splatting")
if MATCHA_2DGS not in sys.path:
    sys.path.insert(0, MATCHA_2DGS)

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.cameras import Camera
from utils.graphics_utils import focal2fov

from mesh_render_utils import (
    draw_points_overlay,
    ensure_dir,
    load_cameras,
    load_final_data,
    render_vertex_color_mesh,
)
from render_bound_mesh import deform_vertices


def parse_args():
    parser = ArgumentParser(description="Render PhysTwin-deformed mesh-attached MAtCha/2DGS surfels.")
    parser.add_argument("--base_path", type=str, default="./data/different_types")
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument("--binding_path", type=str, required=True)
    parser.add_argument("--surfel_path", type=str, required=True)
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
    parser.add_argument("--alpha_threshold", type=float, default=0.05)
    parser.add_argument(
        "--motion_mode",
        choices=["mesh_face", "node_affine"],
        default="mesh_face",
        help="How to move surfels: recompute from deformed mesh faces or bind surfel frames directly to PhysTwin node affine transforms.",
    )
    parser.add_argument("--surfel_node_k", type=int, default=8)
    parser.add_argument("--node_rotation_k", type=int, default=12)
    parser.add_argument("--hybrid_mesh_base", action="store_true")
    parser.add_argument("--clip_to_mesh_mask", action="store_true")
    parser.add_argument(
        "--mesh_mask_backend",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Renderer used to produce mesh masks for clipping/hybrid base.",
    )
    parser.add_argument(
        "--smooth_normals",
        action="store_true",
        help="Orient surfel planes with interpolated vertex normals instead of per-face normals.",
    )
    parser.add_argument("--hybrid_strength", type=float, default=0.65)
    parser.add_argument("--hybrid_erode", type=int, default=1)
    return parser.parse_args()


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_metadata_fps(base_path, case_name):
    metadata_path = os.path.join(base_path, case_name, "metadata.json")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    return int(metadata.get("fps", 30))


def matrix_to_quaternion(matrix):
    m = matrix
    q_abs = torch.sqrt(torch.clamp(torch.stack([
        1.0 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2],
        1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
        1.0 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
        1.0 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2],
    ], dim=1), min=0.0))
    qw = q_abs[:, 0] ** 2
    qx = q_abs[:, 1] ** 2
    qy = q_abs[:, 2] ** 2
    qz = q_abs[:, 3] ** 2
    quat_by_rijk = torch.stack([
        torch.stack([qw, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], dim=1),
        torch.stack([m[:, 2, 1] - m[:, 1, 2], qx, m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0]], dim=1),
        torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] + m[:, 0, 1], qy, m[:, 2, 1] + m[:, 1, 2]], dim=1),
        torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 2, 0] + m[:, 0, 2], m[:, 2, 1] + m[:, 1, 2], qz], dim=1),
    ], dim=1)
    quat_candidates = quat_by_rijk / (2.0 * q_abs.clamp(min=0.1))[:, :, None]
    idx = q_abs.argmax(dim=1)
    quat = quat_candidates[torch.arange(len(matrix), device=matrix.device), idx]
    return torch.nn.functional.normalize(quat, dim=1)


def vertex_normals_from_faces(vertices, faces):
    face_vertices = vertices[faces]
    face_normals = torch.cross(
        face_vertices[:, 1] - face_vertices[:, 0],
        face_vertices[:, 2] - face_vertices[:, 0],
        dim=1,
    )
    face_normals = torch.nn.functional.normalize(face_normals, dim=1, eps=1e-8)
    normals = torch.zeros_like(vertices)
    flat_faces = faces.reshape(-1)
    normals.index_add_(0, flat_faces, face_normals[:, None, :].expand(-1, 3, -1).reshape(-1, 3))
    return torch.nn.functional.normalize(normals, dim=1, eps=1e-8)


def surfel_frame_from_vertices(vertices, faces, face_indices, barycentric_coords, normalized_scale, smooth_normals=False):
    face_vertices = vertices[faces[face_indices]]
    bary = barycentric_coords[:, :, None]
    means = (face_vertices * bary).sum(dim=1)

    axis_bary_shifts = torch.tensor(
        [[[-math.sqrt(2) / 2, math.sqrt(2) / 2, 0.0], [-1 / math.sqrt(6), -1 / math.sqrt(6), 2 / math.sqrt(6)]]],
        device=vertices.device,
        dtype=vertices.dtype,
    )
    transformed_axis = (axis_bary_shifts[..., None] * face_vertices[:, None]).sum(dim=-2)
    axis_norms = transformed_axis.norm(dim=-1)
    order = torch.argsort(axis_norms, dim=1, descending=True)
    gather_idx = order[:, :, None].expand(-1, -1, 3)
    sorted_axis = transformed_axis.gather(dim=1, index=gather_idx)
    second_axis = sorted_axis[:, 1] - (
        (sorted_axis[:, 1] * sorted_axis[:, 0]).sum(dim=-1, keepdim=True)
        * sorted_axis[:, 0]
        / (sorted_axis[:, 0].square().sum(dim=-1, keepdim=True).clamp_min(1e-12))
    )
    ortho_axis = torch.stack([sorted_axis[:, 0], second_axis], dim=1).gather(dim=1, index=gather_idx)
    scales = ortho_axis.norm(dim=-1).clamp_min(1e-6) * float(normalized_scale)
    if smooth_normals:
        vertex_normals = vertex_normals_from_faces(vertices, faces)
        face_vertex_normals = vertex_normals[faces[face_indices]]
        normal = torch.nn.functional.normalize((face_vertex_normals * bary).sum(dim=1), dim=-1, eps=1e-8)
        tangent = ortho_axis[:, 0]
        tangent = tangent - (tangent * normal).sum(dim=-1, keepdim=True) * normal
        tangent_norm = tangent.norm(dim=-1, keepdim=True)
        fallback = ortho_axis[:, 1] - (ortho_axis[:, 1] * normal).sum(dim=-1, keepdim=True) * normal
        tangent = torch.where(tangent_norm > 1e-8, tangent, fallback)
        axis0 = torch.nn.functional.normalize(tangent, dim=-1, eps=1e-8)
        axis1 = torch.nn.functional.normalize(torch.cross(normal, axis0, dim=-1), dim=-1, eps=1e-8)
        normal = torch.nn.functional.normalize(torch.cross(axis0, axis1, dim=-1), dim=-1, eps=1e-8)
    else:
        axis0 = torch.nn.functional.normalize(ortho_axis[:, 0], dim=-1)
        axis1 = torch.nn.functional.normalize(ortho_axis[:, 1], dim=-1)
        normal = torch.nn.functional.normalize(torch.cross(axis0, axis1, dim=-1), dim=-1)
    rotations = torch.stack([axis0, axis1, normal], dim=-1)
    quats = matrix_to_quaternion(rotations)
    return means, scales, quats, rotations


def surfels_from_vertices(vertices, faces, face_indices, barycentric_coords, normalized_scale, smooth_normals=False):
    means, scales, quats, _ = surfel_frame_from_vertices(
        vertices, faces, face_indices, barycentric_coords, normalized_scale, smooth_normals=smooth_normals
    )
    return means, scales, quats


def compute_node_rotation_neighbors(node_positions_init, k):
    k = min(int(k), len(node_positions_init))
    tree = cKDTree(node_positions_init)
    _, idx = tree.query(node_positions_init, k=k)
    if k == 1:
        idx = idx[:, None]
    return idx.astype(np.int64)


def compute_node_rotations(node_positions_init, node_positions_current, neighbor_idx):
    rotations = np.tile(np.eye(3, dtype=np.float32), (len(node_positions_init), 1, 1))
    for node_i, nbr in enumerate(neighbor_idx):
        p = node_positions_init[nbr] - node_positions_init[node_i]
        q = node_positions_current[nbr] - node_positions_current[node_i]
        if len(p) < 3 or np.linalg.matrix_rank(p) < 2 or np.linalg.matrix_rank(q) < 2:
            continue
        h = p.T @ q
        try:
            u, _, vt = np.linalg.svd(h)
        except np.linalg.LinAlgError:
            continue
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1.0
            r = vt.T @ u.T
        rotations[node_i] = r.astype(np.float32)
    return rotations


def bind_points_to_nodes(points, node_positions_init, k):
    k = min(int(k), len(node_positions_init))
    tree = cKDTree(node_positions_init)
    dists, idx = tree.query(points, k=k)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    weights = 1.0 / np.maximum(dists, 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    return idx.astype(np.int64), weights.astype(np.float32)


def transform_bound_points(points_init, node_idx, node_weights, node_positions_init, node_positions_current, node_rotations):
    rel = points_init[:, None, :] - node_positions_init[node_idx]
    rotated = np.einsum("skaj,skj->ska", node_rotations[node_idx], rel)
    transformed = rotated + node_positions_current[node_idx]
    return np.sum(node_weights[..., None] * transformed, axis=1).astype(np.float32)


def node_affine_surfels(
    surfel_bind_points,
    node_idx,
    node_weights,
    node_positions_init,
    node_positions_current,
    node_rotations,
    scale_multipliers,
    device="cuda",
):
    mean0, axis0_endpoint0, axis1_endpoint0 = surfel_bind_points
    means_np = transform_bound_points(
        mean0, node_idx, node_weights, node_positions_init, node_positions_current, node_rotations
    )
    axis0_np = transform_bound_points(
        axis0_endpoint0, node_idx, node_weights, node_positions_init, node_positions_current, node_rotations
    ) - means_np
    axis1_np = transform_bound_points(
        axis1_endpoint0, node_idx, node_weights, node_positions_init, node_positions_current, node_rotations
    ) - means_np

    means = torch.as_tensor(means_np, dtype=torch.float32, device=device)
    axis0 = torch.as_tensor(axis0_np, dtype=torch.float32, device=device)
    axis1 = torch.as_tensor(axis1_np, dtype=torch.float32, device=device)
    scale0 = axis0.norm(dim=1).clamp_min(1e-6)
    axis0_unit = axis0 / scale0[:, None]
    axis1_ortho = axis1 - (axis1 * axis0_unit).sum(dim=1, keepdim=True) * axis0_unit
    scale1 = axis1_ortho.norm(dim=1).clamp_min(1e-6)
    axis1_unit = axis1_ortho / scale1[:, None]
    normal = torch.nn.functional.normalize(torch.cross(axis0_unit, axis1_unit, dim=1), dim=1)
    rotations = torch.stack([axis0_unit, axis1_unit, normal], dim=-1)
    scales = torch.stack([scale0, scale1], dim=1)
    if scale_multipliers is not None:
        scales = scales * scale_multipliers
    quats = matrix_to_quaternion(rotations)
    return means, scales, quats


def make_camera(w2c, intrinsic, width, height, bg_bgr):
    R = w2c[:3, :3].T
    T = w2c[:3, 3]
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    fovx = focal2fov(float(fx), width)
    fovy = focal2fov(float(fy), height)
    image = torch.from_numpy(bg_bgr[..., ::-1].copy()).float().permute(2, 0, 1) / 255.0
    return Camera(
        colmap_id=0,
        R=R,
        T=T,
        FoVx=fovx,
        FoVy=fovy,
        image=image,
        gt_alpha_mask=None,
        image_name="phystwin",
        uid=0,
        data_device="cuda",
    )


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("MAtCha surfel rendering requires CUDA.")

    binding = load_pickle(args.binding_path)
    surfels = load_pickle(args.surfel_path)
    with open(args.trajectory_path, "rb") as f:
        sim_vertices = np.asarray(pickle.load(f), dtype=np.float32)

    final_data = load_final_data(args.base_path, args.case_name)
    num_object_nodes = int(final_data["object_points"].shape[1])
    _, w2cs, intrinsics, width, height = load_cameras(args.base_path, args.case_name)
    intrinsic = intrinsics[args.view_idx]
    w2c = w2cs[args.view_idx]

    faces = torch.as_tensor(np.asarray(binding["faces"], dtype=np.int64), device="cuda")
    faces_np = np.asarray(binding["faces"], dtype=np.int64)
    vertex_colors_np = np.asarray(binding["vertex_colors"], dtype=np.float32)
    face_indices = torch.as_tensor(surfels["face_indices"], dtype=torch.long, device="cuda")
    barycentric_coords = torch.as_tensor(surfels["barycentric_coords"], dtype=torch.float32, device="cuda")
    colors = torch.as_tensor(surfels["colors"], dtype=torch.float32, device="cuda")
    if "opacities" in surfels:
        opacities = torch.as_tensor(surfels["opacities"], dtype=torch.float32, device="cuda")
        if opacities.ndim == 1:
            opacities = opacities[:, None]
    else:
        opacities = torch.full((len(colors), 1), float(surfels["opacity"]), dtype=torch.float32, device="cuda")
    normalized_scale = float(surfels["normalized_scale"])
    scale_multipliers = None
    if "scale_multipliers" in surfels:
        scale_multipliers = torch.as_tensor(surfels["scale_multipliers"], dtype=torch.float32, device="cuda")
        if scale_multipliers.ndim == 1:
            scale_multipliers = scale_multipliers[:, None]
    means2d = torch.zeros((len(colors), 3), dtype=torch.float32, device="cuda")

    node_positions_init = np.asarray(binding["node_positions_init"], dtype=np.float32)
    node_rotation_neighbors = None
    surfel_node_idx = None
    surfel_node_weights = None
    surfel_bind_points = None
    if args.motion_mode == "node_affine":
        init_vertices = torch.as_tensor(binding["vertices_init"], dtype=torch.float32, device="cuda")
        means0, scales0, _, rotations0 = surfel_frame_from_vertices(
            init_vertices,
            faces,
            face_indices,
            barycentric_coords,
            normalized_scale,
            smooth_normals=args.smooth_normals,
        )
        if scale_multipliers is not None:
            scales0 = scales0 * scale_multipliers
        axis0_endpoint0 = means0 + rotations0[:, :, 0] * scales0[:, 0:1]
        axis1_endpoint0 = means0 + rotations0[:, :, 1] * scales0[:, 1:2]
        surfel_bind_points = (
            means0.detach().cpu().numpy().astype(np.float32),
            axis0_endpoint0.detach().cpu().numpy().astype(np.float32),
            axis1_endpoint0.detach().cpu().numpy().astype(np.float32),
        )
        surfel_node_idx, surfel_node_weights = bind_points_to_nodes(
            surfel_bind_points[0], node_positions_init, args.surfel_node_k
        )
        node_rotation_neighbors = compute_node_rotation_neighbors(
            node_positions_init, args.node_rotation_k
        )
        print(
            f"[INFO] node_affine surfel motion: surfel_node_k={min(args.surfel_node_k, len(node_positions_init))}, "
            f"node_rotation_k={min(args.node_rotation_k, len(node_positions_init))}"
        )

    ensure_dir(os.path.dirname(args.output_video))
    ensure_dir(os.path.dirname(args.debug_video))
    ensure_dir(os.path.dirname(args.output_trajectory))
    ensure_dir(args.mask_dir)
    output_fps = int(args.fps) if args.fps is not None else load_metadata_fps(args.base_path, args.case_name)
    print(f"[INFO] Writing videos at {output_fps} FPS")
    writer = cv2.VideoWriter(args.output_video, cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height))
    debug_writer = cv2.VideoWriter(args.debug_video, cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height))
    if not writer.isOpened() or not debug_writer.isOpened():
        raise RuntimeError("Could not open output video writers.")

    mesh_traj = np.zeros(
        (max(args.start_frame + 1, sim_vertices.shape[0]), len(binding["vertices_init"]), 3),
        dtype=np.float32,
    )
    frame_indices = list(range(args.start_frame - 1, args.end_frame - 1, -1))
    bg_color = torch.zeros(3, dtype=torch.float32, device="cuda")
    mesh_mask_renderer = None
    if (args.hybrid_mesh_base or args.clip_to_mesh_mask) and args.mesh_mask_backend == "cuda":
        from cuda_mesh_renderer import CudaVertexColorMeshRenderer

        mesh_mask_renderer = CudaVertexColorMeshRenderer(
            faces_np,
            vertex_colors_np,
            intrinsic,
            w2c,
            width,
            height,
        )

    for frame_idx in tqdm(frame_indices, desc="MAtCha surfel render"):
        if frame_idx < 0 or frame_idx >= sim_vertices.shape[0]:
            continue
        object_nodes = sim_vertices[frame_idx, :num_object_nodes]
        mesh_vertices_np = deform_vertices(binding, object_nodes).astype(np.float32)
        mesh_traj[frame_idx] = mesh_vertices_np

        frame_path = os.path.join(args.base_path, args.case_name, "color", str(args.view_idx), f"{frame_idx}.png")
        bg = cv2.imread(frame_path)
        if bg is None:
            bg = np.ones((height, width, 3), dtype=np.uint8) * 255

        if args.hybrid_mesh_base or args.clip_to_mesh_mask:
            if mesh_mask_renderer is not None:
                mesh_bg_rgb = bg[..., ::-1] if args.hybrid_mesh_base else np.zeros_like(bg[..., ::-1])
                mesh_base_rgb, mesh_mask = mesh_mask_renderer.render(mesh_vertices_np, mesh_bg_rgb)
                mesh_base_bgr = mesh_base_rgb[..., ::-1].copy()
            else:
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
                kernel = np.ones(
                    (2 * int(args.hybrid_erode) + 1, 2 * int(args.hybrid_erode) + 1),
                    dtype=np.uint8,
                )
                clip_mask = cv2.erode(clip_mask, kernel, iterations=1)
        else:
            base_bgr = bg
            mesh_mask = None
            clip_mask = None

        camera = make_camera(w2c, intrinsic, width, height, bg)
        if args.motion_mode == "node_affine":
            node_rotations = compute_node_rotations(
                node_positions_init,
                object_nodes.astype(np.float32),
                node_rotation_neighbors,
            )
            means, scales, quats = node_affine_surfels(
                surfel_bind_points,
                surfel_node_idx,
                surfel_node_weights,
                node_positions_init,
                object_nodes.astype(np.float32),
                node_rotations,
                None,
            )
        else:
            vertices = torch.as_tensor(mesh_vertices_np, dtype=torch.float32, device="cuda")
            means, scales, quats = surfels_from_vertices(
                vertices,
                faces,
                face_indices,
                barycentric_coords,
                normalized_scale,
                smooth_normals=args.smooth_normals,
            )
            if scale_multipliers is not None:
                scales = scales * scale_multipliers
        raster_settings = GaussianRasterizationSettings(
            image_height=int(height),
            image_width=int(width),
            tanfovx=math.tan(camera.FoVx * 0.5),
            tanfovy=math.tan(camera.FoVy * 0.5),
            bg=bg_color,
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
        if (args.hybrid_mesh_base or args.clip_to_mesh_mask) and mesh_mask is not None:
            mask = mesh_mask
        else:
            mask = (alpha[0].detach().cpu().numpy() > args.alpha_threshold).astype(np.uint8) * 255
        writer.write(out)
        cv2.imwrite(os.path.join(args.mask_dir, f"{frame_idx}.png"), mask)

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
        cv2.putText(debug, f"frame {frame_idx} magenta: mesh vertices, render: MAtCha surfels", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(debug, f"frame {frame_idx} magenta: mesh vertices, render: MAtCha surfels", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        debug_writer.write(debug)

    writer.release()
    debug_writer.release()
    with open(args.output_trajectory, "wb") as f:
        pickle.dump(mesh_traj, f)
    with open(os.path.splitext(args.output_video)[0] + "_manifest.json", "w") as f:
        json.dump(
            {
                "case_name": args.case_name,
                "binding_path": args.binding_path,
                "surfel_path": args.surfel_path,
                "trajectory_path": args.trajectory_path,
                "output_video": args.output_video,
                "debug_video": args.debug_video,
                "output_trajectory": args.output_trajectory,
                "mask_dir": args.mask_dir,
                "render_mode": "matcha_mesh_attached_2dgs_surfels",
                "motion_mode": args.motion_mode,
                "surfel_node_k": int(args.surfel_node_k),
                "node_rotation_k": int(args.node_rotation_k),
                "hybrid_mesh_base": bool(args.hybrid_mesh_base),
                "clip_to_mesh_mask": bool(args.clip_to_mesh_mask),
                "smooth_normals": bool(args.smooth_normals),
                "hybrid_strength": float(args.hybrid_strength),
                "hybrid_erode": int(args.hybrid_erode),
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(args.output_video)


if __name__ == "__main__":
    main()
