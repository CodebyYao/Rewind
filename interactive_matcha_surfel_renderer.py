import math
import os
import pickle

import numpy as np
import torch

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from render_matcha_mesh_surfels import make_camera, surfels_from_vertices


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class InteractiveMatchaSurfelRenderer:
    def __init__(
        self,
        binding,
        surfel_path,
        intrinsic,
        w2c,
        width,
        height,
        smooth_normals=False,
        alpha_threshold=0.05,
    ):
        if not os.path.exists(surfel_path):
            raise FileNotFoundError(f"Surfel file not found: {surfel_path}")

        self.binding = binding
        self.surfels = load_pickle(surfel_path)
        self.width = int(width)
        self.height = int(height)
        self.intrinsic = np.asarray(intrinsic, dtype=np.float32)
        self.w2c = np.asarray(w2c, dtype=np.float32)
        self.smooth_normals = bool(smooth_normals)
        self.alpha_threshold = float(alpha_threshold)

        self.faces = torch.as_tensor(np.asarray(binding["faces"], dtype=np.int64), device="cuda")
        self.face_indices = torch.as_tensor(
            self.surfels["face_indices"], dtype=torch.long, device="cuda"
        )
        self.barycentric_coords = torch.as_tensor(
            self.surfels["barycentric_coords"], dtype=torch.float32, device="cuda"
        )
        self.colors = torch.as_tensor(self.surfels["colors"], dtype=torch.float32, device="cuda")
        if "opacities" in self.surfels:
            self.opacities = torch.as_tensor(
                self.surfels["opacities"], dtype=torch.float32, device="cuda"
            )
            if self.opacities.ndim == 1:
                self.opacities = self.opacities[:, None]
        else:
            self.opacities = torch.full(
                (len(self.colors), 1),
                float(self.surfels["opacity"]),
                dtype=torch.float32,
                device="cuda",
            )

        self.normalized_scale = float(self.surfels["normalized_scale"])
        self.scale_multipliers = None
        if "scale_multipliers" in self.surfels:
            self.scale_multipliers = torch.as_tensor(
                self.surfels["scale_multipliers"], dtype=torch.float32, device="cuda"
            )
            if self.scale_multipliers.ndim == 1:
                self.scale_multipliers = self.scale_multipliers[:, None]

        self.means2d = torch.zeros((len(self.colors), 3), dtype=torch.float32, device="cuda")
        self.bg_color = torch.zeros(3, dtype=torch.float32, device="cuda")
        self._camera = None
        self._rasterizer = None

    def _ensure_rasterizer(self, bg_rgb):
        if self._rasterizer is not None:
            return
        bg_bgr = bg_rgb[..., ::-1].copy()
        camera = make_camera(self.w2c, self.intrinsic, self.width, self.height, bg_bgr)
        settings = GaussianRasterizationSettings(
            image_height=self.height,
            image_width=self.width,
            tanfovx=math.tan(camera.FoVx * 0.5),
            tanfovy=math.tan(camera.FoVy * 0.5),
            bg=self.bg_color,
            scale_modifier=1.0,
            viewmatrix=camera.world_view_transform,
            projmatrix=camera.full_proj_transform,
            sh_degree=0,
            campos=camera.camera_center,
            prefiltered=False,
            debug=False,
        )
        self._camera = camera
        self._rasterizer = GaussianRasterizer(raster_settings=settings)

    def render(self, mesh_vertices_np, background_rgb):
        self._ensure_rasterizer(background_rgb)
        vertices = torch.as_tensor(mesh_vertices_np, dtype=torch.float32, device="cuda")
        means, scales, quats = surfels_from_vertices(
            vertices,
            self.faces,
            self.face_indices,
            self.barycentric_coords,
            self.normalized_scale,
            smooth_normals=self.smooth_normals,
        )
        if self.scale_multipliers is not None:
            scales = scales * self.scale_multipliers

        rendered, _, allmap = self._rasterizer(
            means3D=means,
            means2D=self.means2d,
            shs=None,
            colors_precomp=self.colors,
            opacities=self.opacities,
            scales=scales,
            rotations=quats,
            cov3D_precomp=None,
        )
        alpha = allmap[1:2].clamp(0.0, 1.0)
        base_rgb = (
            torch.from_numpy(np.ascontiguousarray(background_rgb))
            .float()
            .permute(2, 0, 1)
            .cuda()
            / 255.0
        )
        rgb = rendered.clamp(0.0, 1.0) + (1.0 - alpha) * base_rgb
        out = (
            rgb.permute(1, 2, 0).detach().cpu().numpy() * 255.0
        ).clip(0, 255).astype(np.uint8)
        mask = (alpha[0].detach().cpu().numpy() > self.alpha_threshold)
        return out, mask
