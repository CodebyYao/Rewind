# Rewind Experiment Metrics

This file collects the quantitative tables used in the Rewind poster/project report. Metrics are averaged over the available completed cases for each experiment.

Lower is better for LPIPS, Chamfer L1, tracking error, and control L2. Higher is better for PSNR, SSIM, and IoU.

## Ground-Truth Control Split Study

Ground-truth controller trajectories provide the oracle upper bound for backward inference.

| Split tag | Cases | Object LPIPS ↓ | Object PSNR ↑ | Mask IoU ↑ | Chamfer L1 ↓ | Tracking Error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `split30_70` | 22 | 0.01584 | 35.66 | 0.6990 | 0.01366 | 0.02394 |
| `split50_50` | 22 | 0.01257 | 36.85 | 0.7972 | 0.009085 | 0.01419 |
| `split70_30` | 22 | 0.01016 | 37.79 | 0.8667 | 0.005229 | 0.008112 |

## Object-Control Ablation

This ablation directly constrains a sampled set of tracked object points during inference.

| Inference tag | Cases | Object LPIPS ↓ | Object PSNR ↑ | Mask IoU ↑ | Chamfer L1 ↓ | Tracking Error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `split30_70_objctrl1pct_hard` | 21 | 0.01279 | 36.73 | 0.5661 | 0.01369 | 0.02067 |
| `split50_50_objctrl1pct_hard` | 22 | 0.01377 | 36.53 | 0.7121 | 0.01048 | 0.02212 |

## Absolute Control Prediction

These methods predict absolute controller coordinates, then use those predicted controls to drive PhysTwin backward.

| Inference tag | Cases | Object LPIPS ↓ | Object PSNR ↑ | Mask IoU ↑ | Chamfer L1 ↓ | Tracking Error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `split30_70_predctrl_constvel` | 22 | 0.01453 | 36.64 | 0.5343 | 0.03548 | 0.06550 |
| `split30_70_predctrl_gru` | 22 | 0.01305 | 37.13 | 0.5455 | 0.02171 | 0.03465 |
| `split30_70_predctrl_lstm` | 22 | 0.01300 | 36.69 | 0.5535 | 0.02114 | 0.03450 |
| `split30_70_predctrl_transformer` | 22 | 0.01339 | 36.72 | 0.5523 | 0.02089 | 0.03567 |
| `split50_50_predctrl_constvel` | 22 | 0.01415 | 36.30 | 0.6613 | 0.01652 | 0.04468 |
| `split50_50_predctrl_gru` | 22 | 0.01156 | 37.39 | 0.6552 | 0.01557 | 0.02426 |
| `split50_50_predctrl_lstm` | 22 | 0.01149 | 37.33 | 0.6650 | 0.01480 | 0.02327 |
| `split50_50_predctrl_transformer` | 22 | 0.01178 | 37.08 | 0.6533 | 0.01625 | 0.02479 |
| `split70_30_predctrl_constvel` | 22 | 0.01174 | 37.16 | 0.7714 | 0.009896 | 0.02526 |
| `split70_30_predctrl_gru` | 22 | 0.01003 | 37.78 | 0.7643 | 0.009082 | 0.01661 |
| `split70_30_predctrl_lstm` | 22 | 0.009754 | 37.65 | 0.7799 | 0.008653 | 0.01387 |
| `split70_30_predctrl_transformer` | 22 | 0.01095 | 37.53 | 0.7680 | 0.009595 | 0.01695 |

## Oracle-Noise Sensitivity

The oracle-noise study perturbs ground-truth controller points with per-point Gaussian noise. Split: `split50_50`.

| Noise std | Cases | Full PSNR ↑ | Full SSIM ↑ | Full LPIPS ↓ | Object PSNR ↑ | Object SSIM ↑ | Object LPIPS ↓ | Mask IoU ↑ | Chamfer L1 ↓ | Tracking Error ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GT | 22 | 32.69 | 0.9362 | 0.03867 | 36.85 | 0.9763 | 0.01257 | 0.7972 | 0.009085 | 0.01419 |
| 0.001 | 22 | 32.69 | 0.9365 | 0.03883 | 36.81 | 0.9766 | 0.01277 | 0.7940 | 0.009090 | 0.01463 |
| 0.003 | 22 | 32.56 | 0.9367 | 0.03935 | 36.67 | 0.9768 | 0.01294 | 0.7848 | 0.009342 | 0.01503 |
| 0.005 | 22 | 32.28 | 0.9355 | 0.03997 | 36.36 | 0.9761 | 0.01321 | 0.7654 | 0.009960 | 0.01686 |
| 0.010 | 22 | 31.55 | 0.9333 | 0.04330 | 35.79 | 0.9753 | 0.01415 | 0.6866 | 0.01292 | 0.02244 |
| 0.020 | 22 | 30.67 | 0.9310 | 0.04855 | 36.08 | 0.9748 | 0.01543 | 0.5519 | 0.02241 | 0.03752 |

## Control Prediction Error vs Render Error

For `split50_50`, this table compares controller prediction error with downstream render metrics.

| Method | Rows | Mean Control L2 ↓ | Mask IoU ↑ | Chamfer L1 ↓ | Tracking Error ↓ | Object LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `gt` | 22 | 0.0000 | 0.7972 | 0.009085 | 0.01419 | 0.01257 |
| `constant_velocity` | 22 | 0.05108 | 0.6613 | 0.01652 | 0.04468 | 0.01415 |
| `gru` | 22 | 0.06255 | 0.6552 | 0.01557 | 0.02426 | 0.01156 |
| `lstm` | 22 | 0.06011 | 0.6650 | 0.01480 | 0.02327 | 0.01149 |
| `transformer` | 22 | 0.06870 | 0.6533 | 0.01625 | 0.02479 | 0.01178 |
| `oracle_noise` | 110 | 0.01244 | 0.7165 | 0.01275 | 0.02130 | 0.01370 |

Selected correlations for `control_pos_mean_l2` over 220 rows:

| Render metric | Pearson | Spearman | Interpretation |
|---|---:|---:|---|
| Mask IoU | -0.2486 | -0.3041 | Larger control error tends to reduce mask overlap. |
| Chamfer L1 | 0.4731 | 0.3803 | Larger control error tends to increase geometry error. |
| Tracking Error | 0.5642 | 0.3965 | Strongest measured relation. |
| Object LPIPS | 0.0250 | 0.0750 | Weak relation; LPIPS is not a reliable proxy for controller correctness. |

## Delta-Motion Prediction

Delta-motion methods predict controller motion relative to a local anchor instead of directly predicting absolute world coordinates. Split: `split50_50`.

| Inference tag | Cases | Object LPIPS ↓ | Object PSNR ↑ | Mask IoU ↑ | Chamfer L1 ↓ | Tracking Error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `split50_50` GT | 22 | 0.01257 | 36.85 | 0.7972 | 0.009085 | 0.01419 |
| `split50_50_predctrl_constvel` | 22 | 0.01415 | 36.30 | 0.6613 | 0.01652 | 0.04468 |
| `split50_50_predctrl_delta_constant_velocity` | 22 | 0.01416 | 36.31 | 0.6589 | 0.01657 | 0.04453 |
| `split50_50_predctrl_delta_linear_fit` | 22 | 0.01404 | 36.34 | 0.6508 | 0.01691 | 0.04329 |
| `split50_50_predctrl_delta_gru` | 22 | 0.01301 | 40.21 | 0.4156 | 0.07107 | 0.1022 |
| `split50_50_predctrl_delta_lstm` | 22 | 0.01420 | 36.82 | 0.5537 | 0.02542 | 0.06375 |
| `split50_50_predctrl_delta_transformer` | 22 | 0.01473 | 36.61 | 0.6022 | 0.02203 | 0.05269 |

## Dense Dataset-Mesh MAtCha Surfels

Comparison between the original 3D Gaussian renderer and the dense dataset-mesh MAtCha surfel renderer. These are the 13 cases with `shape/matching/final_mesh.glb` and matching metric files.

| Metric | Original 3DGS | Dense mesh surfels | Delta | Mesh wins |
|---|---:|---:|---:|---:|
| Full PSNR ↑ | 32.72 | 32.75 | +0.02 | 7/13 |
| Full SSIM ↑ | 0.942 | 0.943 | +0.000 | 7/13 |
| Full LPIPS ↓ | 0.032 | 0.038 | +0.006 | 4/13 |
| Object PSNR ↑ | 37.12 | 37.04 | -0.08 | 5/13 |
| Object SSIM ↑ | 0.984 | 0.981 | -0.002 | 6/13 |
| Object LPIPS ↓ | 0.005 | 0.010 | +0.005 | 2/13 |
| Mask IoU ↑ | 0.765 | 0.659 | -0.105 | 0/13 |
| Chamfer L1 ↓ | 0.0079 | 0.0105 | +0.0026 | 0/13 |
| Tracking Error ↓ | 0.0117 | 0.0118 | +0.0001 | 7/13 |

Per-case appearance metrics:

| Case | Base full PSNR/SSIM/LPIPS | Mesh full PSNR/SSIM/LPIPS | Base object PSNR/SSIM/LPIPS | Mesh object PSNR/SSIM/LPIPS |
|---|---:|---:|---:|---:|
| `double_lift_sloth` | 31.87/0.923/0.036 | 30.45/0.918/0.052 | 33.89/0.968/0.006 | 33.17/0.964/0.016 |
| `double_lift_zebra` | 31.43/0.944/0.025 | 30.17/0.940/0.036 | 33.62/0.986/0.005 | 33.18/0.985/0.011 |
| `double_stretch_sloth` | 32.77/0.922/0.037 | 27.96/0.910/0.062 | 35.47/0.968/0.005 | 31.88/0.958/0.019 |
| `double_stretch_zebra` | 29.34/0.936/0.026 | 30.40/0.946/0.033 | 30.42/0.976/0.010 | 31.30/0.979/0.014 |
| `rope_double_hand` | 34.49/0.948/0.025 | 35.62/0.954/0.026 | 38.60/0.992/0.003 | 39.06/0.993/0.004 |
| `single_lift_dinosor` | 33.60/0.947/0.040 | 32.95/0.940/0.052 | 36.82/0.986/0.010 | 34.81/0.974/0.024 |
| `single_lift_rope` | 36.50/0.959/0.026 | 37.25/0.963/0.024 | 42.44/0.995/0.002 | 43.67/0.996/0.002 |
| `single_lift_sloth` | 33.45/0.936/0.032 | 32.91/0.935/0.038 | 35.94/0.974/0.005 | 34.35/0.968/0.014 |
| `single_lift_zebra` | 30.84/0.945/0.027 | 30.49/0.944/0.035 | 32.90/0.983/0.006 | 32.41/0.982/0.012 |
| `single_push_rope` | 34.90/0.958/0.025 | 36.36/0.961/0.023 | 41.86/0.996/0.001 | 43.98/0.997/0.001 |
| `single_push_rope_1` | 34.64/0.955/0.028 | 35.70/0.958/0.027 | 42.45/0.995/0.002 | 41.43/0.995/0.003 |
| `single_push_rope_4` | 30.41/0.953/0.040 | 33.67/0.957/0.034 | 42.50/0.999/0.002 | 47.73/1.000/0.000 |
| `single_push_sloth` | 31.18/0.926/0.047 | 31.81/0.928/0.051 | 35.68/0.972/0.006 | 34.53/0.969/0.013 |

Per-case mask and geometry metrics:

| Case | Base IoU | Mesh IoU | Base Chamfer | Mesh Chamfer | Base tracking | Mesh tracking |
|---|---:|---:|---:|---:|---:|---:|
| `double_lift_sloth` | 0.890 | 0.732 | 0.0072 | 0.0105 | 0.0075 | 0.0077 |
| `double_lift_zebra` | 0.892 | 0.711 | 0.0044 | 0.0073 | 0.0090 | 0.0077 |
| `double_stretch_sloth` | 0.903 | 0.766 | 0.0058 | 0.0080 | 0.0113 | 0.0122 |
| `double_stretch_zebra` | 0.805 | 0.717 | 0.0097 | 0.0114 | 0.0133 | 0.0136 |
| `rope_double_hand` | 0.731 | 0.661 | 0.0059 | 0.0076 | 0.0128 | 0.0129 |
| `single_lift_dinosor` | 0.900 | 0.819 | 0.0084 | 0.0129 | 0.0154 | 0.0154 |
| `single_lift_rope` | 0.887 | 0.725 | 0.0044 | 0.0064 | 0.0060 | 0.0053 |
| `single_lift_sloth` | 0.908 | 0.827 | 0.0051 | 0.0082 | 0.0049 | 0.0038 |
| `single_lift_zebra` | 0.844 | 0.640 | 0.0051 | 0.0087 | 0.0107 | 0.0104 |
| `single_push_rope` | 0.586 | 0.552 | 0.0110 | 0.0128 | 0.0135 | 0.0154 |
| `single_push_rope_1` | 0.785 | 0.669 | 0.0052 | 0.0073 | 0.0087 | 0.0082 |
| `single_push_rope_4` | 0.154 | 0.110 | 0.0145 | 0.0165 | 0.0160 | 0.0151 |
| `single_push_sloth` | 0.655 | 0.642 | 0.0162 | 0.0191 | 0.0228 | 0.0254 |

Mesh-surfels wins:

| Metric group | Winning cases |
|---|---|
| Full PSNR and full SSIM | `double_stretch_zebra`, `rope_double_hand`, `single_lift_rope`, `single_push_rope`, `single_push_rope_1`, `single_push_rope_4`, `single_push_sloth` |
| Full LPIPS | `single_lift_rope`, `single_push_rope`, `single_push_rope_1`, `single_push_rope_4` |
| Object PSNR | `double_stretch_zebra`, `rope_double_hand`, `single_lift_rope`, `single_push_rope`, `single_push_rope_4` |
| Object SSIM | `double_stretch_zebra`, `rope_double_hand`, `single_lift_rope`, `single_push_rope`, `single_push_rope_1`, `single_push_rope_4` |
| Object LPIPS | `single_push_rope`, `single_push_rope_4` |
| Tracking error | `double_lift_zebra`, `single_lift_dinosor`, `single_lift_rope`, `single_lift_sloth`, `single_lift_zebra`, `single_push_rope_1`, `single_push_rope_4` |
| Mask IoU and Chamfer | no wins in this 13-case set |

## Visible-Point Mesh MAtCha Surfels

For the 9 cases without `shape/matching/final_mesh.glb`, the visible-point mesh prior builds a mesh from tracked visible object points.

| Metric | Original 3DGS | Visible-point mesh surfels | Delta | Mesh wins |
|---|---:|---:|---:|---:|
| Full PSNR ↑ | 32.65 | 35.27 | +2.62 | 9/9 |
| Full SSIM ↑ | 0.927 | 0.933 | +0.006 | 5/9 |
| Full LPIPS ↓ | 0.049 | 0.050 | +0.001 | 3/9 |
| Object PSNR ↑ | 36.45 | 38.53 | +2.08 | 7/9 |
| Object SSIM ↑ | 0.965 | 0.967 | +0.001 | 3/9 |
| Object LPIPS ↓ | 0.024 | 0.029 | +0.005 | 2/9 |
| Mask IoU ↑ | 0.844 | 0.668 | -0.176 | 0/9 |
| Chamfer L1 ↓ | 0.0108 | 0.0166 | +0.0058 | 0/9 |
| Tracking Error ↓ | 0.0178 | 0.0189 | +0.0012 | 4/9 |

Per-case appearance metrics:

| Case | Base full PSNR/SSIM/LPIPS | Mesh full PSNR/SSIM/LPIPS | Base object PSNR/SSIM/LPIPS | Mesh object PSNR/SSIM/LPIPS |
|---|---:|---:|---:|---:|
| `weird_package` | 30.42/0.934/0.047 | 34.43/0.948/0.032 | 32.24/0.974/0.023 | 37.06/0.985/0.015 |
| `single_lift_cloth` | 29.78/0.913/0.058 | 35.23/0.949/0.033 | 30.90/0.944/0.043 | 38.01/0.979/0.018 |
| `single_lift_cloth_1` | 34.55/0.946/0.040 | 35.86/0.944/0.043 | 38.33/0.983/0.011 | 40.02/0.979/0.019 |
| `single_lift_cloth_3` | 31.22/0.894/0.072 | 33.66/0.910/0.075 | 33.96/0.930/0.049 | 35.88/0.942/0.054 |
| `single_lift_cloth_4` | 32.13/0.935/0.055 | 33.84/0.931/0.065 | 34.07/0.973/0.024 | 36.00/0.967/0.037 |
| `double_lift_cloth_3` | 33.54/0.920/0.052 | 35.90/0.921/0.058 | 37.68/0.955/0.031 | 39.05/0.951/0.040 |
| `single_clift_cloth_1` | 35.24/0.950/0.032 | 36.16/0.942/0.041 | 40.86/0.989/0.006 | 40.20/0.977/0.018 |
| `single_clift_cloth_3` | 32.63/0.909/0.041 | 35.23/0.902/0.062 | 38.16/0.948/0.019 | 37.67/0.933/0.043 |
| `double_lift_cloth_1` | 34.32/0.944/0.040 | 37.11/0.948/0.039 | 41.86/0.990/0.008 | 42.89/0.986/0.014 |

Per-case mask and geometry metrics:

| Case | Base IoU | Mesh IoU | Base Chamfer | Mesh Chamfer | Base tracking | Mesh tracking |
|---|---:|---:|---:|---:|---:|---:|
| `weird_package` | 0.694 | 0.419 | 0.0205 | 0.0541 | 0.0183 | 0.0238 |
| `single_lift_cloth` | 0.538 | 0.182 | 0.0343 | 0.0448 | 0.0486 | 0.0533 |
| `single_lift_cloth_1` | 0.844 | 0.641 | 0.0080 | 0.0088 | 0.0126 | 0.0124 |
| `single_lift_cloth_3` | 0.877 | 0.735 | 0.0073 | 0.0079 | 0.0204 | 0.0205 |
| `single_lift_cloth_4` | 0.802 | 0.581 | 0.0115 | 0.0128 | 0.0360 | 0.0356 |
| `double_lift_cloth_3` | 0.971 | 0.821 | 0.0034 | 0.0067 | 0.0071 | 0.0081 |
| `single_clift_cloth_1` | 0.972 | 0.913 | 0.0041 | 0.0043 | 0.0070 | 0.0069 |
| `single_clift_cloth_3` | 0.971 | 0.927 | 0.0037 | 0.0040 | 0.0066 | 0.0061 |
| `double_lift_cloth_1` | 0.929 | 0.791 | 0.0044 | 0.0058 | 0.0035 | 0.0038 |

Visible-point mesh-surfels wins:

| Metric group | Winning cases |
|---|---|
| Full PSNR | `weird_package`, `single_lift_cloth`, `single_lift_cloth_1`, `single_lift_cloth_3`, `single_lift_cloth_4`, `double_lift_cloth_3`, `single_clift_cloth_1`, `single_clift_cloth_3`, `double_lift_cloth_1` |
| Full SSIM | `weird_package`, `single_lift_cloth`, `single_lift_cloth_3`, `double_lift_cloth_3`, `double_lift_cloth_1` |
| Full LPIPS | `weird_package`, `single_lift_cloth`, `double_lift_cloth_1` |
| Object PSNR | `weird_package`, `single_lift_cloth`, `single_lift_cloth_1`, `single_lift_cloth_3`, `single_lift_cloth_4`, `double_lift_cloth_3`, `double_lift_cloth_1` |
| Object SSIM | `weird_package`, `single_lift_cloth`, `single_lift_cloth_3` |
| Object LPIPS | `weird_package`, `single_lift_cloth` |
| Tracking error | `single_lift_cloth_1`, `single_lift_cloth_4`, `single_clift_cloth_1`, `single_clift_cloth_3` |
| Mask IoU and Chamfer | no wins in this 9-case set |

Available visible-point mesh cases:

```text
weird_package
single_lift_cloth
single_lift_cloth_1
single_lift_cloth_3
single_lift_cloth_4
double_lift_cloth_3
single_clift_cloth_1
single_clift_cloth_3
double_lift_cloth_1
```
