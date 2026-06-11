# Rewind: Predicting and Rendering Past Object States with PhysTwin

[Poster / Project Page](https://rewind-beryl.vercel.app/) | [Experiment Metrics](EXPERIMENT_METRICS.md) | [Original PhysTwin](https://github.com/Jianghanxiao/PhysTwin)

## Overview

Rewind extends PhysTwin from forward deformable-object manipulation to reverse-frame reconstruction. Given a later observed object state, we initialize a trained PhysTwin at that frame, roll the physical model backward using oracle or predicted controller motion, render earlier frames, and compare the result against the ground-truth video.

Backward deformable simulation is not uniquely reversible from video alone: contact, damping, friction, hidden forces, and controller motion are all ambiguous. Instead of assuming a fully reversible simulator, Rewind formulates past-frame reconstruction as controlled inverse physical rollout.

Main additions:

- Reliable backward PhysTwin inference with tagged train/test splits.
- Split-based evaluation for `30/70`, `50/50`, and `70/30` settings.
- Control-point prediction with constant velocity, GRU, LSTM, Transformer, oracle-noise, and delta-motion variants.
- Dense mesh and MAtCha-style surfel rendering as an explicit surface-based appearance path.
- Gradio visualization for both original 3D Gaussian rendering and mesh/surfel rendering.

## Environment Installation

Install the base PhysTwin environment first by following the official setup instructions:

```text
https://github.com/Jianghanxiao/PhysTwin
```

After the PhysTwin environment is working, install the additional packages used by Rewind:

```bash
pip install numba trimesh open3d scipy scikit-learn opencv-python imageio imageio-ffmpeg pillow
```

For mesh/MAtCha surfel experiments, this repository vendors the modified MAtCha source under `MAtCha/`. Create the separate `matcha` environment by following the official MAtCha setup instructions and the vendored README:

- Official MAtCha repository: https://github.com/Anttwo/MAtCha
- Local vendored README: `MAtCha/README.md`

The current best Rewind mesh pipeline uses the MAtCha environment and 2DGS/surfel rasterization code, but it does not require MASt3R or Depth-Anything checkpoints because it starts from the PhysTwin dataset mesh or visible object points. Those checkpoints are only needed if you run the full MAtCha reconstruction path, such as `run_matcha_reconstruction.sh`. To prepare that full reconstruction path, download the checkpoints with:

```bash
cd MAtCha
python download_checkpoints.py
cd ..
```

Keep the full MAtCha dependencies in the `matcha` environment rather than mixing them into `phystwin`.

The commands below assume CUDA 12.1 and a PhysTwin environment named `phystwin`. Adjust paths for your machine:

```bash
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=/usr/local/cuda-12.1/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/root/miniconda3/envs/phystwin/lib:/root/miniconda3/envs/phystwin/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
```

If you do not activate the `phystwin` environment directly, pass its Python path with:

```bash
PYTHON_BIN=/root/miniconda3/envs/phystwin/bin/python
```

## Download PhysTwin Data

Download the official PhysTwin data into the repository root:

```bash
wget -O data.zip https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main/data.zip && unzip data.zip
wget -O experiments_optimization.zip https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main/experiments_optimization.zip && unzip experiments_optimization.zip
wget -O experiments.zip https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main/experiments.zip && unzip experiments.zip
wget -O gaussian_output.zip https://huggingface.co/datasets/Jianghanxiao/PhysTwin/resolve/main/gaussian_output.zip && unzip gaussian_output.zip
```

For full clean training, `data/` is the required starting point. The downloaded PhysTwin optimization, training, and Gaussian artifacts are useful for inference-only experiments when their split/tag matches the command being run. Rewind-generated outputs are not assumed to be present.

## Split Convention

`SPLIT_RATIO` is the backward initialization fraction:

- `SPLIT_RATIO=0.3`, `EXP_TAG=split30_70`: initialize at 30% of the video.
- `SPLIT_RATIO=0.5`, `EXP_TAG=split50_50`: initialize at 50% of the video.
- `SPLIT_RATIO=0.7`, `EXP_TAG=split70_30`: initialize at 70% of the video.

The pipeline writes `split_<EXP_TAG>.json` automatically for each clean run, so users should not manually edit split files.

Optional dry-run sanity check:

```bash
PYTHON_BIN=/root/miniconda3/envs/phystwin/bin/python \
DRY_RUN=1 \
CASES="double_stretch_zebra" \
SPLIT_RATIO=0.5 \
EXP_TAG=split50_50 \
bash run_all_cases_pipeline.sh
```

## Training and Evaluation

`run_all_cases_pipeline.sh` is the main entry point for 3D Gaussian backward rendering experiments. To limit a command to selected cases, set:

```bash
CASES="double_stretch_zebra single_push_rope"
```

### Ground-Truth Controls With Original 3D Gaussian Rendering

Run the full pipeline for the three split settings:

```bash
SPLIT_RATIO=0.3 EXP_TAG=split30_70 bash run_all_cases_pipeline.sh
SPLIT_RATIO=0.5 EXP_TAG=split50_50 bash run_all_cases_pipeline.sh
SPLIT_RATIO=0.7 EXP_TAG=split70_30 bash run_all_cases_pipeline.sh
```

Each run performs zero-order optimization, first-order warp training, Gaussian export/training, backward inference, debug rendering, and metric evaluation.

If the matching training and Gaussian artifacts already exist, run inference/evaluation only:

```bash
RUN_ZERO_ORDER=0 RUN_FIRST_ORDER=0 RUN_GAUSSIAN_EXPORT=0 RUN_GAUSSIAN_TRAIN=0 RUN_COPY_GAUSSIAN=0 \
SPLIT_RATIO=0.5 EXP_TAG=split50_50 bash run_all_cases_pipeline.sh
```

### Absolute Control Prediction

These runs reuse an already trained PhysTwin/Gaussian setup and replace ground-truth controller trajectories with predicted controller trajectories.

```bash
for method in constant_velocity gru lstm transformer; do
  RUN_ZERO_ORDER=0 RUN_FIRST_ORDER=0 RUN_GAUSSIAN_EXPORT=0 RUN_GAUSSIAN_TRAIN=0 RUN_COPY_GAUSSIAN=0 \
  PREDICT_CONTROLS=1 CONTROL_PRED_METHOD=$method CONTROL_PRED_TAG=predctrl_$method \
  SPLIT_RATIO=0.5 EXP_TAG=split50_50 bash run_all_cases_pipeline.sh
done
```

Outputs are tagged with names such as `backward_split50_50_predctrl_lstm.mp4`.

### Delta-Motion Control Prediction

Run delta-motion variants:

```bash
SPLIT_RATIO=0.5 EXP_TAG=split50_50 \
DELTA_METHODS="delta_constant_velocity delta_gru delta_lstm delta_transformer" \
bash run_delta_motion_prediction.sh
```

### Oracle-Noise Sensitivity

Add controlled noise to oracle controller trajectories:

```bash
SPLIT_RATIO=0.5 EXP_TAG=split50_50 \
ORACLE_NOISE_STDS="0.001 0.003 0.005 0.010 0.020" \
ORACLE_NOISE_MODE=per_point \
bash run_oracle_noise_study.sh
```

## Mesh / MAtCha Surfel Rendering

Mesh/surfel rendering requires a trained PhysTwin trajectory first, usually:

```text
experiments/<case>/inference/backward_split50_50.pkl
```

### Dense Dataset-Mesh Prior

This is the current best dataset-mesh setting. It densifies the dataset mesh, builds mesh-attached surfels, optimizes surfel colors at the initialization frame, renders the PhysTwin-deformed surfels, and evaluates the resulting video.

```bash
PYTHON_BIN=/root/miniconda3/envs/phystwin/bin/python \
MATCHA_RENDER_PYTHON_BIN=/root/miniconda3/envs/phystwin/bin/python \
MATCHA_ENV=matcha \
SPLIT_RATIO=0.5 \
EXP_TAG=split50_50 \
GT_MATCHA_TAG=split50_50_gtmesh_densefit8x_fixedalpha \
MATCHA_PRIOR_MODE=dense_fit \
MATCHA_DENSE_FACE_MULTIPLIER=8 \
SURFEL_BARY_LEVEL=4 \
SURFEL_NORMALIZED_SCALE=0.36 \
SURFEL_OPACITY=0.98 \
SURFEL_OPT_ITERS=3000 \
SURFEL_OPT_OPACITY=0 \
SURFEL_OPT_SCALE=0 \
SURFEL_SMOOTH_NORMALS=1 \
SURFEL_MESH_MASK_BACKEND=cuda \
RUN_RENDER=1 \
RUN_EVAL=1 \
CASES="<space-separated cases with dataset meshes>" \
bash run_gt_mesh_matcha_training.sh
```

### Visible-Point Mesh Prior

For cases without `shape/matching/final_mesh.glb`, this mode builds a visible-surface mesh from tracked object points.

```bash
PYTHON_BIN=/root/miniconda3/envs/phystwin/bin/python \
MATCHA_RENDER_PYTHON_BIN=/root/miniconda3/envs/phystwin/bin/python \
MATCHA_ENV=matcha \
SPLIT_RATIO=0.5 \
EXP_TAG=split50_50 \
GT_MATCHA_TAG=split50_50_visiblepoints_fixedalpha \
MATCHA_PRIOR_MODE=visible_points \
SURFEL_BARY_LEVEL=4 \
SURFEL_NORMALIZED_SCALE=0.36 \
SURFEL_OPACITY=0.98 \
SURFEL_OPT_ITERS=3000 \
SURFEL_OPT_OPACITY=0 \
SURFEL_OPT_SCALE=0 \
SURFEL_SMOOTH_NORMALS=1 \
SURFEL_MESH_MASK_BACKEND=cuda \
RUN_RENDER=1 \
RUN_EVAL=1 \
CASES="<space-separated cases without final_mesh.glb>" \
bash run_gt_mesh_matcha_training.sh
```

## Interactive Visualization With Gradio

### Original 3D Gaussian Renderer

```bash
python interactive_playground_gradio.py \
  --case_name double_stretch_zebra \
  --exp_tag split50_50 \
  --render_mode gaussian \
  --n_ctrl_parts 2 \
  --inv_ctrl \
  --server_port 7860 \
  --share
```

### Mesh / MAtCha Surfel Renderer

```bash
python interactive_playground_gradio.py \
  --case_name double_stretch_zebra \
  --exp_tag split50_50 \
  --render_mode surfel \
  --n_ctrl_parts 2 \
  --inv_ctrl \
  --server_port 7860 \
  --share
```

`--exp_tag` must match the trained split. Surfel mode requires prepared mesh/surfel artifacts from `run_gt_mesh_matcha_training.sh`. Omit `--share` for local-only Gradio.

## Outputs

Main 3D Gaussian backward-rendering outputs:

```text
experiments/<case>/inference/backward_<tag>.mp4
experiments/<case>/inference/backward_<tag>_debug.mp4
experiments/<case>/inference/backward_<tag>.pkl
experiments/<case>/inference/backward_metrics_<tag>.json
experiments/<case>/inference/backward_metrics_<tag>.txt
```

Main mesh/surfel outputs:

```text
experiments/<case>/inference/gtmesh_matcha_<tag>.mp4
experiments/<case>/inference/gtmesh_matcha_<tag>_debug.mp4
experiments/<case>/inference/gtmesh_matcha_<tag>.pkl
experiments/<case>/inference/metrics_gtmesh_matcha_<tag>.json
experiments/<case>/inference/metrics_gtmesh_matcha_<tag>.txt
```

Common tags:

- `split30_70`, `split50_50`, `split70_30`
- `split50_50_predctrl_lstm`, `split50_50_predctrl_gru`, `split50_50_predctrl_transformer`
- `split50_50_oracle_noise_std0p01_per_point`
- `split50_50_gtmesh_densefit8x_fixedalpha`
- `split50_50_visiblepoints_fixedalpha`

## Citation

If you use this repository, please cite PhysTwin:

```bibtex
@article{jiang2025phystwin,
    title={PhysTwin: Physics-Informed Reconstruction and Simulation of Deformable Objects from Videos},
    author={Jiang, Hanxiao and Hsu, Hao-Yu and Zhang, Kaifeng and Yu, Hsin-Ni and Wang, Shenlong and Li, Yunzhu},
    journal={ICCV},
    year={2025}
}
```

If you use the MAtCha-based mesh/surfel renderer, please also cite MAtCha:

```bibtex
@article{guedon2025matcha,
    title={MAtCha Gaussians: Atlas of Charts for High-Quality Geometry and Photorealism From Sparse Views},
    author={Gu{\'e}don, Antoine and Ichikawa, Tomoki and Yamashita, Kohei and Nishino, Ko},
    journal={CVPR},
    year={2025}
}
```

The surfel renderer builds on 2D Gaussian Splatting:

```bibtex
@inproceedings{Huang2DGS2024,
    title={2D Gaussian Splatting for Geometrically Accurate Radiance Fields},
    author={Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
    publisher={Association for Computing Machinery},
    booktitle={SIGGRAPH 2024 Conference Papers},
    year={2024},
    doi={10.1145/3641519.3657428}
}
```
