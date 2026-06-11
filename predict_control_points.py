import json
import os
import pickle
import re
from argparse import ArgumentParser

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


def sanitize_tag(tag):
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag.strip()).strip("._-")
    if not tag:
        raise ValueError("tag became empty after sanitization")
    return tag


def compute_split(frame_len, split_ratio=None, train_start=None, train_end=None):
    if train_start is None:
        if split_ratio is None:
            raise ValueError("Provide either --train_start or --split_ratio")
        if not 0.0 < split_ratio < 1.0:
            raise ValueError(f"--split_ratio must be in (0, 1), got {split_ratio}")
        train_start = int(frame_len * split_ratio)
    if train_end is None:
        train_end = frame_len
    train_start = int(np.clip(train_start, 0, frame_len - 1))
    train_end = int(np.clip(train_end, train_start + 1, frame_len))
    return train_start, train_end


def predict_constant_position(controller_points, train_start):
    pred = controller_points.copy()
    pred[:train_start] = controller_points[train_start][None, :, :]
    return pred


def predict_constant_velocity(controller_points, train_start, context_frames):
    pred = controller_points.copy()
    if train_start + 1 >= len(controller_points):
        return predict_constant_position(controller_points, train_start)

    hi = min(len(controller_points), train_start + max(2, context_frames))
    velocity = np.diff(controller_points[train_start:hi], axis=0).mean(axis=0)
    offsets = (train_start - np.arange(train_start, dtype=np.float64))[:, None, None]
    pred[:train_start] = controller_points[train_start][None, :, :] - offsets * velocity[None, :, :]
    return pred


def predict_linear_fit(controller_points, train_start, train_end, context_frames):
    pred = controller_points.copy()
    hi = min(train_end, train_start + max(2, context_frames))
    train_frames = np.arange(train_start, hi, dtype=np.float64)
    if len(train_frames) < 2:
        return predict_constant_position(controller_points, train_start)

    centered_t = train_frames - float(train_start)
    y = controller_points[train_start:hi]
    t_mean = centered_t.mean()
    y_mean = y.mean(axis=0)
    denom = np.sum((centered_t - t_mean) ** 2)
    if denom <= 1e-12:
        return predict_constant_position(controller_points, train_start)
    slope = np.sum((centered_t[:, None, None] - t_mean) * (y - y_mean), axis=0) / denom
    intercept = y_mean - slope * t_mean

    target_t = np.arange(train_start, dtype=np.float64) - float(train_start)
    pred[:train_start] = intercept[None, :, :] + target_t[:, None, None] * slope[None, :, :]
    return pred


def to_delta_motion(controller_points, train_start):
    anchor = controller_points[train_start].copy()
    return controller_points - anchor[None, :, :], anchor


def from_delta_motion(delta_points, anchor):
    return delta_points + anchor[None, :, :]


def predict_delta_constant_velocity(controller_points, train_start, context_frames):
    delta_points, anchor = to_delta_motion(controller_points, train_start)
    pred_delta = predict_constant_velocity(delta_points, train_start, context_frames)
    return from_delta_motion(pred_delta, anchor)


def predict_delta_linear_fit(controller_points, train_start, train_end, context_frames):
    delta_points, anchor = to_delta_motion(controller_points, train_start)
    pred_delta = predict_linear_fit(
        delta_points, train_start, train_end, context_frames
    )
    return from_delta_motion(pred_delta, anchor)


def predict_oracle_noise(controller_points, train_start, noise_std, seed, noise_mode):
    pred = controller_points.copy()
    if train_start <= 0 or noise_std <= 0:
        return pred, {
            "noise_std": float(noise_std),
            "noise_mode": noise_mode,
            "seed": int(seed),
            "applied_frames": int(max(train_start, 0)),
        }

    rng = np.random.default_rng(seed)
    target = controller_points[:train_start]
    if noise_mode == "per_point":
        noise = rng.normal(0.0, noise_std, size=target.shape)
    elif noise_mode == "global_translation":
        noise = rng.normal(0.0, noise_std, size=(train_start, 1, 3))
    elif noise_mode == "temporally_constant":
        noise = rng.normal(0.0, noise_std, size=(1, target.shape[1], 3))
    else:
        raise ValueError(f"Unsupported oracle noise mode: {noise_mode}")
    pred[:train_start] = target + noise.astype(np.float32)
    return pred, {
        "noise_std": float(noise_std),
        "noise_mode": noise_mode,
        "seed": int(seed),
        "applied_frames": int(train_start),
    }


class RecurrentBackwardPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, kind):
        super().__init__()
        rnn_cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class TransformerBackwardPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, context_frames):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, context_frames, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        h = self.input_proj(x) + self.pos_embed[:, : x.shape[1]]
        h = self.encoder(h)
        return self.head(h[:, 0])


def make_backward_windows(controller_points, train_start, train_end, context_frames):
    xs = []
    ys = []
    last_input_start = train_end - context_frames
    for first_idx in range(train_start + 1, last_input_start + 1):
        xs.append(controller_points[first_idx : first_idx + context_frames])
        ys.append(controller_points[first_idx - 1])
    if not xs:
        return None, None
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def make_delta_backward_windows(controller_points, train_start, train_end, context_frames):
    xs = []
    ys = []
    last_input_start = train_end - context_frames
    for first_idx in range(train_start + 1, last_input_start + 1):
        anchor = controller_points[first_idx]
        xs.append(controller_points[first_idx : first_idx + context_frames] - anchor[None, :, :])
        ys.append(controller_points[first_idx - 1] - anchor)
    if not xs:
        return None, None
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def predict_neural_backward(
    controller_points,
    train_start,
    train_end,
    context_frames,
    method,
    epochs,
    hidden_dim,
    num_layers,
    num_heads,
    lr,
    seed,
    device_name,
    representation="absolute",
):
    if torch is None:
        raise ImportError("PyTorch is required for gru/lstm/transformer methods")

    context_frames = max(2, int(context_frames))
    if representation == "delta":
        x_train, y_train = make_delta_backward_windows(
            controller_points, train_start, train_end, context_frames
        )
    else:
        x_train, y_train = make_backward_windows(
            controller_points, train_start, train_end, context_frames
        )
    if x_train is None:
        return predict_constant_velocity(controller_points, train_start, context_frames), {
            "fallback": "constant_velocity",
            "reason": "not enough training frames for neural windows",
            "representation": representation,
        }

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(
        device_name
        if device_name != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    shape = controller_points.shape
    input_dim = shape[1] * shape[2]
    train_flat = np.concatenate(
        [x_train.reshape(-1, input_dim), y_train.reshape(-1, input_dim)], axis=0
    )
    mean = train_flat.mean(axis=0, keepdims=True)
    std = train_flat.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)

    x_norm = ((x_train.reshape(x_train.shape[0], context_frames, input_dim) - mean) / std)
    y_norm = ((y_train.reshape(y_train.shape[0], input_dim) - mean) / std)

    x_tensor = torch.tensor(x_norm, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_norm, dtype=torch.float32, device=device)

    if method in {"gru", "lstm"}:
        model = RecurrentBackwardPredictor(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            kind=method,
        )
    else:
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"--hidden_dim ({hidden_dim}) must be divisible by --num_heads ({num_heads})"
            )
        model = TransformerBackwardPredictor(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            context_frames=context_frames,
        )
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    final_loss = None
    for _ in range(int(epochs)):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_tensor), y_tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.detach().cpu())

    pred = controller_points.copy()
    model.eval()
    with torch.no_grad():
        for frame_idx in range(train_start - 1, -1, -1):
            window = pred[frame_idx + 1 : frame_idx + 1 + context_frames]
            if len(window) < context_frames:
                pad = np.repeat(window[-1][None, :, :], context_frames - len(window), axis=0)
                window = np.concatenate([window, pad], axis=0)
            anchor = window[0].copy()
            if representation == "delta":
                window = window - anchor[None, :, :]
            window_flat = window.reshape(1, context_frames, input_dim)
            window_norm = (window_flat - mean) / std
            out_norm = model(
                torch.tensor(window_norm, dtype=torch.float32, device=device)
            )
            out = out_norm.detach().cpu().numpy() * std + mean
            out = out.reshape(shape[1], shape[2])
            if representation == "delta":
                out = out + anchor
            pred[frame_idx] = out

    metadata = {
        "fallback": None,
        "train_windows": int(x_train.shape[0]),
        "train_loss": final_loss,
        "device": str(device),
        "hidden_dim": int(hidden_dim),
        "num_layers": int(num_layers),
        "num_heads": int(num_heads) if method == "transformer" else None,
        "epochs": int(epochs),
        "learning_rate": float(lr),
        "representation": representation,
    }
    return pred, metadata


def main():
    parser = ArgumentParser(
        description="Predict controller trajectories for inference-time control ablations."
    )
    parser.add_argument("--base_path", type=str, required=True)
    parser.add_argument("--case_name", type=str, required=True)
    parser.add_argument(
        "--method",
        type=str,
        default="constant_velocity",
        choices=[
            "gt",
            "constant_position",
            "constant_velocity",
            "linear_fit",
            "delta_constant_velocity",
            "delta_linear_fit",
            "oracle_noise",
            "gru",
            "lstm",
            "transformer",
            "delta_gru",
            "delta_lstm",
            "delta_transformer",
        ],
    )
    parser.add_argument("--split_ratio", type=float, default=None)
    parser.add_argument("--train_start", type=int, default=None)
    parser.add_argument("--train_end", type=int, default=None)
    parser.add_argument(
        "--context_frames",
        type=int,
        default=8,
        help="Number of training frames after train_start used to estimate motion.",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--oracle_noise_std",
        type=float,
        default=0.0,
        help="Std-dev of coordinate noise for oracle_noise, in the dataset's 3D units.",
    )
    parser.add_argument(
        "--oracle_noise_mode",
        type=str,
        default="per_point",
        choices=["per_point", "global_translation", "temporally_constant"],
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for neural predictors: auto, cpu, cuda, cuda:0, etc.",
    )
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    data_path = os.path.join(args.base_path, args.case_name, "final_data.pkl")
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    if "controller_points" not in data:
        raise KeyError(f"{data_path} does not contain controller_points")

    controller_points = np.asarray(data["controller_points"], dtype=np.float32)
    frame_len = controller_points.shape[0]
    train_start, train_end = compute_split(
        frame_len,
        split_ratio=args.split_ratio,
        train_start=args.train_start,
        train_end=args.train_end,
    )

    predictor_metadata = {}
    if args.method == "gt":
        predicted = controller_points.copy()
    elif args.method == "constant_position":
        predicted = predict_constant_position(controller_points, train_start)
    elif args.method == "constant_velocity":
        predicted = predict_constant_velocity(
            controller_points, train_start, args.context_frames
        )
    elif args.method == "linear_fit":
        predicted = predict_linear_fit(
            controller_points, train_start, train_end, args.context_frames
        )
    elif args.method == "delta_constant_velocity":
        predicted = predict_delta_constant_velocity(
            controller_points, train_start, args.context_frames
        )
        predictor_metadata = {"representation": "delta"}
    elif args.method == "delta_linear_fit":
        predicted = predict_delta_linear_fit(
            controller_points, train_start, train_end, args.context_frames
        )
        predictor_metadata = {"representation": "delta"}
    elif args.method == "oracle_noise":
        predicted, predictor_metadata = predict_oracle_noise(
            controller_points=controller_points,
            train_start=train_start,
            noise_std=args.oracle_noise_std,
            seed=args.seed,
            noise_mode=args.oracle_noise_mode,
        )
    elif args.method in {
        "gru",
        "lstm",
        "transformer",
        "delta_gru",
        "delta_lstm",
        "delta_transformer",
    }:
        base_method = args.method.replace("delta_", "")
        representation = "delta" if args.method.startswith("delta_") else "absolute"
        predicted, predictor_metadata = predict_neural_backward(
            controller_points=controller_points,
            train_start=train_start,
            train_end=train_end,
            context_frames=args.context_frames,
            method=base_method,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            lr=args.lr,
            seed=args.seed,
            device_name=args.device,
            representation=representation,
        )
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    # Keep the observed/training interval exact. The ablation only changes the
    # test/backward-control interval before train_start.
    predicted[train_start:train_end] = controller_points[train_start:train_end]

    tag = sanitize_tag(args.tag) if args.tag else sanitize_tag(f"predctrl_{args.method}")
    payload = {
        "case_name": args.case_name,
        "method": args.method,
        "tag": tag,
        "train_start": int(train_start),
        "train_end": int(train_end),
        "frame_len": int(frame_len),
        "context_frames": int(args.context_frames),
        "predictor_metadata": predictor_metadata,
        "controller_points": predicted,
        "gt_controller_points": controller_points,
    }

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "wb") as f:
        pickle.dump(payload, f)

    meta_path = os.path.splitext(args.output_path)[0] + ".json"
    changed = predicted[:train_start] - controller_points[:train_start]
    metadata = {
        "case_name": args.case_name,
        "method": args.method,
        "tag": tag,
        "train_start": int(train_start),
        "train_end": int(train_end),
        "frame_len": int(frame_len),
        "context_frames": int(args.context_frames),
        "predictor_metadata": predictor_metadata,
        "output_path": args.output_path,
        "mean_abs_control_error_before_train": float(np.mean(np.abs(changed)))
        if changed.size
        else 0.0,
        "max_abs_control_error_before_train": float(np.max(np.abs(changed)))
        if changed.size
        else 0.0,
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    print(args.output_path)


if __name__ == "__main__":
    main()
