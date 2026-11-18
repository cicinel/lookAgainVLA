"""Align feedback-horizon conflict with the camera frames of one episode.

Writes three views of the same probes:

- conflict_alignment.mp4 plays the episode. The left frame is the current
  observation. The right frame is where that observation's conflict peak says
  to look again. The curve and the timeline use absolute episode time.
- conflict_timeline.png is the whole episode at once: gripper motion, detected
  gripper changes, and every proposed cut.
- conflict_probes.jsonl stores each probe.

This does not change ACT's training loss. It is a diagnostic.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detr"))

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def _cuda(self, device=None):
    return self.to(DEVICE)


torch.nn.Module.cuda = _cuda
torch.Tensor.cuda = _cuda

from feedback_horizon import probe_policy
from policy import ACTPolicy
from utils import EpisodicDataset, get_norm_stats


def load_episode(dataset_dir, episode_idx):
    import h5py

    path = os.path.join(dataset_dir, f"episode_{episode_idx}.hdf5")
    with h5py.File(path, "r") as root:
        qpos = root["/observations/qpos"][()]
        images = root["/observations/images/top"][()]
        action = root["/action"][()]
    return qpos, images, action


def gripper_events(qpos, threshold=0.08):
    """Times where either gripper command jumps. Those are the phase changes."""
    signal = qpos[:, [6, 13]]
    delta = np.abs(np.diff(signal, axis=0)).max(axis=1)
    times = np.flatnonzero(delta > threshold) + 1
    # Collapse runs of consecutive jumps into one event.
    if len(times) == 0:
        return np.array([], dtype=int)
    groups = np.split(times, np.flatnonzero(np.diff(times) > 3) + 1)
    return np.array([int(group[0]) for group in groups], dtype=int)


def resize_batch(image, size):
    if size is None:
        return image
    return torch.nn.functional.interpolate(
        image, size=size, mode="bilinear", align_corners=False)


def fit_policy(policy, dataset, steps, batch_size, image_size, seed):
    rng = np.random.default_rng(seed)
    optimizer = policy.configure_optimizers()
    policy.train()
    episode_len = dataset.get_window(int(dataset.episode_ids[0]), 0)[2].shape[0]
    last_loss = None
    for step in range(steps):
        images, qpos, actions, pads = [], [], [], []
        for _ in range(batch_size):
            start = int(rng.integers(0, episode_len))
            image, q, action, is_pad, _, _ = dataset.get_window(int(dataset.episode_ids[0]), start)
            images.append(resize_batch(image, image_size))
            qpos.append(q)
            actions.append(action)
            pads.append(is_pad)
        image = torch.stack(images).to(DEVICE)
        q = torch.stack(qpos).to(DEVICE)
        action = torch.stack(actions).to(DEVICE)
        is_pad = torch.stack(pads).to(DEVICE)
        loss = policy(q, image, action, is_pad)["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        if step % 10 == 0 or step == steps - 1:
            print(f"fit step {step}: loss {last_loss:.3f}")
    return last_loss


def probe_episode(policy, dataset, episode_id, stride, chunk_size, image_size, window, threshold):
    episode_len = dataset.get_window(episode_id, 0)[2].shape[0]
    starts = list(range(0, max(episode_len - window * 2, 1), stride))
    probes = []
    for start in starts:
        image, qpos, action, is_pad, _, start_ts = dataset.get_window(episode_id, start)
        image = resize_batch(image, image_size).unsqueeze(0).to(DEVICE)
        qpos = qpos.unsqueeze(0).to(DEVICE)
        action = action.unsqueeze(0).to(DEVICE)
        is_pad = is_pad.unsqueeze(0).to(DEVICE)
        record = probe_policy(policy, qpos, image, action, is_pad, window, threshold)
        # Only the chunk the policy actually predicts can host a boundary.
        record["conflict"] = record["conflict"][:chunk_size]
        if record["K"] is not None and record["K"] > chunk_size:
            record["K"] = None
        record["start_ts"] = int(start_ts)
        record["cut_ts"] = None if record["K"] is None else int(start_ts + record["K"])
        probes.append(record)
        print(f"t={start_ts:3d}  K={record['K']}  cut={record['cut_ts']}")
    return probes


def nearest_distance(cuts, events):
    if len(cuts) == 0 or len(events) == 0:
        return None
    distances = [min(abs(int(cut) - int(event)) for event in events) for cut in cuts]
    return float(np.mean(distances))


def random_baseline(cuts, events, episode_len, repeats, seed):
    if len(cuts) == 0 or len(events) == 0:
        return None
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        fake = rng.integers(0, episode_len, size=len(cuts))
        scores.append(nearest_distance(fake, events))
    return float(np.mean(scores))


def fig_to_bgr(fig):
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def render_curve(conflict, start_ts, cut_ts, width, height):
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    xs, ys = [], []
    for offset, value in enumerate(conflict):
        if value is None:
            continue
        xs.append(start_ts + offset + 1)
        ys.append(value)
    if xs:
        ax.plot(xs, ys, color="black", linewidth=1.5)
    if cut_ts is not None:
        ax.axvline(cut_ts, color="crimson", linestyle="--", linewidth=1.5, label=f"look again at {cut_ts}")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("conflict")
    ax.set_xlabel("episode time")
    ax.set_title(f"chunk starting at t={start_ts}")
    fig.tight_layout()
    image = fig_to_bgr(fig)
    plt.close(fig)
    return cv2.resize(image, (width, height))


def render_timeline(episode_len, gripper, events, probes, width, height):
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    time = np.arange(len(gripper))
    ax.plot(time, gripper, color="steelblue", linewidth=1.2, label="right gripper")
    for event in events:
        ax.axvline(event, color="steelblue", alpha=0.35, linewidth=2)
    cuts = [probe["cut_ts"] for probe in probes if probe["cut_ts"] is not None]
    if cuts:
        ax.scatter(cuts, np.full(len(cuts), np.nanmax(gripper) * 0.95), color="crimson", s=18, zorder=3, label="proposed cut")
    ax.set_xlim(0, episode_len - 1)
    ax.set_xlabel("episode time")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("gripper changes (blue) and conflict cuts (red)")
    fig.tight_layout()
    image = fig_to_bgr(fig)
    plt.close(fig)
    return cv2.resize(image, (width, height))


def save_timeline_png(path, episode_len, qpos, events, probes):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    time = np.arange(len(qpos))
    axes[0].plot(time, qpos[:, 13], label="right gripper")
    axes[0].plot(time, qpos[:, 6], label="left gripper", alpha=0.7)
    for event in events:
        axes[0].axvline(event, color="steelblue", alpha=0.4)
    cuts = [probe["cut_ts"] for probe in probes if probe["cut_ts"] is not None]
    for cut in cuts:
        axes[0].axvline(cut, color="crimson", alpha=0.35, linestyle="--")
    axes[0].legend(loc="upper right")
    axes[0].set_ylabel("gripper command")
    axes[0].set_title("Blue solid lines: gripper changes. Red dashed lines: conflict cuts.")

    heat = np.full(episode_len, np.nan)
    counts = np.zeros(episode_len)
    total = np.zeros(episode_len)
    for probe in probes:
        for offset, value in enumerate(probe["conflict"]):
            if value is None:
                continue
            index = probe["start_ts"] + offset + 1
            if index >= episode_len:
                continue
            total[index] += value
            counts[index] += 1
    valid = counts > 0
    heat[valid] = total[valid] / counts[valid]
    axes[1].plot(np.arange(episode_len), heat, color="black")
    axes[1].scatter(cuts, np.ones(len(cuts)) * np.nanmax(heat) if cuts else [], color="crimson", s=18)
    axes[1].set_ylabel("mean conflict")
    axes[1].set_xlabel("episode time")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def active_probe(probes, t):
    chosen = probes[0]
    for probe in probes:
        if probe["start_ts"] <= t:
            chosen = probe
        else:
            break
    return chosen


def write_video(path, images, probes, timeline, fps):
    frame_h, frame_w = 360, 480
    curve_h = 220
    time_h = 180
    panel_w = frame_w * 2
    out_h = frame_h + curve_h + time_h
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (panel_w, out_h))
    curves = {
        probe["start_ts"]: render_curve(probe["conflict"], probe["start_ts"], probe["cut_ts"], panel_w, curve_h)
        for probe in probes
    }
    timeline = cv2.resize(timeline, (panel_w, time_h))
    for t in range(0, len(images), max(len(images) // 80, 1)):
        probe = active_probe(probes, t)
        left = cv2.resize(images[t][:, :, ::-1], (frame_w, frame_h))
        cut = probe["cut_ts"]
        if cut is not None and cut < len(images):
            right = cv2.resize(images[cut][:, :, ::-1], (frame_w, frame_h))
            cv2.putText(right, f"look again t={cut}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            right = np.zeros_like(left)
            cv2.putText(right, "no boundary", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(left, f"now t={t}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if cut is not None and abs(t - cut) <= 2:
            cv2.rectangle(left, (2, 2), (frame_w - 3, frame_h - 3), (0, 0, 255), 4)
        cursor = timeline.copy()
        x = int(t / max(len(images) - 1, 1) * (panel_w - 1))
        cv2.line(cursor, (x, 0), (x, time_h - 1), (0, 220, 255), 2)
        panel = np.vstack([np.hstack([left, right]), curves[probe["start_ts"]], cursor])
        writer.write(panel)
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--episode_idx", type=int, default=0)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--chunk_size", type=int, default=40)
    parser.add_argument("--fit_steps", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--image_height", type=int, default=240)
    parser.add_argument("--image_width", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    image_size = (args.image_height, args.image_width)
    qpos, images, _ = load_episode(args.dataset_dir, args.episode_idx)
    events = gripper_events(qpos)
    print(f"gripper events at {events.tolist()}")

    norm_stats = get_norm_stats(args.dataset_dir, args.episode_idx + 1)
    dataset = EpisodicDataset([args.episode_idx], args.dataset_dir, ["top"], norm_stats)
    # ACT's builder parses process arguments before applying the override dict.
    sys.argv = [
        "visualize_conflict.py",
        "--ckpt_dir", args.out_dir,
        "--policy_class", "ACT",
        "--task_name", "sim_transfer_cube_scripted",
        "--seed", str(args.seed),
        "--num_epochs", "1",
        "--kl_weight", "10",
        "--chunk_size", str(args.chunk_size),
        "--hidden_dim", "256",
        "--dim_feedforward", "1024",
    ]
    policy = ACTPolicy({
        "lr": 1e-4,
        "num_queries": args.chunk_size,
        "kl_weight": 10,
        "hidden_dim": 256,
        "dim_feedforward": 1024,
        "lr_backbone": 1e-5,
        "backbone": "resnet18",
        "enc_layers": 4,
        "dec_layers": 1,
        "nheads": 8,
        "camera_names": ["top"],
    })
    policy.to(DEVICE)
    if args.fit_steps > 0:
        final_loss = fit_policy(policy, dataset, args.fit_steps, args.batch_size, image_size, args.seed)
    else:
        final_loss = None

    probes = probe_episode(
        policy, dataset, args.episode_idx, args.stride, args.chunk_size, image_size, args.window, args.threshold)
    cuts = [probe["cut_ts"] for probe in probes if probe["cut_ts"] is not None]
    distance = nearest_distance(cuts, events)
    baseline = random_baseline(cuts, events, len(qpos), 200, args.seed)
    print(f"mean distance from cuts to nearest gripper event: {distance}")
    print(f"same distance for random cuts: {baseline}")

    log_path = os.path.join(args.out_dir, "conflict_probes.jsonl")
    with open(log_path, "w") as handle:
        for probe in probes:
            handle.write(json.dumps(probe) + "\n")
    summary = {
        "episode_idx": args.episode_idx,
        "fit_steps": args.fit_steps,
        "final_loss": final_loss,
        "gripper_events": events.tolist(),
        "cuts": cuts,
        "mean_distance_to_gripper_event": distance,
        "random_cut_distance": baseline,
        "note": "Decoder depth is 1 because upstream ACT trains on the first decoder layer only.",
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)

    png_path = os.path.join(args.out_dir, "conflict_timeline.png")
    save_timeline_png(png_path, len(qpos), qpos, events, probes)
    timeline = cv2.imread(png_path)
    video_path = os.path.join(args.out_dir, "conflict_alignment.mp4")
    write_video(video_path, images, probes, timeline, fps=8)
    print(f"wrote {video_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
