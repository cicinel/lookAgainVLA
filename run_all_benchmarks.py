"""Train/evaluate four ACT benchmarks and save single-episode conflict demos.

Human datasets must exist. Each task writes pipeline.log and status.json.
The conflict visualizer fits its own small model; it does not load checkpoints.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TASKS = ("sim_transfer_cube_human", "sim_insertion_human",
         "sim_transfer_cube_scripted", "sim_insertion_scripted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(ROOT / "detr") + os.pathsep + env.get("PYTHONPATH", ""),
        "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(ROOT / ".cache/matplotlib"),
        "IPYTHONDIR": str(ROOT / ".cache/ipython"),
        "MUJOCO_GL": env.get("MUJOCO_GL", "egl"),
        "PYOPENGL_PLATFORM": env.get("PYOPENGL_PLATFORM", "egl"),
        "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads), "ACT_NUM_EPISODES": "50",
        "PYTHONUNBUFFERED": "1",
    })

    def run_task(task):
        data = ROOT / "data" / task
        out = ROOT / "runs" / task / "seed_0"
        log_path, status_path = out / "pipeline.log", out / "status.json"
        stage = "checking_dataset"

        def status(state, **extra):
            record = {"task": task, "state": state, "stage": stage,
                      "updated_at": datetime.now(timezone.utc).isoformat(), **extra}
            if not args.dry_run:
                out.mkdir(parents=True, exist_ok=True)
                temporary = status_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(record, indent=2) + "\n")
                temporary.replace(status_path)
            print(json.dumps(record), flush=True)

        def execute(name, command):
            nonlocal stage
            stage = name
            status("running", command=command, log=str(log_path))
            if args.dry_run:
                return
            with log_path.open("a") as log:
                log.write(f"\n--- {stage}: {datetime.now(timezone.utc).isoformat()} ---\n")
                log.flush()
                subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)

        try:
            if status_path.exists() and not args.dry_run:
                if json.loads(status_path.read_text())["state"] == "complete":
                    print(f"Already complete: {task}", flush=True)
                    return True
            missing = [i for i in range(50) if not (data / f"episode_{i}.hdf5").exists()]
            if missing and task.endswith("human"):
                status("blocked", reason="Human demonstration dataset is missing",
                       dataset_dir=str(data), missing_episodes=missing)
                return False
            if not args.dry_run:
                expected = {"mujoco": "2.3.7", "dm-control": "1.0.14"}
                installed = {name: version(name) for name in expected}
                if installed != expected:
                    status("blocked", reason="Use the README simulator versions; cached newer versions failed trajectory checks",
                           required_versions=expected, installed_versions=installed)
                    return False
            if missing and any(data.glob("episode_*.hdf5")):
                status("blocked", reason="Partial dataset; refusing to overwrite episodes",
                       dataset_dir=str(data), missing_episodes=missing)
                return False
            if missing:
                execute("generate_dataset", [sys.executable, "record_sim_episodes.py",
                        "--task_name", task, "--dataset_dir", str(data), "--num_episodes", "50"])
            if not args.dry_run:
                import h5py
                for i in range(50):
                    with h5py.File(data / f"episode_{i}.hdf5", "r") as episode:
                        length = episode["action"].shape[0]
                        for key in ["observations/qpos", "observations/qvel", "observations/images/top"]:
                            if episode[key].shape[0] != length:
                                raise ValueError(f"Episode {i}: inconsistent length for {key}")
            command = [sys.executable, "imitate_episodes.py",
                       "--task_name", task, "--ckpt_dir", str(out),
                       "--policy_class", "ACT", "--kl_weight", "10",
                       "--chunk_size", "100", "--hidden_dim", "512",
                       "--dim_feedforward", "3200", "--batch_size", "8",
                       "--num_epochs", "2000", "--lr", "1e-5", "--seed", "0",
                       "--probe_every", "20", "--probe_episodes", "5",
                       "--probe_window", "2", "--probe_threshold", "0.2"]
            execute("train", command)
            execute("evaluate_50_rollouts", command + ["--eval"])
            for i in range(3):
                execute(f"conflict_demo_{i}", [sys.executable, "visualize_conflict.py",
                        "--dataset_dir", str(data), "--episode_idx", str(i),
                        "--out_dir", str(ROOT / "demos" / task / f"episode_{i}"),
                        "--fit_steps", "150", "--chunk_size", "40", "--stride", "20",
                        "--window", "2", "--threshold", "0.2"])
            status("complete")
            return True
        except Exception as exc:
            status("failed", reason=str(exc), log=str(log_path))
            return False

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run_task, TASKS))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
