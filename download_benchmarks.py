"""Download the 200 original ACT episodes listed in dataset_manifest.json.

File IDs and sizes were read from the public dataset folder linked by README.
Downloads resume through .part files; completed episodes are validated first.
"""
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def validate(path):
    import h5py

    with h5py.File(path, "r") as episode:
        length = episode["action"].shape[0]
        if length < 100 or episode["action"].shape[1:] != (14,):
            raise ValueError(f"Invalid action shape in {path}")
        if not episode.attrs.get("sim", False):
            raise ValueError(f"Expected simulation demonstrations: {path}")
        for name in ["observations/qpos", "observations/qvel", "observations/images/top"]:
            if episode[name].shape[0] != length:
                raise ValueError(f"Inconsistent episode length: {path}: {name}")
        # Check that the first and last image chunks can be read.
        episode["observations/images/top"][0]
        episode["observations/images/top"][-1]


def main():
    import gdown

    manifest = json.loads((ROOT / "dataset_manifest.json").read_text())
    missing_bytes = sum(entry["size"] for task, entries in manifest.items()
                        for entry in entries if not (ROOT / "data" / task / entry["name"]).exists())
    reserve = 40 * 1024 ** 3  # Periodic checkpoints, probe plots, and videos.
    if shutil.disk_usage(ROOT).free < missing_bytes + reserve:
        raise RuntimeError(f"Need {missing_bytes / 1e9:.1f} GB for missing datasets plus 40 GiB for outputs")
    for task, entries in manifest.items():
        target = ROOT / "data" / task
        target.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            path = target / entry["name"]
            if path.exists():
                validate(path)
                print(f"Already present: {path}", flush=True)
                continue
            partial = path.with_suffix(".hdf5.part")
            print(f"Downloading {task}/{entry['name']}", flush=True)
            if not partial.exists() or partial.stat().st_size != entry["size"]:
                result = gdown.download(id=entry["id"], output=str(partial),
                                        quiet=False, resume=True, use_cookies=False)
                if result is None:
                    raise RuntimeError(f"Download failed: {path}; rerun to resume")
            if partial.stat().st_size != entry["size"]:
                raise RuntimeError(f"Unexpected file size: {partial}; rerun to resume")
            validate(partial)
            partial.replace(path)
    print("All four datasets are ready: 50 episodes each.", flush=True)


if __name__ == "__main__":
    main()
