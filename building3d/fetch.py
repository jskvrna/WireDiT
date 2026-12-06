"""Download and extract the Building3D dataset from the Hugging Face Hub.

The dataset repository `Building3D/Building3D` is gated: request access on its page and log in
once with `hf auth login`. Downloads the zip archives whose names match `--pattern` and extracts
them into `{dst}/extracted`. The default fetches only what the tools read for Tallinn: the archive
`Tallinn-Roof_point_cloud&Wireframe.zip` (2.0 GB; 10.7 GB extracted: `Tallinn/{train,test}/xyz`
and `Tallinn/train/wireframe`). The repository's other Tallinn archives (dense point clouds,
building meshes; about 29 GB extracted) are not used.

    uv run python -m building3d.fetch --dst datasets/building3d
"""
import argparse
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--pattern", default="Tallinn-Roof_point_cloud*",
                   help="Glob over the repository's zip file names (default: Tallinn roof points + wireframes)")
    args = p.parse_args()
    raw = Path(snapshot_download(repo_id="Building3D/Building3D", repo_type="dataset",
                                 local_dir=args.dst / "hf_raw", allow_patterns=[args.pattern]))
    archives = sorted(raw.rglob("*.zip"))
    if not archives:
        raise SystemExit(f"no zip archive matches {args.pattern!r}")
    for z in archives:
        print(f"[fetch] extracting {z.name}", flush=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(args.dst / "extracted")
    print("[fetch] subsets: " + ", ".join(sorted(d.name for d in (args.dst / "extracted").iterdir() if d.is_dir())))


if __name__ == "__main__":
    main()
