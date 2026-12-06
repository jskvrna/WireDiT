"""Fuse a test-split TTA dump into the ZIP of OBJ wireframes the Building3D server expects.

Per building: fuse the members (building3d.fusion), drop vertices without an edge, rotate back to
the original Z-up frame, check the graph, write ``{id}.obj``. Then every OBJ is re-read and
checked, the flat ZIP is written and re-opened, and a manifest (settings, counts, SHA-256; file
names only, no paths) is written next to it. CPU only.

Recorded settings of the Tallinn test submission:

    uv run python -m building3d.export_submission --dump_dir dumps/tallinn_test_m64 \\
        --test_xyz_dir datasets/building3d/extracted/Tallinn/test/xyz \\
        --output_dir submissions/tallinn/obj --zip submissions/tallinn.zip \\
        --n_yaw 64 --cluster_eps 0.04 --vote_frac 0.5 --edge_thresh 0.5 --edge_vote_frac 0.6 \\
        --valid_thresh -0.5 --subset Tallinn --checkpoint building3d_tallinn.pth
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from building3d.data import Z_UP_TO_Y_UP, drop_isolated, load_wireframe, load_xyz, write_wireframe
from building3d.fusion import consensus, member_subset

FUSION_KEYS = ("n_yaw", "cluster_eps", "vote_frac", "edge_thresh", "edge_vote_frac", "valid_thresh")


def add_fusion_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--n_yaw", required=True, type=int, help="Members used (evenly spaced out of the dump's M)")
    p.add_argument("--cluster_eps", required=True, type=float, help="Corner clustering radius, normalised frame")
    p.add_argument("--vote_frac", required=True, type=float, help="Minimum member fraction for a corner")
    p.add_argument("--edge_thresh", required=True, type=float, help="Edge probability threshold per member")
    p.add_argument("--edge_vote_frac", required=True, type=float, help="Minimum co-present member fraction")
    p.add_argument("--valid_thresh", required=True, type=float, help="Validity logit threshold per slot")


def fuse(dump_path: Path, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(vertices Y-up metres, edges, edge scores, dump arrays) of one dump."""
    with np.load(dump_path) as f:
        dump = dict(f)
    m_total = dump["valid_logit"].shape[0]
    if m_total < args.n_yaw:
        raise ValueError(f"{dump_path.name}: {m_total} members, --n_yaw {args.n_yaw}")
    verts, edges, scores = consensus(dump, member_subset(m_total, args.n_yaw), args.cluster_eps, args.vote_frac,
                                     args.edge_thresh, args.edge_vote_frac, args.valid_thresh)
    return verts, edges, scores, dump


def check_graph(name: str, verts: np.ndarray, edges: np.ndarray) -> None:
    """Finite (V, 3) vertices; (E, 2) in-range edges without self-loops or duplicates."""
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError(f"{name}: vertices must be finite (V, 3), got {verts.shape}")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"{name}: edges must be (E, 2), got {edges.shape}")
    if len(edges):
        if edges.min() < 0 or edges.max() >= len(verts):
            raise ValueError(f"{name}: edge index out of range")
        if (edges[:, 0] == edges[:, 1]).any():
            raise ValueError(f"{name}: self-loop")
        if len(np.unique(np.sort(edges, axis=1), axis=0)) != len(edges):
            raise ValueError(f"{name}: duplicate edge")


def export_one(dump_path: Path, xyz_path: Path, out_dir: Path, args: argparse.Namespace) -> tuple[int, int]:
    """Write ``{id}.obj`` for one building; returns (vertices, edges)."""
    verts, edges, _, _ = fuse(dump_path, args)
    verts, edges = drop_isolated(verts, edges)
    verts = verts @ Z_UP_TO_Y_UP  # inverse of the Y-up rotation (orthogonal)
    check_graph(dump_path.stem, verts, edges)
    pts = load_xyz(xyz_path)[:, :3]
    center = pts.mean(axis=0)
    radius = max(float(np.linalg.norm(pts - center, axis=1).max()), 1e-6)
    if len(verts) and np.linalg.norm(verts - center, axis=1).max() > 5.0 * radius:
        raise ValueError(f"{dump_path.stem}: prediction far outside its point cloud")
    write_wireframe(out_dir / f"{dump_path.stem}.obj", verts, edges)
    return len(verts), len(edges)


def write_zip(ids: set[str], obj_dir: Path, zip_path: Path) -> dict:
    """Check every OBJ, write the flat ZIP, re-open and check it; returns counts and SHA-256."""
    objs = sorted(obj_dir.glob("*.obj"))
    if {p.stem for p in objs} != ids:
        raise ValueError(f"OBJ set differs from the test ids ({len(objs)} files, {len(ids)} ids)")
    n_v = n_e = 0
    for p in objs:
        v, e = load_wireframe(p)
        check_graph(p.stem, v, e)
        n_v, n_e = n_v + len(v), n_e + len(e)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in objs:
            zf.write(p, arcname=p.name)
    with zipfile.ZipFile(zip_path) as zf:
        if set(zf.namelist()) != {f"{i}.obj" for i in ids} or zf.testzip() is not None:
            raise ValueError("ZIP is not the flat, intact set of test OBJ files")
    return {"n_buildings": len(objs), "n_vertices": n_v, "n_edges": n_e, "zip_bytes": zip_path.stat().st_size,
            "sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump_dir", required=True, type=Path)
    p.add_argument("--test_xyz_dir", required=True, type=Path)
    p.add_argument("--output_dir", required=True, type=Path, help="Receives the OBJ files; must be empty or new")
    p.add_argument("--zip", required=True, type=Path, dest="zip_path")
    p.add_argument("--subset", required=True, help="Recorded in the manifest, e.g. Tallinn")
    p.add_argument("--checkpoint", required=True, type=Path, help="Recorded in the manifest (file name only)")
    add_fusion_args(p)
    args = p.parse_args()

    xyz = {q.stem: q for q in args.test_xyz_dir.glob("*.xyz")}
    dumps = {q.stem: q for q in args.dump_dir.glob("*.npz")}
    if not xyz or set(dumps) != set(xyz):
        raise SystemExit(f"dumps ({len(dumps)}) and test buildings ({len(xyz)}) differ")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"{args.output_dir} is not empty")
    if args.zip_path.exists():
        raise SystemExit(f"{args.zip_path} exists")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i, oid in enumerate(sorted(dumps), 1):
        export_one(dumps[oid], xyz[oid], args.output_dir, args)
        if i % 250 == 0 or i == len(dumps):
            print(f"[export] {i}/{len(dumps)} buildings", flush=True)

    manifest = {"subset": args.subset, "checkpoint": args.checkpoint.name,
                "fusion": {k: getattr(args, k) for k in FUSION_KEYS}, **write_zip(set(xyz), args.output_dir,
                                                                                   args.zip_path)}
    manifest_path = args.zip_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[export] {manifest['n_buildings']} OBJ files, {manifest['n_vertices']} vertices, "
          f"{manifest['n_edges']} edges; sha256 {manifest['sha256']}", flush=True)


if __name__ == "__main__":
    main()
