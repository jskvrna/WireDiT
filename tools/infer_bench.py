"""Benchmark, profile and score the released S23DR inference path (script.py) on local HoHo tars.

Subcommands
  arch      checkpoint args, resolved stage-2 config and parameter counts per submodule.
  run       script.main with the released arguments on local tars (test-server layout emulated in --work),
            wall-clock / first-prediction / loop throughput / GPU utilisation / failures / peak memory.
            Baseline sources (sequential predict_split): --seed S pairs the per-sample torch RNG through encoder
            hooks; --profile adds a CUDA-synchronised per-phase breakdown (do not use its wall-clock).
            Pipeline sources (script.run_pipeline): per-phase counters always (script summary); --seed needs
            --native-seed; --profile adds CUDA-synchronised GPU phases (worker functions: use cprofile).
  cprofile  serial sample read+decode / preprocess_sample / stage-2-build-proxy timing (+ pycolmap access
            micro-timings for baseline sources) over the first N samples, then a function-level breakdown
            (meant to run under `py-spy record --format raw`; cProfile drops frames around pycolmap calls on
            Python 3.13).
  tarcheck  the --loader tar rows (and the --loader hf worker rows) against the HF python rows the released
            script consumed, every sample: order, ids, K/R/t, flags, colmap bytes, decoded pixels.
  stacks    inclusive/self top-N table from a py-spy raw profile, filtered to stacks containing a frame.
  score     per-sample HSS/F1/IoU of a submission.json against the GT wireframes in the tars.
  compare   paired comparison of two scored runs (metric deltas, topology / vertex agreement).
  gpubench  GPU-only throughput: preprocessing done up front in forked workers, then only the GPU path is
            timed per batch size S (batched API of the optimised script, or the released per-sample path of
            a baseline source); --profile per-phase CUDA-synced times, --kernel-profile kernel classes,
            --fps-ref FPS index equality vs a baseline tree, --variants/--seeds several flag sets in one go.
  velcheck  debug: new encoder / denoiser (generic + fast path) / ODE vs the frozen baseline modules.
  fpsbench  FPS: Triton distance-variant bit check, index equality vs baseline, timing per implementation.

`run --native-seed` passes --seed to an optimised script.py instead of installing the reseed hooks.
Pipeline sources read the tars themselves (script.py --data_dir <work>/data); baseline sources get the HF dataset
through a load_test_dataset override.

`script` is always imported from --src (inserted at sys.path[0]), never from this file's location, so a frozen
baseline copy and an optimised copy can be measured with the same tool. No source file is modified; all
instrumentation is monkeypatching from here.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

T0 = time.perf_counter()
LOADER = "hoho22k_2026_test_x_anon.py"  # name load_test_dataset expects next to the tars
CKPT1, CKPT2 = "test_checkpoint.pth", "test_checkpoint_stage2.pth"


# --------------------------------------------------------------------------------------------- helpers
def import_src(src):
    src = Path(src).resolve()
    if not (src / "script.py").is_file():
        raise SystemExit(f"no script.py in {src}")
    sys.path.insert(0, str(src))
    import script
    if Path(script.__file__).resolve().parent != src:
        raise SystemExit(f"imported script from {script.__file__}, expected {src}")
    return script


def released_argv(src, extra=()):
    src = Path(src).resolve()
    return ["--ckpt", str(src / CKPT1), "--stage2_ckpt", str(src / CKPT2),
            "--params", str(src / "params.json"), *extra]


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha1("/".join(map(str, parts)).encode()).digest()[:8], "big") & ((1 << 63) - 1)


def tar_files(tars):
    p = Path(tars)
    files = sorted(p.rglob("*.tar")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"no .tar under {tars}")
    return files


def setup_work(work, tars, loader):
    """<work>/data/public/validation/*.tar (symlinks) + <work>/data/<LOADER>; HF caches job-local and offline."""
    work = Path(work).resolve()
    vdir = work / "data" / "public" / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    for t in tar_files(tars):
        if not (vdir / t.name).exists():
            (vdir / t.name).symlink_to(t.resolve())
    if not (work / "data" / LOADER).exists():
        shutil.copy(loader, work / "data" / LOADER)
    cold = not (work / "hf_datasets").exists()
    os.environ.update(HF_DATASETS_CACHE=str(work / "hf_datasets"), HF_MODULES_CACHE=str(work / "hf_modules"),
                      HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    return work / "data", cold


def build_dataset(script, data_dir):
    """Same call as script.load_test_dataset, on the job-local data dir (validation split only)."""
    files = [str(p) for p in data_dir.rglob("*public*/**/*.tar")]
    return script.load_dataset(str(data_dir / LOADER), data_files={"validation": files},
                               trust_remote_code=True, writer_batch_size=100)


def dist(x, qs=(50, 90, 99)):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "mean": float(x.mean()), **{f"p{q}": float(np.percentile(x, q)) for q in qs},
            "max": float(x.max()), "min": float(x.min())}


def fs_type(path):
    path = os.path.realpath(path)
    best = ("", "?")
    for line in open("/proc/mounts"):
        _, mnt, typ = line.split()[:3]
        if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best[0]):
            best = (mnt, typ)
    return {"path": path, "mount": best[0], "fstype": best[1]}


def env_facts():
    import tempfile
    import torch
    from importlib.metadata import version
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            **{k: version(k) for k in ("numpy", "scipy", "datasets", "pycolmap", "hoho2025", "webdataset",
                                       "huggingface_hub", "pillow", "pyarrow", "manifold3d")},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_model": cpu, "cpu_count_node": os.cpu_count(), "cpu_affinity": len(os.sched_getaffinity(0)),
            "torch_threads": torch.get_num_threads(), "matmul_precision": torch.get_float32_matmul_precision(),
            "tempdir": fs_type(tempfile.gettempdir()), "host": os.uname().nodename,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION")}


class Rec:
    """Thread-safe per-sample accumulators. Each thread carries its current order_id in a thread-local."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ph = defaultdict(lambda: defaultdict(float))  # oid -> phase -> s
        self.ev = defaultdict(dict)  # oid -> facts / timestamps
        self.ls = defaultdict(lambda: defaultdict(list))  # oid -> name -> list
        self.g = {}  # global facts
        self.cnt = defaultdict(int)
        self.tl = threading.local()

    def oid(self):
        return self.tl.oid  # AttributeError = instrumentation bug (phase outside a known sample)

    def add(self, name, dt, oid=None):
        with self.lock:
            self.ph[self.oid() if oid is None else oid][name] += dt


def cuda_sync():
    import torch
    torch.cuda.synchronize()


def timed(rec, name, fn, sync=False):
    def w(*a, **k):
        if sync:
            cuda_sync()
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            if sync:
                cuda_sync()
            rec.add(name, time.perf_counter() - t)
    w.__wrapped__ = fn
    return w


def span_hooks(rec, first, last, name):
    """CUDA-synced wall time from first module's pre-forward to last module's post-forward."""
    def pre(m, a):
        cuda_sync()
        rec.tl.span = getattr(rec.tl, "span", {}) | {name: time.perf_counter()}

    def post(m, a, o):
        cuda_sync()
        rec.add(name, time.perf_counter() - rec.tl.span[name])
    first.register_forward_pre_hook(pre)
    last.register_forward_hook(post)


# --------------------------------------------------------------------------------------------- instrumentation
def instrument_preprocess(rec, script, sync_main):
    """Worker-thread (stage-1 preprocessing) and main-thread stage-2 CPU builders. Function-level, cheap."""
    import data.preprocess as P
    import data.stage2_build as S2
    import hoho2025.example_solutions as HS
    import pycolmap

    class _Pycolmap:  # proxy so read_colmap_rec's pycolmap.Reconstruction(tmpdir) parse is timed separately
        def __getattr__(self, k):
            return getattr(pycolmap, k)
    HS.pycolmap = _Pycolmap()
    HS.pycolmap.Reconstruction = timed(rec, "pre.read_colmap_rec.reconstruction_parse", pycolmap.Reconstruction)
    script.read_colmap_rec = timed(rec, "pre.read_colmap_rec", script.read_colmap_rec)
    script.build_scene_input = timed(rec, "pre.build_scene_input", script.build_scene_input)
    for n in ("colmap_points_full", "colmap_camera_centers", "project_semantics_to_colmap_points",
              "fit_depth_label_cache", "unproject_depth_tiered", "voxel_downsample_indices"):
        setattr(P, n, timed(rec, f"pre.bsi.{n}", getattr(P, n)))
    for n in ("_observed_point_mask", "_project_to_pixel", "_gather_3x3_votes"):
        setattr(P, n, timed(rec, f"pre.bsi.project_semantics_to_colmap_points.{n}", getattr(P, n)))
    P.get_fitted_dense_depth = timed(rec, "pre.bsi.fit_depth_label_cache.get_fitted_dense_depth",
                                     P.get_fitted_dense_depth)
    HS.get_sparse_depth = timed(rec, "pre.bsi.fit_depth_label_cache.get_fitted_dense_depth.get_sparse_depth",
                                HS.get_sparse_depth)
    # stage-2 builder (main thread, inside the GPU loop)
    s = sync_main
    script.build_stage2_scene = timed(rec, "s2.build", script.build_stage2_scene, s)
    for n in ("_colmap_xyz_with_semantics", "_depth_xyz_with_semantics", "colmap_points_full", "_subsample"):
        setattr(S2, n, timed(rec, f"s2.build.{n}", getattr(S2, n), s))
    P.nearest_colmap_rgb = timed(rec, "s2.build._depth_xyz_with_semantics.nearest_colmap_rgb",
                                 P.nearest_colmap_rgb, s)
    Hull = S2.HullFilter

    class TimedHull(Hull):  # __init__ is a direct part of build; mask() is nested in the provenance extractors
        def __init__(self, *a, **k):
            t = time.perf_counter()
            super().__init__(*a, **k)
            rec.add("s2.build.HullFilter_init", time.perf_counter() - t)

        def mask(self, pts):
            t = time.perf_counter()
            out = super().mask(pts)
            rec.add("s2.build.hull_mask_nested", time.perf_counter() - t)
            return out
    S2.HullFilter = TimedHull


def instrument_preprocess_v2(rec, script):
    """Function-level timers for the read_colmap_zip preprocessing (pipeline sources; serial use, e.g. cprofile)."""
    import data.preprocess as P
    import data.stage2_build as S2
    script.read_colmap_zip = timed(rec, "pre.read_colmap_zip", script.read_colmap_zip)
    script.build_scene_input = timed(rec, "pre.build_scene_input", script.build_scene_input)
    for n in ("_parse_points3D", "_unordered_map_order"):
        setattr(P, n, timed(rec, f"pre.read_colmap_zip.{n}", getattr(P, n)))
    for n in ("colmap_points_full", "colmap_camera_centers", "project_semantics_to_colmap_points",
              "fit_depth_label_cache", "unproject_depth_tiered", "voxel_downsample_indices", "nearest_colmap_rgb",
              "_robust_norm_params", "cKDTree"):
        setattr(P, n, timed(rec, f"pre.bsi.{n}", getattr(P, n)))
    for n in ("_project_to_pixel", "_votes_3x3", "_vote_argmax", "_vote_counts"):
        setattr(P, n, timed(rec, f"{PSEM}.{n}", getattr(P, n)))
    for n in ("_sparse_depth", "fit_scale_robust_median"):
        setattr(P, n, timed(rec, f"pre.bsi.fit_depth_label_cache.{n}", getattr(P, n)))
    for n in ("keys", "ids", "depth"):  # lazy PNG decode + palette lookups
        setattr(P.SampleImages, n, timed(rec, f"pre.SampleImages.{n}", getattr(P.SampleImages, n)))
    script.build_stage2_scene = timed(rec, "s2.build", script.build_stage2_scene)
    for n in ("_colmap_xyz_with_semantics", "_depth_xyz_with_semantics", "nearest_colmap_rgb", "_subsample"):
        setattr(S2, n, timed(rec, f"s2.build.{n}", getattr(S2, n)))
    script.stage2_row_to_sample = timed(rec, "s2.row_to_sample", script.stage2_row_to_sample)


def instrument_model(rec, model, st, profile, seed):
    import torch
    import models.scene_encoder as SE
    if seed is not None:  # reseed right after the scene encoder, i.e. before any x0 / init draw
        def reseed(m, a, o):
            if rec.cur_oid is None:
                raise RuntimeError("scene encoder ran outside predict_two_stage; no order_id to seed from")
            n = rec.enc_count[st]
            rec.enc_count[st] += 1
            torch.manual_seed(stable_seed(rec.cur_oid, seed, st, n))
        model.scene_encoder.register_forward_hook(reseed)
    if not profile:
        return
    enc_fn = model._encode_scene

    def encode(batch):
        cuda_sync()
        rec.tl.stage = st
        t = time.perf_counter()
        out = enc_fn(batch)
        cuda_sync()
        rec.add(f"{st}.encode", time.perf_counter() - t)
        if out[0].shape[0] > 1:  # replicated-batch encode: are the members' scene encodings identical?
            rec.ls[rec.oid()][f"{st}.encode.replica_maxabs_feat"].append(float((out[0] - out[0][:1]).abs().max()))
            rec.ls[rec.oid()][f"{st}.encode.replica_anchor_equal"].append(bool(torch.equal(
                out[1], out[1][:1].expand_as(out[1]))))
        rec.ls[rec.oid()][f"{st}.encode.batch"].append(int(out[0].shape[0]))
        return out
    model._encode_scene = encode
    enc = model.scene_encoder
    span_hooks(rec, enc.point_mlp, enc.point_mlp, f"{st}.encode.point_mlp")
    span_hooks(rec, enc.full_blocks[0], enc.full_blocks[-1], f"{st}.encode.full_selfattn")
    span_hooks(rec, enc.pool_cross_blocks[0], enc.pool_cross_blocks[-1], f"{st}.encode.pool_crossattn")
    span_hooks(rec, enc.pool_blocks[0], enc.pool_blocks[-1], f"{st}.encode.pool_selfattn")
    if not hasattr(SE.masked_fps, "_bench"):  # (@torch.no_grad already sets __wrapped__)
        fps = SE.masked_fps

        def masked_fps(*a, **k):
            cuda_sync()
            t = time.perf_counter()
            out = fps(*a, **k)
            cuda_sync()
            rec.add(f"{rec.tl.stage}.encode.masked_fps", time.perf_counter() - t)
            return out
        masked_fps._bench = True
        SE.masked_fps = masked_fps
    den = model.denoiser

    def d_pre(m, a):
        cuda_sync()
        rec.tl.d0 = time.perf_counter()

    def d_mid(m, a, o):
        cuda_sync()
        rec.tl.dmid = time.perf_counter()

    def d_post(m, a, o):
        cuda_sync()
        t = time.perf_counter()
        rec.ls[rec.oid()][f"{st}.denoise.step"].append(t - rec.tl.d0)
        rec.add(f"{st}.denoise", t - rec.tl.d0)
        rec.add(f"{st}.denoise.edge_head", t - rec.tl.dmid)
        rec.ls[rec.oid()][f"{st}.denoise.batch"].append(int(a[0].shape[0]))
    den.register_forward_pre_hook(d_pre)
    den.out_norm.register_forward_hook(d_mid)
    den.register_forward_hook(d_post)


def instrument_run(rec, script, profile, seed, native_seed=False):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import datasets.features.image as HFI
    rec.enc_count = defaultdict(int)
    rec.cur_oid = None

    # model loaders: load time + per-model instrumentation
    for attr, st, key in (("load_model", "s1", "t_load_model_s1"), ("load_stage2_model", "s2", "t_load_model_s2")):
        orig = getattr(script, attr)

        def load(path, device, _orig=orig, _st=st, _key=key):
            t = time.perf_counter()
            model, a = _orig(path, device)
            rec.g[_key] = time.perf_counter() - t
            instrument_model(rec, model, _st, profile, None if native_seed else seed)
            return model, a
        setattr(script, attr, load)

    # HF image decode inside next(sample_iter)
    dec = HFI.Image.decode_example

    def decode_example(self, *a, **k):
        t = time.perf_counter()
        try:
            return dec(self, *a, **k)
        finally:
            rec.tl.img = getattr(rec.tl, "img", 0.0) + time.perf_counter() - t
    HFI.Image.decode_example = decode_example

    class TimedDS:  # wraps the split passed to predict_split; times every next(sample_iter) in the main thread
        def __init__(self, ds):
            self.ds = ds

        def __iter__(self):
            it = iter(self.ds)
            while True:
                rec.tl.img = 0.0
                t = time.perf_counter()
                try:
                    s = next(it)
                except StopIteration:
                    return
                oid = str(s["order_id"])
                rec.add("loop.next_sample", time.perf_counter() - t, oid)
                rec.add("loop.next_sample.image_decode", rec.tl.img, oid)
                yield s

    orig_ps = script.predict_split

    def predict_split(split_ds, *a, **k):
        if "loop_t0" in rec.g:
            raise RuntimeError("predict_split called twice; only one split is expected")
        rec.g["n_split"] = len(split_ds)
        rec.g["loop_t0"], rec.g["loop_t0_wall"] = time.perf_counter(), time.time()
        out = orig_ps(TimedDS(split_ds), *a, **k)
        rec.g["loop_t1"], rec.g["loop_t1_wall"] = time.perf_counter(), time.time()
        return out
    script.predict_split = predict_split

    class TimedPool(ThreadPoolExecutor):  # main-thread stall waiting for prefetched preprocessing
        def submit(self, fn, *a, **k):
            fut = super().submit(fn, *a, **k)
            oid, res = str(a[0]["order_id"]), fut.result

            def result(timeout=None):
                t = time.perf_counter()
                try:
                    return res(timeout)
                finally:
                    rec.add("loop.wait_preprocess", time.perf_counter() - t, oid)
            fut.result = result
            return fut
    script.ThreadPoolExecutor = TimedPool

    orig_pre = script.preprocess_sample

    def preprocess_sample(sample, *a, **k):
        oid = str(sample["order_id"])
        rec.tl.oid = oid
        ev = rec.ev[oid]
        depths = [d for d in sample["depth"] if d is not None]
        gests = [g for g in sample["gestalt"] if g is not None]
        ev.update(n_images=len(sample["image_ids"]), n_depth=len(depths), n_gestalt=len(gests),
                  colmap_type=type(sample["colmap"]).__name__, colmap_zip_bytes=len(sample["colmap"]),
                  depth_wh=list(depths[0].size) if depths else None,
                  gestalt_wh=list(gests[0].size) if gests else None)
        t = time.perf_counter()
        ev["pre_start"] = t - T0
        try:
            out = orig_pre(sample, *a, **k)
        except BaseException as e:
            ev["pre_exc"] = repr(e)
            raise
        finally:
            ev["pre_end"] = time.perf_counter() - T0
            rec.add("pre.total", time.perf_counter() - t, oid)
        ev.update(n_points3D=out["colmap_rec"].num_points3D(), n_rec_images=out["colmap_rec"].num_images(),
                  n_depth_fitted=len(out["cache"]["depth"]))
        return out
    script.preprocess_sample = preprocess_sample

    orig_pts = script.predict_two_stage

    def predict_two_stage(*a, **k):
        oid = str(k["raw_sample"]["order_id"])
        rec.tl.oid = rec.cur_oid = oid
        rec.enc_count = defaultdict(int)
        rec.in_pts = True
        if profile:
            cuda_sync()
        t = time.perf_counter()
        rec.ev[oid]["pts_start"] = t - T0
        try:
            return orig_pts(*a, **k)
        except BaseException as e:
            rec.ev[oid]["pts_exc"] = repr(e)
            raise
        finally:
            rec.in_pts = False
            if profile:
                cuda_sync()
            t1 = time.perf_counter()
            rec.ev[oid]["pts_end"] = t1 - T0
            rec.add("pts.total", t1 - t, oid)
            rec.g.setdefault("t_first_prediction", t1 - T0)
    script.predict_two_stage = predict_two_stage
    rec.in_pts = False

    es = script.empty_solution

    def empty_solution():
        rec.cnt["empty_solution_inside_predict_two_stage" if rec.in_pts else "empty_solution_failed_path"] += 1
        return es()
    script.empty_solution = empty_solution

    jd = json.dump

    class _Json:  # script.json.dump(solution) timing; everything else delegates to json
        def __getattr__(self, k):
            return getattr(json, k)

        @staticmethod
        def dump(*a, **k):
            t = time.perf_counter()
            jd(*a, **k)
            rec.g["t_json_dump"] = time.perf_counter() - t
    script.json = _Json()

    orig_rs = script._run_stage2_for_seed

    def run_stage2_for_seed(*a, **k):
        rec.cnt["per_seed_fallback_calls"] += 1
        return orig_rs(*a, **k)
    script._run_stage2_for_seed = run_stage2_for_seed

    if profile:
        script.scene_to_batch = timed(rec, "s1.scene_to_batch", script.scene_to_batch, True)
        script._stage1_seed_ensemble = timed(rec, "s1.ensemble", script._stage1_seed_ensemble, True)
        script._predict_union_hull_ensemble = timed(rec, "s2.union_hull", script._predict_union_hull_ensemble, True)
        script.stage2_row_to_sample = timed(rec, "s2.row_to_sample", script.stage2_row_to_sample, True)
        script._run_stage2_for_seed = timed(rec, "s2.per_seed_fallback", script._run_stage2_for_seed, True)
        for n in ("_medoid_rank", "_medoid_select_idx", "_confidence_select_idx", "_refine_positions",
                  "_vote_edges", "_fuse_wireframes"):
            setattr(script, n, timed(rec, f"sel.{n}", getattr(script, n), True))
        instrument_preprocess(rec, script, True)


# --------------------------------------------------------------------------------------------- summaries
PRE_PARTS = ["pre.read_colmap_rec", "pre.build_scene_input"]
BSI_PARTS = ["pre.bsi.colmap_points_full", "pre.bsi.colmap_camera_centers",
             "pre.bsi.project_semantics_to_colmap_points", "pre.bsi.fit_depth_label_cache",
             "pre.bsi.unproject_depth_tiered", "pre.bsi.voxel_downsample_indices"]
S1_PARTS = ["s1.encode", "s1.denoise"]
S2_PARTS = ["s2.build", "s2.row_to_sample", "s2.encode", "s2.denoise"]
PSEM = "pre.bsi.project_semantics_to_colmap_points"
PSEM_PARTS = [f"{PSEM}.{n}" for n in ("_observed_point_mask", "_project_to_pixel", "_gather_3x3_votes")]
BUILD_PARTS = ["s2.build.HullFilter_init","s2.build._colmap_xyz_with_semantics", "s2.build._depth_xyz_with_semantics",
               "s2.build._subsample"]
DEPTH_PARTS = ["s2.build.colmap_points_full", "s2.build._depth_xyz_with_semantics.nearest_colmap_rgb"]
SEL = ["sel._medoid_rank", "sel._medoid_select_idx", "sel._confidence_select_idx", "sel._refine_positions",
       "sel._vote_edges", "sel._fuse_wireframes"]
ENC = ["point_mlp", "full_selfattn", "masked_fps", "pool_crossattn", "pool_selfattn"]


def add_remainders(ph):
    """Derived 'rest' phases so every parent decomposes exactly into listed children."""
    def rest(parent, parts, name):
        if parent in ph:
            ph[name] = ph[parent] - sum(ph.get(p, 0.0) for p in parts)
    rest("pre.read_colmap_rec", ["pre.read_colmap_rec.reconstruction_parse"], "pre.read_colmap_rec.zip_extract_rest")
    rest("pre.build_scene_input", BSI_PARTS, "pre.build_scene_input.rest")
    rest(PSEM, PSEM_PARTS, f"{PSEM}.rest")
    rest("pre.bsi.fit_depth_label_cache.get_fitted_dense_depth",
         ["pre.bsi.fit_depth_label_cache.get_fitted_dense_depth.get_sparse_depth"],
         "pre.bsi.fit_depth_label_cache.get_fitted_dense_depth.rest")
    rest("pre.bsi.fit_depth_label_cache", ["pre.bsi.fit_depth_label_cache.get_fitted_dense_depth"],
         "pre.bsi.fit_depth_label_cache.rest")
    rest("pre.total", PRE_PARTS, "pre.rest")
    rest("loop.next_sample", ["loop.next_sample.image_decode"], "loop.next_sample.arrow_rest")
    for st in ("s1", "s2"):
        rest(f"{st}.encode", [f"{st}.encode.{e}" for e in ENC], f"{st}.encode.rest")
        rest(f"{st}.denoise", [f"{st}.denoise.edge_head"], f"{st}.denoise.blocks_etc")
    rest("s1.ensemble", S1_PARTS, "s1.postprocess")
    rest("s2.union_hull", S2_PARTS, "s2.other_incl_postprocess")
    rest("s2.build", BUILD_PARTS, "s2.build.rest")
    rest("s2.build._depth_xyz_with_semantics", DEPTH_PARTS, "s2.build._depth_xyz_with_semantics.rest")
    rest("pts.total", ["s1.scene_to_batch", "s1.ensemble", "s2.union_hull", "s2.per_seed_fallback"] + SEL,
         "pts.rest")


def summarize_phases(rec, oids):
    phases = sorted({p for o in oids for p in rec.ph[o]})
    loop = np.array([sum(rec.ph[o][p] for p in ("loop.next_sample", "loop.wait_preprocess", "pts.total"))
                     for o in oids])
    pre = np.array([rec.ph[o]["pre.total"] for o in oids])
    out = {}
    for p in phases:
        v = np.array([rec.ph[o][p] if p in rec.ph[o] else 0.0 for o in oids]) * 1e3
        base = pre.mean() * 1e3 if p.startswith("pre.") else loop.mean() * 1e3
        out[p] = {"mean_ms": float(v.mean()), "median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90)),
                  "pct": float(100 * v.mean() / base), "pct_of": "pre.total" if p.startswith("pre.") else "loop"}
    return out


def gpu_stats(csv, uuid, t0, t1):
    util, mem = [], []
    for line in open(csv):
        f = [x.strip() for x in line.split(",")]
        if len(f) != 4 or not f[1].endswith(uuid):
            continue
        ts = datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        if t0 <= ts <= t1:
            util.append(float(f[2]))
            mem.append(float(f[3]))
    if not util:
        raise RuntimeError(f"no nvidia-smi samples for GPU {uuid} in the loop window ({csv})")
    return {"n_samples": len(util), "util_mean": float(np.mean(util)), "util_median": float(np.median(util)),
            "util_p10": float(np.percentile(util, 10)), "mem_used_peak_mib": float(max(mem))}


# --------------------------------------------------------------------------------------------- subcommands
def cmd_run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    data_dir, cold = setup_work(a.work, a.tars, a.loader)
    rec = Rec()
    rec.tl.oid = None
    script = import_src(a.src)
    import torch
    rec.g["t_import"] = time.perf_counter() - T0
    env = env_facts()
    if not a.cpu:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits", "-lms", "500"],
                               stdout=open(out / "nvidia_smi.csv", "w"), stderr=subprocess.STDOUT)
    if hasattr(script, "run_pipeline"):
        try:
            run_pipeline_source(a, script, out, data_dir, cold, env, rec.g["t_import"], None if a.cpu else uuid)
        finally:
            if not a.cpu:
                smi.terminate()
                smi.wait()
        return

    def load_test_dataset(params):
        t = time.perf_counter()
        ds = build_dataset(script, data_dir)
        rec.g["t_dataset_build"] = time.perf_counter() - t
        return ds
    script.load_test_dataset = load_test_dataset
    if a.native_seed and (a.seed is None or a.profile or not hasattr(script, "stage1_predict_batch")):
        raise SystemExit("--native-seed needs --seed, no --profile (use gpubench --profile) and a batched source")
    instrument_run(rec, script, a.profile, a.seed, a.native_seed)
    argv = released_argv(a.src, ["--output", str(out / "submission.json")]
                         + (["--limit", str(a.limit)] if a.limit else [])
                         + (["--seed", str(a.seed)] if a.native_seed else []) + a.script_args.split())
    try:
        script.main(argv)
    finally:
        if not a.cpu:
            smi.terminate()
            smi.wait()
    t_total = time.perf_counter() - T0
    g = rec.g
    oids = [o for o in rec.ph if o is not None and "pts.total" in rec.ph[o]]
    for o in oids:
        add_remainders(rec.ph[o])
    preds = json.load(open(out / "submission.json"))
    n = len(preds)
    loop_s = g["loop_t1"] - g["loop_t0"]
    pts_end = sorted(rec.ev[o]["pts_end"] for o in oids)
    m = {"env": env, "argv": argv, "src": str(Path(a.src).resolve()), "seed": a.seed, "profile": a.profile,
         "native_seed": a.native_seed,
         "limit": a.limit, "dataset_cache_cold": cold, "n_predictions": n, "n_split": g["n_split"],
         "t_total": t_total, "t_import": g["t_import"], "t_dataset_build": g["t_dataset_build"],
         "t_load_model_s1": g["t_load_model_s1"], "t_load_model_s2": g["t_load_model_s2"],
         "t_first_prediction": g["t_first_prediction"], "t_json_dump": g["t_json_dump"],
         "loop_s": loop_s, "loop_samples_per_s": n / loop_s,
         "loop_samples_per_s_after_first": (len(pts_end) - 1) / (pts_end[-1] - pts_end[0]) if len(pts_end) > 1 else None,
         "counts": dict(rec.cnt),
         "n_preprocess_exceptions": sum("pre_exc" in e for e in rec.ev.values()),
         "n_predict_exceptions": sum("pts_exc" in e for e in rec.ev.values()),
         "exceptions": {o: {k: v for k, v in e.items() if k.endswith("_exc")} for o, e in rec.ev.items()
                        if "pre_exc" in e or "pts_exc" in e},
         "n_empty_outputs": sum(p["wf_vertices"] == [[0.0, 0.0, 0.0]] * 2 and p["wf_edges"] == [[0, 1]] for p in preds),
         "gpu": None if a.cpu else
                {**gpu_stats(out / "nvidia_smi.csv", uuid, g["loop_t0_wall"], g["loop_t1_wall"]),
                 "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                 "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20},
         "per_sample_dist_ms": {p: dist(np.array([rec.ph[o][p] for o in oids]) * 1e3)
                                for p in ("loop.next_sample", "loop.next_sample.image_decode", "loop.wait_preprocess",
                                          "pts.total", "pre.total")},
         "sizes": {k: dist([rec.ev[o][k] for o in oids]) for k in
                   ("n_images", "n_depth", "n_depth_fitted", "n_points3D", "n_rec_images", "colmap_zip_bytes")},
         "colmap_types": sorted({rec.ev[o]["colmap_type"] for o in oids}),
         "depth_wh": sorted({tuple(rec.ev[o]["depth_wh"]) for o in oids if rec.ev[o]["depth_wh"]})[:20],
         "gestalt_wh": sorted({tuple(rec.ev[o]["gestalt_wh"]) for o in oids if rec.ev[o]["gestalt_wh"]})[:20]}
    if a.profile:
        m["phases"] = summarize_phases(rec, oids)
        steps = {st: [s for o in oids for s in rec.ls[o][f"{st}.denoise.step"]] for st in ("s1", "s2")}
        m["denoise_step_ms"] = {st: dist(np.array(v) * 1e3) for st, v in steps.items()}
        m["batch_sizes"] = {k: sorted({b for o in oids for b in rec.ls[o][k]}) for k in
                            ("s1.encode.batch", "s2.encode.batch", "s1.denoise.batch", "s2.denoise.batch")}
        m["s1_replica_check"] = {
            "maxabs_feat": dist([v for o in oids for v in rec.ls[o]["s1.encode.replica_maxabs_feat"]]),
            "anchor_equal_frac": float(np.mean([v for o in oids for v in rec.ls[o]["s1.encode.replica_anchor_equal"]]))}
    with open(out / "per_sample.jsonl", "w") as f:
        for o in oids:
            f.write(json.dumps({"order_id": o, **rec.ev[o], "phases_s": rec.ph[o]}) + "\n")
    json.dump(m, open(out / "metrics.json", "w"), indent=1, default=str)
    print(json.dumps({k: m[k] for k in ("n_predictions", "t_total", "t_dataset_build", "t_first_prediction",
                                         "loop_s", "loop_samples_per_s", "counts", "n_empty_outputs", "gpu")},
                     indent=1, default=str), flush=True)


class TreeMem(threading.Thread):
    """Peak of the summed VmRSS and RssAnon (private memory) of this process and its children (pipeline
    workers), sampled every second from /proc/<pid>/status. (Not smaps_rollup: its page-table walk holds the
    mmap lock of the CUDA process for long enough to stall the GPU loop.)"""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = {"rss_mb": 0.0, "rss_anon_mb": 0.0}
        self.done = threading.Event()

    def run(self):
        me = os.getpid()

        def read(path):  # None when the thread / process exited since it was listed
            try:
                return open(path).read()
            except (FileNotFoundError, ProcessLookupError):
                return None
        keys = {"VmRSS": "rss_mb", "RssAnon": "rss_anon_mb"}
        while not self.done.wait(1.0):
            pids = [me] + [int(c) for t in os.listdir(f"/proc/{me}/task")
                           for c in (read(f"/proc/{me}/task/{t}/children") or "").split()]
            tot = dict.fromkeys(self.peak, 0.0)
            for pid in pids:
                for line in (read(f"/proc/{pid}/status") or "").splitlines():
                    k = line.split(":")[0]
                    if k in keys:
                        tot[keys[k]] += int(line.split()[1]) / 1024
            self.peak = {k: max(v, tot[k]) for k, v in self.peak.items()}


def run_pipeline_source(a, script, out, data_dir, cold, env, t_import, uuid):
    """`run` for a pipeline source: script.main exactly as released plus --data_dir; metrics from the
    summary script.main returns (per-phase counters, loop window, failures, peak RSS) + nvidia-smi."""
    import torch
    if a.seed is not None and not a.native_seed:
        raise SystemExit("pipeline sources seed natively (script.py --seed): add --native-seed")
    gpu_phases = None
    if a.profile:  # CUDA-synchronised phases inside the GPU batch calls (they run in this process)
        gpu_phases = defaultdict(float)
        for name in ("stage1_predict_batch", "stage2_predict_batch"):
            setattr(script, name, lambda *x, _fn=getattr(script, name), **k: _fn(*x, timings=gpu_phases, **k))
    argv = released_argv(a.src, ["--output", str(out / "submission.json"), "--data_dir", str(data_dir)]
                         + (["--limit", str(a.limit)] if a.limit else [])
                         + (["--seed", str(a.seed)] if a.seed is not None else []) + a.script_args.split())
    mem = TreeMem()
    mem.start()
    s = script.main(argv)
    t_total = time.perf_counter() - T0
    mem.done.set()
    mem.join()
    preds = json.load(open(out / "submission.json"))
    per = s.pop("per_sample")
    n = len(preds)
    m = {"env": env, "argv": argv, "src": str(Path(a.src).resolve()), "seed": a.seed, "profile": a.profile,
         "limit": a.limit, "dataset_cache_cold": cold, "n_predictions": n, "t_total": t_total, "t_import": t_import,
         "t_startup_to_loop": s["t_loop0"] - T0, "t_first_prediction": s["t_first_result"] - T0,
         "loop_s": s["t_loop"], "loop_samples_per_s": n / s["t_loop"], "e2e_samples_per_s": n / t_total,
         "loop_samples_per_s_steady": s["samples_per_s_steady"],
         "n_failed": s["n_failed"], "failed": s["failed"],
         "n_empty_outputs": sum(p["wf_vertices"] == [[0.0, 0.0, 0.0]] * 2 and p["wf_edges"] == [[0, 1]] for p in preds),
         "peak_rss_total_mb": s["peak_rss_main_mb"] + sum(s["peak_rss_workers_mb"]),
         "process_tree_peak_mb": mem.peak,
         "gpu": None if uuid is None else
                {**gpu_stats(out / "nvidia_smi.csv", uuid, *s["loop_wall"]),
                 "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                 "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20},
         "per_sample_dist_ms": {k: dist([1e3 * r[k] for r in per if k in r])
                                for k in ("read", "decode", "pre", "s2_build", "select", "s1_gpu", "s2_gpu",
                                          "wait_s1", "wait_s2", "latency")},
         "pipeline": s}
    if gpu_phases is not None:
        m["gpu_phase_ms_per_sample"] = {k: 1e3 * v / n for k, v in gpu_phases.items()}
    with open(out / "per_sample.jsonl", "w") as f:
        for r in per:
            f.write(json.dumps(r) + "\n")
    json.dump(m, open(out / "metrics.json", "w"), indent=1, default=str)
    print(json.dumps({k: m[k] for k in ("n_predictions", "t_total", "t_startup_to_loop", "t_first_prediction", "loop_s",
                                         "loop_samples_per_s", "loop_samples_per_s_steady", "e2e_samples_per_s",
                                         "n_failed", "n_empty_outputs",
                                         "peak_rss_total_mb", "process_tree_peak_mb", "gpu")}, indent=1, default=str),
          flush=True)


def cmd_cprofile(a):
    """Serial (main-thread, no GPU) timing of the sample read (baseline: HF row decode; pipeline source: tar read +
    decode, PNGs decoded lazily inside preprocessing), preprocess_sample and a stage-2 build proxy, then a
    function-level breakdown (run it under py-spy for stack profiles; see `stacks`)."""
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    data_dir, cold = setup_work(a.work, a.tars, a.loader)
    script = import_src(a.src)
    import torch
    pipeline = hasattr(script, "run_pipeline")
    ck = torch.load(Path(a.src).resolve() / CKPT1, map_location="cpu", weights_only=False)["args"]
    n_pts, use_depth = int(ck["n_pts"]), bool(ck["use_depth"])  # what script.main resolves for these ckpt args
    rec = Rec()
    rec.tl.oid = None
    samples, rows = [], []
    if pipeline:  # (1) the --loader tar read: pread of the members + row decode
        from data.dataset import read_tar_members, decode_tar_sample
        for oid, ref in script.tar_items(script.split_tars(data_dir), a.n):
            t = time.perf_counter()
            files = read_tar_members(ref[1], ref[3])
            t1 = time.perf_counter()
            s = decode_tar_sample(ref[2], files)
            t2 = time.perf_counter()
            samples.append(s)
            rows.append({"order_id": oid, "read_ms": 1e3 * (t1 - t), "decode_ms": 1e3 * (t2 - t1),
                         "colmap_bytes": len(s["colmap"]), "n_images": len(s["image_ids"])})
    else:  # (1) production-path HF row decode, image-decode share, colmap column alone
        import datasets.features.image as HFI
        ds = build_dataset(script, data_dir)["validation"]
        dec = HFI.Image.decode_example

        def decode_example(self, *x, **k):
            t = time.perf_counter()
            try:
                return dec(self, *x, **k)
            finally:
                rec.tl.img = rec.tl.img + time.perf_counter() - t
        HFI.Image.decode_example = decode_example
        arrow = ds.with_format("arrow")
        it = iter(ds)
        for i in range(a.n):
            rec.tl.img = 0.0
            t = time.perf_counter()
            s = next(it)
            t_next = time.perf_counter() - t
            t = time.perf_counter()
            cm = arrow[i]["colmap"].to_pylist()[0]
            t_cm = time.perf_counter() - t
            samples.append(s)
            rows.append({"order_id": s["order_id"], "next_ms": 1e3 * t_next, "image_decode_ms": 1e3 * rec.tl.img,
                         "colmap_column_only_ms": 1e3 * t_cm, "colmap_type": type(s["colmap"]).__name__,
                         "colmap_bytes": len(cm), "n_images": len(s["image_ids"])})
        HFI.Image.decode_example = dec

    def preprocess(s):  # exactly the call of the source's inference loop
        if pipeline:
            return script.preprocess_sample(s, n_pts, use_depth, 0.1, True, colmap_order=a.colmap_order)
        return script.preprocess_sample(s, n_pts, use_depth, 0.1, True)

    def s2_build_proxy(s, pre):  # stage-2 builder with a 16-member proxy hull (GT verts + 0.3 m noise)
        gt = np.asarray(s["wf_vertices"], dtype=np.float32)
        proxy = np.concatenate([gt + np.random.default_rng(j).normal(0, 0.3, gt.shape) for j in range(16)])
        return script.build_stage2_scene(raw_sample=s, colmap_rec=pre["colmap_rec"], pred_verts=proxy,
                                         pred_edges=np.zeros((0, 2), np.int64), n_col_oversample=10_000,
                                         n_dep_oversample=10_000, n_depth_per_image_cap=30_000,
                                         rng=np.random.default_rng(script._seed_from_order_id(s["order_id"])),
                                         cache=pre["cache"])
    # (2) uninstrumented serial pass (what an external sampling profiler, e.g. `py-spy record --native`, should
    # look at); cProfile is not used: on Python 3.13 it silently drops the calling frames of pycolmap calls.
    for s, r in zip(samples, rows):
        t = time.perf_counter()
        pre = preprocess(s)
        r["preprocess_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        s2_build_proxy(s, pre)
        r["s2_build_proxy_ms"] = 1e3 * (time.perf_counter() - t)
        rec_ = pre["colmap_rec"]
        r["n_points3D"] = rec_.num_points3D()
        r["n_rec_images"] = rec_.num_images()
        if pipeline:
            continue
        t = time.perf_counter()  # pycolmap container access cost (properties return copies?)
        n3d = len(rec_.points3D)
        r["points3D_property_len_ms"] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter()
        for _pid, _p in rec_.points3D.items():
            pass
        r["points3D_items_iter_ms"] = 1e3 * (time.perf_counter() - t)
        img = next(iter(rec_.images.values()))
        pids = np.fromiter(rec_.points3D.keys(), dtype=np.int64, count=n3d)
        t = time.perf_counter()
        np.fromiter((bool(img.has_point3D(int(q))) for q in pids), dtype=bool, count=n3d)
        r["has_point3D_loop_one_image_ms"] = 1e3 * (time.perf_counter() - t)
    # (3) serial function-level breakdown
    if pipeline:
        instrument_preprocess_v2(rec, script)
    else:
        instrument_preprocess(rec, script, False)
    for s in samples:
        rec.tl.oid = s["order_id"]
        s2_build_proxy(s, preprocess(s))
    for s in samples:
        ph = rec.ph[s["order_id"]]
        if not pipeline:
            ph["pre.total"] = sum(ph[p] for p in PRE_PARTS)
            add_remainders(ph)
    phases = sorted({p for s in samples for p in rec.ph[s["order_id"]]})
    serial = {p: dist([1e3 * rec.ph[s["order_id"]][p] for s in samples]) for p in phases}
    res = {"env": env_facts(), "n": a.n, "n_pts": n_pts, "use_depth": use_depth, "dataset_cache_cold": cold,
           "pipeline_source": pipeline, "colmap_order": a.colmap_order if pipeline else "pycolmap",
           "per_sample": rows, "serial_phase_ms": serial,
           "serial_totals_ms": {k: dist([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms") or k.startswith("n_")}}
    json.dump(res, open(out / "cprofile_summary.json", "w"), indent=1, default=str)
    print(json.dumps(res["serial_totals_ms"], indent=1))
    for p in phases:
        print(f"{p:70s} {serial[p]['mean']:8.1f} ms")


def cmd_tarcheck(a):
    """--loader tar rows and the --loader hf worker rows vs the HF python rows the released script consumed
    (datasets.load_dataset on the loader script, rows decoded by datasets), every sample of the tars."""
    data_dir, _cold = setup_work(a.work, a.tars, a.loader)
    script = import_src(a.src)
    from data.dataset import read_tar_members, decode_tar_sample, hf_row_images
    from data.preprocess import _image_to_pil
    ds = build_dataset(script, data_dir)["validation"]
    arrow = ds.with_format("arrow")
    items = script.tar_items(script.split_tars(data_dir), 0)
    if len(items) != len(ds):
        raise SystemExit(f"{len(items)} tar samples vs {len(ds)} HF rows")
    bad, n_img, n_eager = defaultdict(list), Counter(), Counter()
    t_tar = t_hf = 0.0

    def cmp(route, i, hf, row):
        def miss(field, msg):
            bad[f"{route}.{field}"].append(f"{i} {hf['order_id']}: {msg}")
        for k in ("order_id", "image_ids", "pose_only_in_colmap"):
            same = row[k] == hf[k] and (not isinstance(hf[k], list)
                                        or [type(x) for x in row[k]] == [type(x) for x in hf[k]])
            if not same:
                miss(k, f"{row[k]!r} vs {hf[k]!r}")
        for k in ("K", "R", "t"):  # exact Python floats (Arrow float32 -> float), as np.array(sample[k]) reads them
            x, y = np.array(row[k]), np.array(hf[k])
            if row[k] != hf[k] or x.dtype != y.dtype or x.shape != y.shape:
                miss(k, f"dtype {x.dtype}{x.shape} vs {y.dtype}{y.shape}, max|diff| "
                        f"{np.abs(x - y).max() if x.shape == y.shape else 'n/a'}")
        if not (isinstance(row["colmap"], bytes) and row["colmap"] == hf["colmap"]):
            miss("colmap", f"{type(row['colmap'])} {len(row['colmap'])} vs {type(hf['colmap'])} {len(hf['colmap'])}")
        for k in ("wf_vertices", "wf_edges", "wf_classifications"):  # GT only: HF stores float32 / int64
            x, y = np.asarray(row[k], dtype=np.float64), np.asarray(hf[k], dtype=np.float64)
            if x.shape != y.shape or not np.array_equal(x.astype(np.float32), y.astype(np.float32)):
                miss(k, f"{x.shape} vs {y.shape}")
        for kind in ("ade", "depth", "gestalt"):
            if len(row[kind]) != len(hf[kind]):
                miss(kind, f"{len(row[kind])} vs {len(hf[kind])} images")
                continue
            for j, (v, h) in enumerate(zip(row[kind], hf[kind])):
                n_img[route] += 1
                n_eager[route] += not isinstance(v, dict)
                p = _image_to_pil(v)  # what SampleImages does with the value
                if p.mode != h.mode or p.size != h.size or not np.array_equal(np.asarray(p), np.asarray(h)):
                    miss(kind, f"image {j}: {p.mode}{p.size} vs {h.mode}{h.size}")

    for i, (oid, ref) in enumerate(items):
        hf = ds[i]
        if oid != hf["order_id"]:
            bad["order"].append(f"{i}: tar {oid} vs HF {hf['order_id']}")
        t = time.perf_counter()
        row = decode_tar_sample(ref[2], read_tar_members(ref[1], ref[3]))
        t_tar += time.perf_counter() - t
        cmp("tar", i, hf, row)
        t = time.perf_counter()
        row = hf_row_images(arrow[i].to_pylist()[0])
        t_hf += time.perf_counter() - t
        cmp("hf_worker", i, hf, row)
    res = {"n_samples": len(items), "tars": [str(p) for p in tar_files(a.tars)],
           "n_images_compared": dict(n_img), "n_images_decoded_eagerly": dict(n_eager),
           "ms_per_sample": {"tar_read_decode": 1e3 * t_tar / len(items), "hf_arrow_row": 1e3 * t_hf / len(items)},
           "n_mismatches": {k: len(v) for k, v in bad.items()}, "mismatches": {k: v[:20] for k, v in bad.items()}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    if bad:
        raise SystemExit("tarcheck FAILED")


def cmd_stacks(a):
    """Top-N inclusive / self table from a `py-spy record --format raw` file, restricted to stacks containing --filter."""
    incl, self_, n = defaultdict(int), defaultdict(int), 0
    for line in open(a.raw):
        stack, cnt = line.rstrip("\n").rsplit(" ", 1)
        frames = stack.split(";")
        if a.filter not in stack:
            continue
        cnt = int(cnt)
        n += cnt
        for f in set(frames):
            incl[f] += cnt
        self_[frames[-1]] += cnt
    if n == 0:
        raise SystemExit(f"no samples contain {a.filter!r}")
    res = {"raw": a.raw, "filter": a.filter, "n_samples": n,
           "inclusive": [(f, c, round(100 * c / n, 1)) for f, c in sorted(incl.items(), key=lambda x: -x[1])[:a.top]],
           "self": [(f, c, round(100 * c / n, 1)) for f, c in sorted(self_.items(), key=lambda x: -x[1])[:a.top]]}
    json.dump(res, open(a.out, "w"), indent=1)
    for k in ("inclusive", "self"):
        print(f"== {k} (% of {n} samples containing {a.filter!r})")
        for f, c, pct in res[k]:
            print(f"{pct:6.1f}% {c:7d}  {f[:150]}")


def _score_one(args):
    from hoho2025.metric_helper import hss
    oid, pv, pe, gv, ge = args
    try:
        r = hss(pv, pe, gv, ge)
        return {"order_id": oid, "hss": float(r.hss), "f1": float(r.f1), "iou": float(r.iou), "error": None}
    except Exception as e:  # counted and reported; scored 0 exactly like run_sanity_check
        return {"order_id": oid, "hss": 0.0, "f1": 0.0, "iou": 0.0, "error": f"{type(e).__name__}: {e}"}


def load_gt(src, tars):
    import_src(src)
    import webdataset as wds
    from data.dataset import decode_wds_sample
    gt = {}
    for s in wds.WebDataset([str(t) for t in tar_files(tars)], shardshuffle=False, empty_check=False):
        d = decode_wds_sample(s)
        if d["order_id"] in gt:
            raise RuntimeError(f"duplicate order_id {d['order_id']} in tars")
        gt[d["order_id"]] = (np.asarray(d["wf_vertices"]), np.asarray(d["wf_edges"]))
    return gt


def cmd_score(a):
    import multiprocessing as mp
    preds = json.load(open(a.preds))
    gt = load_gt(a.src, a.tars)
    pids = [p["order_id"] for p in preds]
    if len(set(pids)) != len(pids) or not set(pids) <= set(gt) or (set(pids) != set(gt) and not a.partial):
        raise SystemExit(f"prediction/GT order_id mismatch: {len(pids)} preds ({len(set(pids))} unique), "
                         f"{len(gt)} GT, {len(set(pids) - set(gt))} unknown, {len(set(gt) - set(pids))} missing")
    jobs = [(p["order_id"], np.asarray(p["wf_vertices"], dtype=float), [(int(i), int(j)) for i, j in p["wf_edges"]],
             *gt[p["order_id"]]) for p in preds]
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = pool.map(_score_one, jobs, chunksize=1)
    for r, j in zip(rows, jobs):
        r.update(n_v=len(j[1]), n_e=len(j[2]), gt_n_v=len(j[3]), gt_n_e=len(j[4]))
    res = {"preds": str(Path(a.preds).resolve()), "n": len(rows), "n_gt": len(gt),
           "n_metric_errors": sum(r["error"] is not None for r in rows),
           **{f"mean_{k}": float(np.mean([r[k] for r in rows])) for k in ("hss", "f1", "iou")}, "rows": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


def cmd_compare(a):
    from scipy.optimize import linear_sum_assignment
    sa, sb = (json.load(open(p)) for p in (a.a, a.b))
    pa, pb = ({p["order_id"]: p for p in json.load(open(f))} for f in (a.preds_a, a.preds_b))
    ra, rb = ({r["order_id"]: r for r in s["rows"]} for s in (sa, sb))
    if not (set(ra) == set(rb) == set(pa) == set(pb)):
        raise SystemExit("order_id sets differ between the scored / prediction files")
    oids = sorted(ra)
    d = {k: np.array([rb[o][k] - ra[o][k] for o in oids]) for k in ("hss", "f1", "iou")}
    same_nv = same_ne = same_edges = bitident = 0
    match_d, per_max = [], []
    for o in oids:
        va, vb = np.asarray(pa[o]["wf_vertices"], float).reshape(-1, 3), np.asarray(pb[o]["wf_vertices"], float).reshape(-1, 3)
        ea, eb = pa[o]["wf_edges"], pb[o]["wf_edges"]
        bitident += va.shape == vb.shape and np.array_equal(va, vb) and ea == eb
        same_nv += len(va) == len(vb)
        same_ne += len(ea) == len(eb)
        D = np.linalg.norm(va[:, None] - vb[None], axis=-1)
        r, c = linear_sum_assignment(D)
        match_d.extend(D[r, c])
        per_max.append(D[r, c].max())
        if len(va) == len(vb):
            b2a = np.empty(len(vb), int)
            b2a[c] = r
            same_edges += ({tuple(sorted(map(int, e))) for e in ea}
                           == {tuple(sorted((int(b2a[i]), int(b2a[j])))) for i, j in eb})
    n = len(oids)
    res = {"n": n, "a": a.a, "b": a.b,
           **{f"mean_{k}_{w}": float(np.mean([s[k] for s in r.values()])) for k in ("hss", "f1", "iou")
              for w, r in (("a", ra), ("b", rb))},
           **{f"ratio_{k}_b_over_a": float(np.mean([rb[o][k] for o in oids]) / np.mean([ra[o][k] for o in oids]))
              for k in ("hss", "f1", "iou")},
           "abs_delta": {k: dist(np.abs(v)) for k, v in d.items()},
           "frac_bit_identical": bitident / n, "frac_same_n_vertices": same_nv / n, "frac_same_n_edges": same_ne / n,
           "frac_same_edge_set_after_matching": same_edges / n,
           "matched_vertex_dist_m": dist(match_d), "per_sample_max_matched_dist_m": dist(per_max),
           "n_metric_errors": {"a": sa["n_metric_errors"], "b": sb["n_metric_errors"]}}
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


_PRE = {}


def preprocess_call(script, sample, n_pts, use_depth):
    """The source's stage-1 preprocessing call (released COLMAP order)."""
    if hasattr(script, "read_colmap_zip"):
        return script.preprocess_sample(sample, n_pts, use_depth, 0.1, True, colmap_order="pycolmap")
    return script.preprocess_sample(sample, n_pts, use_depth, 0.1, True)


def _pre_one(i):
    pre = preprocess_call(_PRE["script"], _PRE["ds"][i], _PRE["n_pts"], _PRE["use_depth"])
    return i, pre["scene"], pre["cache"]


def preprocess_all(script, ds, n, n_pts, use_depth, workers):
    """Stage-1 preprocessing of the first n rows in forked CPU workers (call before any CUDA init);
    raw rows and COLMAP records are re-read in the parent. -> [(raw_sample, colmap_rec, scene, cache)]."""
    import multiprocessing as mp
    _PRE.update(ds=ds, script=script, n_pts=n_pts, use_depth=use_depth)
    pool = mp.get_context("fork").Pool(workers)
    res = {i: (sc, ca) for i, sc, ca in pool.imap_unordered(_pre_one, range(n))}
    pool.close()  # (not terminate: pycolmap's signal handler would dump every worker's stack)
    pool.join()
    read = (lambda b: script.read_colmap_zip(b, order="pycolmap")) if hasattr(script, "read_colmap_zip") \
        else script.read_colmap_rec
    return [(ds[i], read(ds[i]["colmap"]), *res[i]) for i in range(n)]


def bench_setup(a):
    """Dataset + up-front preprocessing (no CUDA yet), then models/config exactly as script.main builds them."""
    import torch
    data_dir, _ = setup_work(a.work, a.tars, a.loader)
    script = import_src(a.src)
    src = Path(a.src).resolve()
    ds = build_dataset(script, data_dir)["validation"]
    n = len(ds) if a.limit == 0 else min(a.limit, len(ds))
    ck = torch.load(src / CKPT1, map_location="cpu", weights_only=False)["args"]
    batched = hasattr(script, "stage1_predict_batch")
    extra = (["--seed", str(a.seed)] + a.script_args.split()) if batched else []
    if a.script_args and not batched:
        raise SystemExit("--script-args needs a batched source")
    args = script.parse_args(released_argv(src, extra))
    n_pts = args.n_pts if args.n_pts is not None else int(ck["n_pts"])
    t = time.perf_counter()
    items = preprocess_all(script, ds, n, n_pts, bool(ck["use_depth"]), a.prep_workers)
    t_pre = time.perf_counter() - t
    device = torch.device("cuda")
    model, _ = script.load_model(src / CKPT1, device)
    params = json.load(open(src / "params.json"))
    cfg = script._build_stage2_cfg(args, params, device)

    def make_cfg(seed, script_args):  # another seed / flag variant on the same preprocessed items
        model._graphs.clear()  # graphs captured under the previous variant's global flags (TF32, SDPA backend)
        args_v = script.parse_args(released_argv(src, ["--seed", str(seed)] + script_args.split()))
        return args_v, script._build_stage2_cfg(args_v, params, device)
    bench_setup.make_cfg = make_cfg
    return script, items, model, cfg, args, device, t_pre, batched


def kernel_shares(prof):
    """Self device time per kernel class from a torch.profiler run (ms)."""
    cls, top = defaultdict(float), []
    for e in prof.key_averages():
        if e.self_device_time_total <= 0:
            continue
        k = e.key.lower()
        c = ("attention" if any(x in k for x in ("fmha", "attention", "flash")) else
             "gemm" if any(x in k for x in ("gemm", "cutlass", "xmma", "sm90_", "sm80_", "ampere_", "cublas", "nvjet")) else
             "fps_triton" if "_fps_kernel" in k else
             "other")
        cls[c] += e.self_device_time_total / 1e3
        top.append((e.self_device_time_total / 1e3, e.count, e.key[:120]))
    tot = sum(cls.values())
    return {"ms": dict(cls), "share": {k: v / tot for k, v in cls.items()}, "total_ms": tot,
            "top_kernels_ms_count": sorted(top, reverse=True)[:25]}


def batched_pass(script, items, S, model, cfg, args, device, tim):
    """Two-stage prediction of all items in chunks of S with the batched API (union hull + released
    fallbacks). GPU-path seconds exclude the host stage-2 build and the selection."""
    pc = time.perf_counter
    preds, t = [], defaultdict(float)
    cnt = defaultdict(int)
    for b0 in range(0, len(items), S):
        chunk = items[b0:b0 + S]
        oids = [str(r["order_id"]) for r, *_ in chunk]
        _BENCH_STAGE["st"] = "s1"
        t0 = pc()
        s1 = script.stage1_predict_batch(model, [c[2] for c in chunk], oids, cfg, args.n_sample_steps,
                                         args.validity_thresh, device, tim)
        t["gpu"] += pc() - t0
        t0 = pc()
        built = [script.build_stage2_union_sample(r, c, s1[j], cfg, ca) for j, (r, c, _s, ca) in enumerate(chunk)]
        t["s2_build_host"] += pc() - t0
        ok = [j for j, x in enumerate(built) if x is not None]
        _BENCH_STAGE["st"] = "s2"
        t0 = pc()
        s2 = dict(zip(ok, script.stage2_predict_batch(cfg, [built[j] for j in ok], [oids[j] for j in ok],
                                                      [0] * len(ok), device, tim) if ok else []))
        t["gpu"] += pc() - t0
        for j, (r, c, _s, ca) in enumerate(chunk):
            seed_results = script.merge_stage_members(s1[j], s2[j]) if j in s2 else []
            n_valid = cfg.ensemble_n if j in s2 else 0
            if not seed_results:
                t0 = pc()
                seed_results, nv = per_seed_stage2(script, r, c, s1[j], cfg, device, ca, 1 if j in s2 else 0)
                t["per_seed_fallback_incl_build"] += pc() - t0
                cnt["per_seed_fallback"] += 1
                n_valid += nv
            t0 = pc()
            v, e = script.select_ensemble(seed_results, n_valid, cfg)
            t["select_host"] += pc() - t0
            preds.append({"order_id": oids[j], "wf_vertices": np.asarray(v, dtype=float).tolist(),
                          "wf_edges": [(int(x), int(y)) for x, y in e]})
    return preds, t, cnt


def per_seed_stage2(script, r, c, s1_runs, cfg, device, cache, enc_base):
    """The released per-seed stage 2 of one sample (script._Worker._per_seed + seed, GPU part inline)."""
    built = [script.build_stage2_seed_sample(r, c, v, e, cfg, cache) for v, e, _l in s1_runs]
    idx = [i for i, b in enumerate(built) if b is not None]
    runs = (script.stage2_predict_batch(cfg, [built[i] for i in idx], [str(r["order_id"])] * len(idx),
                                        [enc_base + i for i in idx], device) if idx else [])
    by = dict(zip(idx, (x[0] for x in runs)))
    return (script.merge_stage_members(s1_runs, [by[i] if i in by else script._NO_MEMBER
                                                 for i in range(len(s1_runs))]), len(idx))


def legacy_pass(script, rec, items, model, cfg, args, device):
    """Released per-sample predict_two_stage of a baseline source; host stage-2 build and selection
    time is measured inside and subtracted to get the GPU-path seconds."""
    pc = time.perf_counter
    preds, t = [], defaultdict(float)
    for r, c, sc, ca in items:
        oid = str(r["order_id"])
        rec.cur_oid = rec.tl.oid = oid
        rec.enc_count = defaultdict(int)
        rec.host = 0.0
        t0 = pc()
        v, e = script.predict_two_stage(raw_sample=r, colmap_rec=c, stage1_scene=sc, stage1_model=model,
                                        stage1_n_steps=args.n_sample_steps,
                                        stage1_validity_thresh=args.validity_thresh, stage2_cfg=cfg,
                                        device=device, preprocess_cache=ca)
        t["gpu"] += pc() - t0 - rec.host
        t["host_build_select"] += rec.host
        preds.append({"order_id": oid, "wf_vertices": np.asarray(v, dtype=float).tolist(),
                      "wf_edges": [(int(x), int(y)) for x, y in e]})
    return preds, t, {}


_BENCH_STAGE = {"st": None}


def cmd_gpubench(a):
    """GPU-only throughput: preprocess up front, then time only the GPU path (stage-1/stage-2 encode +
    denoise + decode) per batch size S; writes predictions per S for score/compare."""
    import torch
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    script, items, model, cfg, args, device, t_pre, batched = bench_setup(a)
    rec = Rec()
    res = {"env": env_facts(), "src": str(Path(a.src).resolve()), "seed": a.seed, "n": len(items),
           "script_args": a.script_args, "batched": batched, "profile": a.profile, "t_preprocess_all": t_pre,
           "cfg": {k: getattr(cfg, k) for k in ("seed", "encoder_bf16", "denoiser_bf16", "cuda_graph")} if batched else None,
           "tf32": torch.backends.cuda.matmul.allow_tf32, "runs": {}}
    if batched and (cfg.ensemble_strategy != "union_hull" or cfg.ensemble_n < 2):
        raise SystemExit("gpubench reproduces the union-hull ensemble path only")
    if a.fps_ref:  # every masked_fps call also runs the frozen baseline's FPS; indices must be identical
        import models.scene_encoder as SE
        ref = importlib_module(load_pkg("models_base", Path(a.fps_ref).resolve() / "models"), "scene_encoder").masked_fps
        new = SE.masked_fps

        def masked_fps_checked(xyz, mask, n_pool):
            o = new(xyz, mask, n_pool)
            eq = (o == ref(xyz, mask, n_pool)).all(dim=1)
            key = f"{_BENCH_STAGE['st']}"
            res.setdefault("fps_check", {}).setdefault(key, [0, 0])
            res["fps_check"][key][0] += int(eq.sum())
            res["fps_check"][key][1] += int(eq.numel())
            return o
        SE.masked_fps = masked_fps_checked
    if a.profile and batched:
        import models.scene_encoder as SE
        import models.denoiser as D
        fps, heads = SE.masked_fps, D.VertexDenoiser.heads

        def masked_fps(*x, **k):
            cuda_sync()
            t0 = time.perf_counter()
            o = fps(*x, **k)
            cuda_sync()
            rec.g[f"{_BENCH_STAGE['st']}.fps"] = rec.g.get(f"{_BENCH_STAGE['st']}.fps", 0.0) + time.perf_counter() - t0
            return o
        SE.masked_fps = masked_fps

        def timed_heads(self, h):
            if torch.cuda.is_current_stream_capturing():  # inside a CUDA-graph capture: untimed
                return heads(self, h)
            cuda_sync()
            t0 = time.perf_counter()
            o = heads(self, h)
            cuda_sync()
            key = f"{_BENCH_STAGE['st']}.edge_valid_heads"
            rec.g[key] = rec.g.get(key, 0.0) + time.perf_counter() - t0
            return o
        D.VertexDenoiser.heads = timed_heads
    if not batched:
        for st, m in (("s1", model), ("s2", cfg.model)):
            instrument_model(rec, m, st, a.profile, a.seed)

        def host(fn):
            def w(*x, **k):
                t0 = time.perf_counter()
                try:
                    return fn(*x, **k)
                finally:
                    rec.host += time.perf_counter() - t0
            return w
        for nme, key in (("build_stage2_scene", "s2.build"), ("stage2_row_to_sample", "s2.row_to_sample")):
            setattr(script, nme, host(timed(rec, key, getattr(script, nme), a.profile)))
        for nme in ("_medoid_rank", "_medoid_select_idx", "_confidence_select_idx", "_refine_positions",
                    "_vote_edges"):
            setattr(script, nme, host(getattr(script, nme)))
        if a.profile:
            script._stage1_seed_ensemble = timed(rec, "s1.ensemble", script._stage1_seed_ensemble, True)
            script._predict_union_hull_ensemble = timed(rec, "s2.union_hull", script._predict_union_hull_ensemble, True)
    if a.variants and not batched:
        raise SystemExit("--variants needs a batched source")
    combos = ([(f"{nm}_s{sd}", sd, va) for nm, va in (x.split(":", 1) for x in a.variants.split(";"))
               for sd in map(int, a.seeds.split(","))] if a.variants else [("", a.seed, a.script_args)])
    for tag, seed, sargs in combos:
        if tag:
            args, cfg = bench_setup.make_cfg(seed, sargs)
        gpubench_combo(a, tag, seed, sargs, script, items, model, cfg, args, device, batched, rec, res, out)
    json.dump(res, open(out / "metrics.json", "w"), indent=1, default=str)


def gpubench_combo(a, tag, seed, sargs, script, items, model, cfg, args, device, batched, rec, res, out):
    import torch
    for S in [int(x) for x in a.S.split(",")]:
        if not batched and S != 1:
            raise SystemExit("baseline sources run with S=1 only")
        tim = defaultdict(float) if a.profile else None
        run = (lambda its: batched_pass(script, its, S, model, cfg, args, device, tim)) if batched else \
              (lambda its: legacy_pass(script, rec, its, model, cfg, args, device))
        t0 = time.perf_counter()
        run(items[:S])  # warm-up (allocator, cuBLAS heuristics, compile / graph capture); discarded
        if len(items) % S:  # ... and the shape of the last, smaller batch
            run(items[:len(items) % S])
        t_warm = time.perf_counter() - t0
        if tim is not None:
            tim.clear()
        rec.g.clear()
        rec.ph.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        preds, t, cnt = run(items)
        wall = time.perf_counter() - t0
        n = len(items)
        r = {"S": S, "seed": seed, "script_args": sargs, "tf32": torch.backends.cuda.matmul.allow_tf32,
             "cfg": {**{k: getattr(cfg, k) for k in ("seed", "encoder_bf16", "denoiser_bf16", "cuda_graph", "compile")},
                     "fps_backend": script.models.scene_encoder.FPS_BACKEND} if batched else None,
             "warmup_first_batch_s": t_warm, "wall_s": wall, "gpu_path_s": t["gpu"], "gpu_samples_per_s": n / t["gpu"],
             "times_s": dict(t), "counts": dict(cnt),
             "peak_mem_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
             "peak_mem_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20}
        if a.profile:
            if batched:
                r["phase_ms_per_sample"] = {k: 1e3 * v / n for k, v in {**tim, **rec.g}.items()}
            else:
                oids = [str(x[0]["order_id"]) for x in items]
                for o in oids:
                    add_remainders(rec.ph[o])
                keys = sorted({p for o in oids for p in rec.ph[o]})
                r["phase_ms_per_sample"] = {p: 1e3 * float(np.mean([rec.ph[o][p] for o in oids])) for p in keys}
        if a.kernel_profile:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                run(items[:a.kernel_profile])
                torch.cuda.synchronize()
            r["kernel_classes"] = kernel_shares(prof)
        (out / tag / f"S{S}").mkdir(parents=True)
        json.dump(preds, open(out / tag / f"S{S}" / "submission.json", "w"))
        res["runs"][f"{tag}/S{S}" if tag else str(S)] = r
        print(json.dumps({"tag": tag, **r}, indent=1, default=str), flush=True)


def importlib_module(pkg, sub):
    import importlib
    return importlib.import_module(f"{pkg.__name__}.{sub}")


def load_pkg(name, path):
    """Import the package directory `path` under the module name `name` (e.g. a frozen baseline `models`)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(path) / "__init__.py",
                                                  submodule_search_locations=[str(path)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def baseline_twin(base, model):
    """The frozen baseline's module classes built with `model`'s architecture and weights (strict)."""
    import importlib
    SE = importlib.import_module(f"{base.__name__}.scene_encoder")
    DN = importlib.import_module(f"{base.__name__}.denoiser")
    enc, den = model.scene_encoder, model.denoiser
    e = SE.SceneEncoder(d_model=enc.d_model, n_heads=enc.full_blocks[0].attn.n_heads,
                        d_ff=enc.full_blocks[0].ff[0].out_features, n_full_layers=len(enc.full_blocks),
                        n_pool=enc.n_pool, n_pool_cross_layers=len(enc.pool_cross_blocks),
                        n_pool_layers=len(enc.pool_blocks), use_rgb=enc.use_rgb)
    d = DN.VertexDenoiser(d_model=den.d_model, n_heads=den.blocks[0].self_attn.n_heads, n_layers=len(den.blocks),
                          d_ff=den.blocks[0].ff[0].out_features, k_verts=den.k_verts)
    e.load_state_dict(enc.state_dict(), strict=True)
    d.load_state_dict(den.state_dict(), strict=True)
    return e.to(enc.pool_queries.device).eval(), d.to(enc.pool_queries.device).eval()


def rel_err(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def cmd_velcheck(a):
    """Debug check: new encoder / denoiser (generic and fast path) / full ODE vs the frozen baseline
    modules for identical inputs on real validation samples (both stages)."""
    import torch
    script, items, model, cfg, args, device, _, batched = bench_setup(a)
    if not batched:
        raise SystemExit("velcheck needs a batched --src")
    base = load_pkg("models_base", Path(a.base).resolve() / "models")
    torch.backends.cuda.matmul.allow_tf32 = False
    res, worst = [], 0.0
    with torch.inference_mode():
        for r, c, sc, ca in items:
            oid = str(r["order_id"])
            s1 = script.stage1_predict_batch(model, [sc], [oid], cfg, args.n_sample_steps, args.validity_thresh, device)[0]
            s2s = script.build_stage2_union_sample(r, c, s1, cfg, ca)
            for st, m, batch in (("s1", model, script.scenes_to_batch([sc], device)),
                                 ("s2", cfg.model, None if s2s is None else script._stage2_samples_to_batch([s2s], device))):
                if batch is None:
                    continue
                be, bd = baseline_twin(base, m)
                fb, xb = be(batch["scene_xyz"], batch["scene_type_ids"], batch["scene_gestalt_ids"], batch["scene_ade_ids"],
                            gestalt_id2=batch["scene_gestalt_id2"], gestalt_w1=batch["scene_gestalt_w1"],
                            scene_geom_conf=batch["scene_geom_conf"], scene_sem_conf=batch["scene_sem_conf"],
                            scene_rgb=batch["scene_rgb"])
                fn, xn = m.encode(batch, False)
                row = {"order_id": oid, "stage": st, "enc_feat_rel": rel_err(fn, fb),
                       "enc_anchor_equal": bool(torch.equal(xn, xb))}
                M, K = 16, m.denoiser.k_verts
                g = torch.Generator(device=device).manual_seed(0)
                x = 0.5 * torch.randn(M, K, 3, device=device, generator=g)
                n_steps = args.n_sample_steps if st == "s1" else cfg.n_sample_steps
                tgrid = torch.tensor([i * (1.0 / n_steps) for i in range(n_steps)], dtype=torch.float32, device=device)
                stt = m.denoiser.prepare(fb, xb, tgrid, torch.float32)
                for i in (0, n_steps // 2, n_steps - 1):
                    tt = torch.full((M,), float(tgrid[i]), device=device)
                    vb, lb, eb = bd(x, tt, fb.expand(M, -1, -1), xb.expand(M, -1, -1))
                    vg, lg, eg = m.denoiser(x, tt, fb.expand(M, -1, -1), xb.expand(M, -1, -1))
                    h = m.denoiser.hidden(x, i, stt, False)
                    vf, (lf, ef) = m.denoiser.v_head(h), m.denoiser.heads(h)
                    for nm, (p, q) in {"v_generic": (vg, vb), "valid_generic": (lg, lb), "edge_generic": (eg, eb),
                                       "v_fast": (vf, vb), "valid_fast": (lf, lb), "edge_fast": (ef, eb)}.items():
                        row[f"{nm}_t{i}"] = rel_err(p, q)
                # full Euler ODE (released loop on the baseline modules vs integrate), same x0 and encodings
                xr = x
                for i in range(n_steps):
                    v, lr, er = bd(xr, torch.full((M,), i * (1.0 / n_steps), device=device),
                                   fb.expand(M, -1, -1), xb.expand(M, -1, -1))
                    xr = xr + (1.0 / n_steps) * v
                xi, li, ei = m.integrate(fb, xb, x, n_steps, 1, False)
                row.update(ode_x_maxabs=float((xi - xr).abs().max()), ode_x_rel=rel_err(xi, xr),
                           ode_valid_rel=rel_err(li, lr), ode_edge_rel=rel_err(ei, er),
                           ode_valid_sign_flips=int(((li > 0) != (lr > 0)).sum()),
                           ode_edge_sign_flips=int(((ei > 0) != (er > 0)).sum()))
                worst = max(worst, row["enc_feat_rel"], *(v for k, v in row.items() if "_t" in k))
                if st == "s1":  # single-stage path (predict_split without stage 2): predict_wireframe
                    import importlib
                    WD = importlib.import_module(f"{base.__name__}.diffusion").WireframeDiffusion
                    bm = WD(be, bd, noise_sigma_xyz=m.noise_sigma_xyz, init_from_scene=m.init_from_scene,
                            scene_init_jitter=m.scene_init_jitter).eval()
                    # reseed right after each encoder (the released pairing): the baseline FPS draws rand_like
                    hooks = [e.register_forward_hook(lambda *_: torch.manual_seed(0) and None) for e in (be, m.scene_encoder)]
                    vb_, eb_ = bm.predict_wireframe(batch, n_steps=n_steps, validity_thresh=args.validity_thresh)
                    vn_, en_ = m.predict_wireframe(batch, n_steps=n_steps, validity_thresh=args.validity_thresh)
                    for hk in hooks:
                        hk.remove()
                    row.update(pw_same_n_verts=len(vb_) == len(vn_), pw_same_edges=eb_ == en_,
                               pw_max_vert_diff_m=float(np.abs(vb_ - vn_).max()) if len(vb_) == len(vn_) else None)
                res.append(row)
                print(json.dumps(row), flush=True)
    json.dump({"rows": res, "worst_rel": worst, "tol": a.tol}, open(a.out, "w"), indent=1)
    print(f"worst relative error {worst:.3e} (tol {a.tol:.0e})", flush=True)
    if worst > a.tol or not all(r["enc_anchor_equal"] for r in res):
        raise SystemExit("velcheck FAILED")


def cmd_fpsbench(a):
    """G3: (1) bitwise check of the Triton kernel's distance formula variants against torch's
    (xyz - p).norm(dim=-1); (2) index equality baseline FPS vs torch loop vs Triton on the real stage-1
    scenes; (3) timing of the three implementations at stage-1/stage-2 shapes and several batch sizes."""
    import torch
    script, items, model, cfg, args, device, _, batched = bench_setup(a)
    import models.scene_encoder as SE  # (from --src, on sys.path after bench_setup)
    import models.fps_triton as FT
    base_fps = importlib_module(load_pkg("models_base", Path(a.base).resolve() / "models"), "scene_encoder").masked_fps
    enc = model.scene_encoder
    res = {"variants": {}, "equality": {}, "timing_ms": {}}
    batch = script.scenes_to_batch([x[2] for x in items], device)
    xyz_all = batch["scene_xyz"].float()
    g = torch.Generator(device=device).manual_seed(0)
    pts = {"uniform": 4 * torch.rand(4_000_000, 3, device=device, generator=g) - 2,
           "normal": torch.randn(4_000_000, 3, device=device, generator=g),
           "scenes": xyz_all.reshape(-1, 3)}
    orders = {"(x2+y2)+z2": lambda a, b, c: (a + b) + c, "(x2+z2)+y2": lambda a, b, c: (a + c) + b,
              "x2+(y2+z2)": lambda a, b, c: a + (b + c)}
    res["torch_orders"] = {}
    for nm, f in orders.items():  # which unfused summation order reproduces torch's norm?
        n_bad = 0
        for P in pts.values():
            for j in range(8):
                d = P - P[(j * 7919) % P.shape[0]][None]
                n_bad += int((f(d[:, 0] * d[:, 0], d[:, 1] * d[:, 1], d[:, 2] * d[:, 2]).sqrt() != d.norm(dim=-1)).sum())
        res["torch_orders"][nm] = n_bad
    print("torch summation orders vs norm (mismatches):", res["torch_orders"], flush=True)
    res["kernel_dist_mismatches"] = {
        nm: sum(int((FT.point_dist(P, P[(j * 7919) % P.shape[0]]) != (P - P[(j * 7919) % P.shape[0]][None]).norm(dim=-1)).sum())
                for j in range(8)) for nm, P in pts.items()}
    print("Triton distance vs torch norm (mismatches):", res["kernel_dist_mismatches"], flush=True)

    def prio(b):
        gi, ai = b["scene_gestalt_ids"], b["scene_ade_ids"]
        return ((gi[..., None] == enc.tier1_ids).any(-1)
                | ((gi[..., None] == enc.tier2_ids).any(-1) & (ai[..., None] == enc.house_ade_ids).any(-1)))
    mask_all = prio(batch)
    impls = {"base": base_fps, "torch": lambda *x: (setattr(SE, "FPS_BACKEND", "torch"), SE.masked_fps(*x))[1],
             "triton": FT.masked_fps_triton}
    ref = torch.cat([base_fps(xyz_all[i:i + 16], mask_all[i:i + 16], enc.n_pool) for i in range(0, len(items), 16)])
    for nm in ("torch", "triton"):
        o = torch.cat([impls[nm](xyz_all[i:i + 16], mask_all[i:i + 16], enc.n_pool) for i in range(0, len(items), 16)])
        eq = (o == ref).all(dim=1)
        res["equality"][nm] = {"rows_equal": int(eq.sum()), "rows": int(eq.numel()),
                               "first_mismatch_k": [int((o[r] != ref[r]).nonzero()[0]) for r in (~eq).nonzero().flatten()[:10]]}
    print("index equality vs baseline (stage-1 scenes):", res["equality"], flush=True)
    for N in (8192, 16384):
        for B in (1, 8, 16):
            idx = torch.arange(B, device=device) % xyz_all.shape[0]
            xb = xyz_all[idx]
            mb = mask_all[idx]
            if N > xb.shape[1]:  # stage-2 size: two scenes concatenated (timing only)
                xb, mb = torch.cat([xb, xb.flip(0)], 1), torch.cat([mb, mb.flip(0)], 1)
            for nm, fn in impls.items():
                fn(xb, mb, enc.n_pool)
                ts = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    fn(xb, mb, enc.n_pool)
                    torch.cuda.synchronize()
                    ts.append(1e3 * (time.perf_counter() - t0))
                res["timing_ms"][f"N{N}_B{B}_{nm}"] = float(np.median(ts))
    print(json.dumps(res["timing_ms"], indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def cmd_arch(a):
    script = import_src(a.src)
    import torch
    src = Path(a.src).resolve()
    res = {}
    for name in (CKPT1, CKPT2):
        ck = torch.load(src / name, map_location="cpu", weights_only=False)
        args = ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"])
        res[name] = {"args": args, "step": ck["step"] if "step" in ck else None,
                     "best_hss": ck["best_hss"] if "best_hss" in ck else None, "top_keys": sorted(ck)}
    cpu = torch.device("cpu")
    args = script.parse_args(released_argv(src))
    params = json.load(open(src / "params.json"))
    m1, _ = script.load_model(src / CKPT1, cpu)
    cfg = script._build_stage2_cfg(args, params, cpu)
    res["stage2_cfg"] = {k: getattr(cfg, k) for k in cfg.__slots__ if k != "model"}
    res["cli_args"] = vars(args)

    def count(mod):
        return sum(p.numel() for p in mod.parameters())

    def tree(m):
        t = {"total": count(m)}
        for part in ("scene_encoder", "denoiser"):
            sub = getattr(m, part)
            t[part] = {"total": count(sub), **{n: count(c) for n, c in sub.named_children()},
                       **{n: p.numel() for n, p in sub.named_parameters(recurse=False)}}
        return t
    res["param_counts"] = {"stage1": tree(m1), "stage2": tree(cfg.model)}
    res["model_flags"] = {st: {k: getattr(m, k) for k in ("noise_sigma_xyz", "init_from_scene", "scene_init_jitter",
                                                           "init_from_encoder_head", "xyz_clip")}
                          | {"predict_query_xyz": m.scene_encoder.predict_query_xyz, "n_pool": m.scene_encoder.n_pool,
                             "use_rgb": m.scene_encoder.use_rgb, "k_verts": m.denoiser.k_verts}
                          for st, m in (("stage1", m1), ("stage2", cfg.model))}
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "cli_args"}, indent=1, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "cprofile"):
        q = sp.add_parser(name)
        q.add_argument("--src", required=True, help="dir containing script.py (+ checkpoints, params.json)")
        q.add_argument("--tars", required=True, help="dir with the validation *.tar files (or one tar)")
        q.add_argument("--loader", required=True, help="trainval HF loading script, copied in as " + LOADER)
        q.add_argument("--work", required=True, help="job-local dir: data layout + HF datasets cache")
        q.add_argument("--out", required=True, help="new output dir")
    run = sp.choices["run"]
    run.add_argument("--seed", type=int, default=None, help="paired per-sample torch reseed after each scene encode")
    run.add_argument("--profile", action="store_true", help="CUDA-synchronised per-phase breakdown")
    run.add_argument("--limit", type=int, default=0, help="script.py --limit (0 = all)")
    run.add_argument("--native-seed", action="store_true",
                     help="pass --seed to script.py (batched sources) instead of the encoder reseed hooks")
    run.add_argument("--script-args", default="", help="extra script.py arguments, e.g. '--tf32 --encoder_bf16'")
    run.add_argument("--cpu", action="store_true", help="no GPU monitoring (use with --script-args '--device cpu')")
    cp = sp.choices["cprofile"]
    cp.add_argument("--n", type=int, required=True)
    cp.add_argument("--colmap-order", choices=("pycolmap", "file"), default="pycolmap",
                    help="preprocess_sample colmap_order (pipeline sources)")
    q = sp.add_parser("tarcheck")
    q.add_argument("--src", required=True, help="pipeline source (script.tar_items, data.dataset tar reader)")
    q.add_argument("--tars", required=True)
    q.add_argument("--loader", required=True, help="trainval HF loading script")
    q.add_argument("--work", required=True)
    q.add_argument("--out", required=True, help="output json")
    q = sp.add_parser("stacks")
    q.add_argument("--raw", required=True, help="py-spy record --format raw output")
    q.add_argument("--filter", required=True, help="keep only stacks containing this substring")
    q.add_argument("--top", type=int, default=40)
    q.add_argument("--out", required=True)
    q = sp.add_parser("score")
    q.add_argument("--src", required=True, help="dir with data/dataset.py (decode_wds_sample)")
    q.add_argument("--preds", required=True)
    q.add_argument("--tars", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--workers", type=int, required=True)
    q.add_argument("--partial", action="store_true", help="allow predictions for a subset of the GT (--limit runs)")
    q = sp.add_parser("compare")
    for k in ("--a", "--b", "--preds-a", "--preds-b"):
        q.add_argument(k, required=True)
    q.add_argument("--out", default=None)
    for name in ("gpubench", "velcheck", "fpsbench"):
        q = sp.add_parser(name)
        q.add_argument("--src", required=True)
        q.add_argument("--tars", required=True)
        q.add_argument("--loader", required=True)
        q.add_argument("--work", required=True)
        q.add_argument("--seed", type=int, required=True)
        q.add_argument("--limit", type=int, default=0, help="first N validation rows (0 = all)")
        q.add_argument("--prep-workers", type=int, default=16, help="forked preprocessing processes")
        q.add_argument("--script-args", default="", help="extra script.py arguments (batched sources only)")
    q = sp.choices["gpubench"]
    q.add_argument("--out", required=True, help="new output dir")
    q.add_argument("--S", default="1", help="comma-separated samples per GPU batch, e.g. 1,4,8,16")
    q.add_argument("--profile", action="store_true", help="CUDA-synchronised per-phase times (separate run)")
    q.add_argument("--kernel-profile", type=int, default=0, help="torch.profiler kernel classes over the first N samples")
    q.add_argument("--fps-ref", default=None, help="baseline source tree: check masked_fps index equality on every call")
    q.add_argument("--variants", default="", help="'name:script args;name2:args2' run on the same preprocessed "
                                                  "items for every seed in --seeds (outputs <out>/<name>_s<seed>/S<S>)")
    q.add_argument("--seeds", default="0", help="seeds for --variants, comma separated")
    q = sp.choices["fpsbench"]
    q.add_argument("--base", required=True, help="frozen baseline source tree (reference masked_fps)")
    q.add_argument("--out", required=True, help="output json")
    q = sp.choices["velcheck"]
    q.add_argument("--base", required=True, help="frozen baseline source tree (its models/ package is compared)")
    q.add_argument("--out", required=True, help="output json")
    q.add_argument("--tol", type=float, default=1e-4)
    q = sp.add_parser("arch")
    q.add_argument("--src", required=True)
    q.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "cprofile": cmd_cprofile, "stacks": cmd_stacks, "score": cmd_score, "compare": cmd_compare,
     "arch": cmd_arch, "gpubench": cmd_gpubench, "velcheck": cmd_velcheck, "fpsbench": cmd_fpsbench,
     "tarcheck": cmd_tarcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
