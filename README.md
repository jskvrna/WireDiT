# WireDiT: A Vertex-Slot Diffusion Transformer for 3D Wireframe Reconstruction

**WACV 2027**

[Jan Škvrna](https://jskvrna.github.io/), [Miroslav Purkrábek](https://mirapurkrabek.github.io/), [Lukáš Neumann](https://cmp.felk.cvut.cz/~neumann/) · [Visual Recognition Group, CTU in Prague](https://vrg.fel.cvut.cz/)

[Project page with an interactive 3D demo](https://jskvrna.github.io/WireDiT/) · [Paper (PDF)](https://jskvrna.github.io/WireDiT/assets/WireDiT.pdf)

<p align="center">
  <img src="assets/teaser.webp" alt="WireDiT reconstructions, from one house to 64" width="720">
</p>

Official implementation of the WACV 2027 paper. WireDiT reconstructs a 3D building wireframe from sparse observations (an SfM point cloud, scale-fitted monocular depth, camera poses and semantic segmentations) by conditional vertex-set generation: a flow-matching diffusion transformer denoises 64 vertex slots and predicts which of them are connected. This repository holds the inference and training code and the checkpoints for both benchmarks of the paper, street-level HoHo22k and airborne-LiDAR [Building3D](#wiredit-on-building3d).

## Results 📊

| HoHo22k, private test set | HSS ↑ | Vertex F1 ↑ | Edge IoU ↑ |
|---|---|---|---|
| **WireDiT** | **0.6542** | **0.7907** | 0.5665 |
| Hanning et al. | 0.6476 | 0.7506 | **0.5779** |
| Khanal | 0.6060 | 0.6955 | 0.5451 |

| Building3D Tallinn, test set | WED ↓ | ACO (m) ↓ | Corner F1 ↑ | Edge F1 ↑ |
|---|---|---|---|---|
| **WireDiT** | **0.216** | **0.17** | **0.90** | **0.82** |
| EdgeDiff+GREO | 0.225 | 0.22 | 0.86 | **0.82** |
| EdgeDiff | 0.255 | 0.22 | 0.84 | 0.79 |

The HoHo22k private test set is the hidden test set of the [S23DR 2026](https://s23dr.github.io/2026/) challenge at CVPR 2026, which WireDiT won 🏆 ([leaderboard](https://s23dr.github.io/2026/leaderboard.html)).

## Architecture ⚙️

<p align="center">
  <img src="assets/pipeline.webp" alt="The WireDiT pipeline, from the input point cloud to the refined wireframe" width="720">
</p>

WireDiT treats reconstruction as conditional generation of a vertex and edge set: 64 vertex slots, each only a 3D position, are moved onto the wireframe by a flow-matching DiT and edges are predicted as pair-wise binary classification.

- **Scene representation:** SfM points, points unprojected from scale-fitted depth and camera intrinsics and extrinsics form one normalised point cloud. Each point carries its position with a sinusoidal encoding, a source-type embedding, top-1 and top-2 Gestalt and ADE20k class embeddings and two confidence scalars. Stage 1 samples 8,192 points, roof-structure classes first.
- **Scene encoder:** Perceiver-style. An MLP and two self-attention layers contextualise all points. Then 1,024 queries pool them by cross-attention, followed by two more self-attention layers. Each query is a learned vector plus the encoding of a real scene point, picked by farthest-point sampling among the priority Gestalt classes, so every scene token keeps an anchored metric location.
- **Vertex-slot denoiser:** 12 DiT blocks with self-attention over the slots, cross-attention to a time token and the scene tokens, and AdaLN-Zero time conditioning. Heads predict a velocity per slot, slot validity and a logit for every slot pair.
- **Flow matching:** slots start from sampled scene points instead of Gaussian noise and follow 50 steps. Validity and edges are read once from the final state. In training, slots are assigned to ground-truth vertices by Hungarian matching on that initialisation.
- **Two stages:** stage 1 runs on the whole scene. Stage 2 resamples 16,384 points inside the stage-1 convex hull inflated by 0.5 m and refines the same slots from their stage-1 positions.
- **Consensus:** 16 trajectories share one stage-2 crop. The medoid wireframe is kept, and each of its vertices is averaged with the matching vertices of the other samples within 0.5 m. The edges stay those of the medoid.

## Setup

```bash
git clone https://github.com/jskvrna/WireDiT
cd WireDiT && uv sync                                    # Linux, about 7.5 GB
for f in test_checkpoint.pth test_checkpoint_stage2.pth building3d_tallinn.pth; do
    curl -LO https://github.com/jskvrna/WireDiT/releases/download/v1.0/$f    # checkpoints, 0.9 GB in total
done
```

The checkpoints are [release assets](https://github.com/jskvrna/WireDiT/releases), not files in this repository, and belong in the repository root. Mirror: [Google Drive](https://drive.google.com/drive/folders/15EeUVE4ndKmCES2nhlHo7QT5Ww7_lBsp?usp=sharing). The HoHo dataset is gated: accept its terms on the dataset page and run `hf auth login` once.

## Inference on HoHo22k 🚀

```bash
uv run python script.py --sanity --sanity_n 1                             # quick check on validation samples
uv run python script.py --params params.json --output submission.json    # full run in the S23DR submission format
```

- **Sanity check:** streams the first `--sanity_n` validation samples of `usm3d/hoho22k_2026_trainval` into `cache/` (13 MB for 1; `--sanity_n 0` takes all, 1.9 GB; `--sanity_data_dir` uses a local copy).
- **Full run:** reads shards from `/tmp/data`. If that is missing it downloads the gated test set named in `params.json`; pass `--data_dir <dir>` for a local copy.
- **Checkpoints:** `--ckpt` and `--stage2_ckpt` (default: the downloaded ones in the repository root).
- **SLURM:** `sbatch -p <partition> eval.slurm` or `eval_cpu.slurm`.
- **Output:** `submission.json` with `order_id`, `wf_vertices` and `wf_edges` per sample. A scene whose preprocessing fails gets an empty prediction, and the script exits with code 1.

### Speed ⚡

Full pipeline on the 170 validation scenes; one sample is a 16-member ensemble with 50 + 50 sampling steps.

| Hardware | Setting | Samples/s | 170 scenes, total |
|---|---|---|---|
| H200 | default | 5.1 | 44 s |
| H200 | `--batch_samples 8` | 14.8 | 24 s |
| H200 | exact fp32 | 1.9 | 99 s |
| H200 | original challenge implementation (before the speed-up) | 0.39 | 448 s |
| A100 40 GB | default | 3.6 | 63 s |
| A100 40 GB | `--batch_samples 8` | 9.3 | 36 s |
| CPU, 32 cores (EPYC 7543) | `--device cpu` | 0.09 | 30 min |

- **Default:** bf16 + TF32, one scene per GPU batch, about 3 GB of GPU memory. Validation HSS differs less than 0.01 percent compared to exact fp32 over 32 paired seeds.
- **`--batch_samples N`:** about 11 GB of GPU memory at 8 and 20 GB at 16.
- **`--compile`:** pays off only on runs of several hundred scenes.
- **Exact fp32:** `--no-encoder_bf16 --no-denoiser_bf16 --no-tf32`.
- **`--seed`:** scenes are seeded individually, so a fixed command on a fixed GPU type is bit-reproducible.
- **`--n_workers`:** preprocessing processes (default: up to 8, about 1 GB of RAM each).

## Training on HoHo22k

All training and inference parameters are in the YAML configs. A flag of the same name overrides one. `--resume <ckpt>` continues a run, `--finetune <ckpt>` starts from its weights and `--eval_only <ckpt>` runs the inline evaluation once. The released models were trained on 4 H200 GPUs. Final training took approximately 24 hours and we could see slight improvements (~1-3 percent) in metrics when training for 48 hours and the metrics were still slowly rising.

```bash
# Stage 1: cache (also --split validation), then train
uv run python -m data.dataset --config configs/s23dr_stage1.yaml --split train --shard_index 0 --total_shards 1
uv run torchrun --standalone --nproc_per_node=4 train.py --config configs/s23dr_stage1.yaml

# Stage 2: stage-1 predictions and crops (also --split validation), then train
uv run python -m scripts.precompute_stage1_wireframes --ckpt test_checkpoint.pth --no-sanitize \
    --cache_dir cache/ --split train --n_sample_steps 50 --validity_thresh 0 --amp bf16 --seed 0
uv run python -m scripts.precompute_stage2_scenes --cache_dir cache/ --split train --naming_suffix v2 --seed 0 --jobs 4
uv run torchrun --standalone --nproc_per_node=4 train_stage2.py --config configs/s23dr_stage2.yaml --finetune <stage-2 base checkpoint>

# Unit tests
uv run --group dev pytest
```

- **Stage-1 cache:** the builder reads the dataset tars from `cache/downloads`, as written by `datasets.load_dataset("usm3d/hoho22k_2026_trainval", cache_dir="cache/")`.
- **Stage 2:** the same architecture, size (34 M parameters per stage, 68 M in total) and losses as stage 1, with separate weights that do not start from the stage-1 weights. It trains on the 16,384-point hull crops with the slots started at the stage-1 predictions. `test_checkpoint_stage2.pth` is a fine-tune (learning rate 1e-5) of an earlier stage-2 run whose settings were not recorded, and its cache left out scenes by a per-scene score file that is not part of the release.
- **Excluded scenes:** both HoHo22k configs skip the scenes in `wrong_train_scenes.json` (`data.exclude_ids`; `null` keeps all). It lists the 154 training scenes on which the released stage-1 model scores HSS 0, rescored for this release. That is more than the 115 scenes removed for the paper, whose original list was not kept.

## WireDiT on Building3D

The paper also evaluates WireDiT on airborne LiDAR. `building3d_tallinn.pth` is a single-stage model (16.2 M parameters) with a yaw-rotation ensemble, trained on the Tallinn subset of [Building3D](https://huggingface.co/datasets/Building3D/Building3D). The dataset is gated: request access on its page.

```bash
# Data: Tallinn roof point clouds and wireframes (2.0 GB, 10.7 GB extracted)
uv run python -m building3d.fetch --dst datasets/building3d

# Held-out split, one sample per building
uv run torchrun --standalone --nproc_per_node=1 -m building3d.eval --ckpt building3d_tallinn.pth \
    --raw_root datasets/building3d/extracted/Tallinn --val_frac 0.1 --val_seed 0 \
    --n_sample_steps 50 --precision fp32 --validity_thresh 0 --edge_thresh 0.5 --seed 0

# Held-out split, 64-yaw ensemble
uv run python -m building3d.tta_dump --ckpt building3d_tallinn.pth \
    --raw_root datasets/building3d/extracted/Tallinn --split train_val --val_frac 0.1 --val_seed 0 \
    --n_yaw 64 --n_sample_steps 50 --precision fp32 --seed 0 --out_dir dumps/tallinn_val_m64
uv run python -m building3d.score_dump --dump_dir dumps/tallinn_val_m64 --raw_root datasets/building3d/extracted/Tallinn \
    --n_yaw 64 --cluster_eps 0.04 --vote_frac 0.5 --edge_thresh 0.5 --edge_vote_frac 0.6 --valid_thresh -0.5

# Test-set submission ZIP for the official server
uv run python -m building3d.tta_dump --ckpt building3d_tallinn.pth \
    --raw_root datasets/building3d/extracted/Tallinn --split test \
    --n_yaw 64 --n_sample_steps 50 --precision fp32 --seed 0 --out_dir dumps/tallinn_test_m64
uv run python -m building3d.export_submission --dump_dir dumps/tallinn_test_m64 \
    --test_xyz_dir datasets/building3d/extracted/Tallinn/test/xyz \
    --output_dir submissions/tallinn/obj --zip submissions/tallinn.zip \
    --n_yaw 64 --cluster_eps 0.04 --vote_frac 0.5 --edge_thresh 0.5 --edge_vote_frac 0.6 \
    --valid_thresh -0.5 --subset Tallinn --checkpoint building3d_tallinn.pth
```

- **Held-out split:** training holds out a fixed 10 % of the train split (3,271 buildings); keep `--val_frac 0.1 --val_seed 0` to evaluate on it.
- **Several GPUs:** `tta_dump --shard i --n_shards N`.

| | WED | ACO (m) | CP | CR | CF1 | EP | ER | EF1 |
|---|---|---|---|---|---|---|---|---|
| held-out, single sample (mean of 3 seeds) | 0.032 | 0.240 | 0.904 | 0.908 | 0.906 | 0.758 | 0.805 | 0.781 |
| held-out, 64 yaw members fused | 0.023 | 0.168 | 0.961 | 0.867 | 0.911 | 0.909 | 0.790 | 0.845 |
| test set, official server (paper) | 0.216 | 0.17 | 0.97 | 0.84 | 0.90 | 0.91 | 0.75 | 0.82 |

### Evaluation code and its licence

- **No licence upstream:** the official evaluation code (`geospatial-lab/Building3D`, `eval/ap_calculator.py`) is published without a licence, so it may not be copied or redistributed and is not included here.
- **Independent re-implementation:** `building3d/metrics.py` is written from scratch (Apache-2.0) to follow that code. On the 1,354 synthetic and 6,532 real cases the official code can score, all corner and edge counts and corner offsets are identical (WED within 5e-17).

### Training

```bash
uv run python -m building3d.data --root datasets/building3d/extracted/Tallinn --out_dir datasets/building3d/cache_Tallinn \
    --split train --k_verts 64 --val_frac 0.1 --val_seed 0
uv run torchrun --standalone --nproc_per_node=4 train.py --config configs/building3d_tallinn.yaml
```

`--eval_n <N>` turns on inline evaluation and `best.ckpt` selection; the released weights are the last epoch (`final.pt`).

## License

- **Code:** Apache-2.0 (`LICENSE`), including the Building3D metrics (see above; credit for the benchmark and its metrics goes to the Building3D authors).
- **HoHo22k weights** (`test_checkpoint*.pth`): CC BY-NC 4.0, for non-commercial research.
- **Building3D weights** (`building3d_tallinn.pth`): CC BY-NC-SA 4.0; please cite Building3D (BibTeX in `NOTICE`).
- **Datasets:** HoHo/S23DR and Building3D are gated and not redistributed here. Each has its own terms (HoHo: the Data License Agreement of the S23DR challenge; Building3D: CC BY-NC-SA 4.0); check them yourself before using the data or the weights. `cache/`, `datasets/`, `dumps/`, `submissions/`, `*.tar` and `submission.json` hold dataset-derived data and are in `.gitignore`. The one dataset-derived file in the repository is `wrong_train_scenes.json` (per scene: id, issue label, HSS and, where manually reviewed, the approximate offset).

Details are in `NOTICE`.

## Citation

```bibtex
@inproceedings{skvrna2027wiredit,
  title     = {{WireDiT}: A Vertex-Slot Diffusion Transformer for 3D Wireframe Reconstruction},
  author    = {Skvrna, Jan and Purkrabek, Miroslav and Neumann, Lukas},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```