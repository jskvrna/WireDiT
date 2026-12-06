"""Stage-2 wireframe diffusion: same architecture as stage 1, different init.

Stage 1 (frozen, 50 steps) produces a coarse wireframe in world coords. Stage 2
gets:
  - a tighter scene built from raw foreground points cropped to the inflated
    convex hull of the stage-1 prediction (8k COLMAP + 8k depth = 16k);
  - an explicit per-slot init `init_verts` derived from the stage-1 prediction
    (normalized into the stage-2 bbox by the dataloader); the denoiser is
    seeded at x_T = init_verts + scene_init_jitter * N(0, 1) instead of pure
    Gaussian noise, and runs for 20 steps.

Only `_init_x0` changes vs. WireframeDiffusion. Losses, encoder, denoiser, edge
head, and predict_wireframe are inherited unchanged.
"""
from __future__ import annotations

import torch

from .diffusion import WireframeDiffusion


class Stage2Diffusion(WireframeDiffusion):
    """Refinement-stage diffusion model.

    Expects each batch dict to contain:
      - ``init_verts``       : (B, K, 3) padded init vertices in the stage-2 bbox frame.
      - ``init_verts_valid`` : (B, K) bool mask. True for slots backed by a real
        stage-1 vertex; False slots fall back to scene-guided init (matching the
        stage-1 behaviour when ``init_from_scene=True``) or to noise.

    All other fields match WireframeDiffusion's expectations.
    """

    def _init_x0(
        self,
        batch: dict,
        K: int,
        device: torch.device,
        B: int,
        query_xyz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        init_verts = batch.get("init_verts")
        init_valid = batch.get("init_verts_valid")
        if not isinstance(init_verts, torch.Tensor):
            return super()._init_x0(batch, K, device, B, query_xyz=query_xyz)

        init_verts = torch.nan_to_num(
            init_verts.to(device=device, dtype=torch.float32),
            nan=0.0,
            posinf=self.xyz_clip,
            neginf=-self.xyz_clip,
        ).clamp(-self.xyz_clip, self.xyz_clip)
        if init_verts.shape != (B, K, 3):
            return super()._init_x0(batch, K, device, B, query_xyz=query_xyz)

        # Stage-1-seeded slots use init_verts; remaining slots are filled by
        # either the encoder's learned vertex-query head (when
        # `init_from_encoder_head=True`) or the legacy scene-guided / noise
        # fallback. Composition: x0[b, k] = init_verts[b, k] if valid[b, k]
        # else fallback[b, k].
        if isinstance(init_valid, torch.Tensor) and init_valid.shape == (B, K):
            valid = init_valid.to(device=device, dtype=torch.bool)
        else:
            valid = torch.ones(B, K, device=device, dtype=torch.bool)

        if self.init_from_encoder_head and query_xyz is not None:
            fallback = self._safe_encoder_query_xyz(query_xyz)
            if self.encoder_head_blend_frac > 0.0 and "_train_progress" in batch:
                alpha = self._encoder_head_blend_alpha(batch, device, fallback.dtype)
                base_fallback = self._fallback_x0(batch, K, device, B)
                fallback = ((1.0 - alpha) * base_fallback + alpha * fallback).clamp(
                    -self.xyz_clip, self.xyz_clip
                )
            encoder_fallback = True
        elif self.init_from_scene:
            fallback = self._scene_guided_xyz_init(batch, K, device)
            if fallback is None:
                fallback = torch.randn(B, K, 3, device=device) * self.noise_sigma_xyz
            encoder_fallback = False
        else:
            fallback = torch.randn(B, K, 3, device=device) * self.noise_sigma_xyz
            encoder_fallback = False

        x0 = torch.where(valid.unsqueeze(-1), init_verts, fallback)

        # Jitter policy:
        #  - training (self.training=True): jitter ALL slots — augments both
        #    the stage-1 anchors and (when used) the encoder-predicted slots.
        #  - inference (self.training=False) with scene-guided fallback:
        #    keep stage-1-seeded slots EXACT (strong prior); jitter the
        #    fallback slots (they're random picks anyway).
        #  - inference with encoder fallback: NO jitter at all — both stage-1
        #    init and encoder predictions are learned values that we want
        #    delivered to the denoiser clean.
        if self.scene_init_jitter > 0:
            noise = self.scene_init_jitter * torch.randn_like(x0)
            if self.training:
                x0 = x0 + noise
            elif not encoder_fallback:
                x0 = x0 + torch.where(valid.unsqueeze(-1),
                                      torch.zeros_like(noise), noise)
        return torch.nan_to_num(
            x0,
            nan=0.0,
            posinf=self.xyz_clip,
            neginf=-self.xyz_clip,
        ).clamp(-self.xyz_clip, self.xyz_clip)
