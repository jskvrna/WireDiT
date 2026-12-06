"""Transformer denoiser for the K vertex token set.

Outputs are decoupled:
  - v_xyz       : (B, K, 3) flow velocity for the xyz state.
  - valid_logit : (B, K) per-token endpoint validity logit (NOT integrated).
  - edge_logit  : (B, K, K) symmetric pairwise edge logits.

Validity is no longer a flow-state channel — at inference, only xyz is integrated
through the ODE; validity is read off the final-step logit.

Two entry points share the same weights and block math:
  - ``forward``: the generic per-sample-t call (training, visualisation); attention
    runs in fp32 even under autocast, as at training time.
  - ``prepare`` + ``hidden`` (+ ``v_head`` / ``heads``): the inference fast path for
    a fixed time grid. Everything that does not depend on the ODE state is computed
    once per call (time embedding, AdaLN modulations, cross-attention keys/values of
    the scene tokens); the M ensemble members of a scene are folded into the query
    axis of the cross-attention so the scene K/V is never replicated.
"""
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from .pos_enc import fourier_3d, timestep_emb

POS_ENC_DIM = 48  # matches scene_encoder


class _MHA(nn.Module):
    """Multi-head attention with nn.MultiheadAttention's parameter layout
    (``in_proj_weight`` / ``in_proj_bias`` / ``out_proj``) so existing checkpoints load
    unchanged; computed with F.scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def self_attend(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).view(
            B, L, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(o.transpose(1, 2).reshape(B, L, D))

    def kv(self, kv_in: torch.Tensor):
        """(S, Lk, D) tokens -> keys, values, each (S, H, Lk, D/H)."""
        S, Lk, D = kv_in.shape
        k, v = F.linear(kv_in, self.in_proj_weight[D:], self.in_proj_bias[D:]).view(
            S, Lk, 2, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        return k, v

    def cross_attend(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """x (B, L, D) queries of B = S*M members; k, v (S, H, Lk, D/H) shared by the M
        consecutive members of each of the S scenes (folded into the query axis)."""
        B, L, D = x.shape
        S = k.shape[0]
        q = F.linear(x, self.in_proj_weight[:D], self.in_proj_bias[:D]).view(
            S, (B // S) * L, self.n_heads, -1).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(o.transpose(1, 2).reshape(B, L, D))


def _fp32(x: torch.Tensor, on: bool):
    return torch.autocast(device_type=x.device.type, enabled=False) if on else nullcontext()


class DenoiserBlock(nn.Module):
    """Pre-norm transformer block with AdaLN: self-attn → cross-attn (scene) → FF."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = _MHA(d_model, n_heads)
        self.cross_attn = _MHA(d_model, n_heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model, bias=True)
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def step(self, x: torch.Tensor, mod: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
             attn_fp32: bool) -> torch.Tensor:
        """x (B, K, D); mod (B or 1, 1, 6D) AdaLN output; k, v (S, H, M, D/H) with S | B.
        ``attn_fp32`` runs both attentions in fp32 with autocast disabled."""
        shift_msa, scale_msa, shift_cross, scale_cross, shift_mlp, scale_mlp = mod.chunk(6, dim=-1)
        xn = self.norm1(x) * (1 + scale_msa) + shift_msa
        with _fp32(x, attn_fp32):
            x = x + self.self_attn.self_attend(xn.float() if attn_fp32 else xn)
        xn = self.norm2(x) * (1 + scale_cross) + shift_cross
        with _fp32(x, attn_fp32):
            x = x + self.cross_attn.cross_attend(xn.float() if attn_fp32 else xn, k, v)
        xn = self.norm3(x) * (1 + scale_mlp) + shift_mlp
        return x + self.ff(xn)

    def forward(self, x: torch.Tensor, scene: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        with _fp32(x, True):
            k, v = self.cross_attn.kv(scene.float())
        return self.step(x, self.adaLN_modulation(t_emb).unsqueeze(1), k, v, attn_fp32=True)


class VertexDenoiser(nn.Module):
    """Flow-matching denoiser over K vertex tokens.

    Input:
        verts_xyz  : (B, K, 3)  noisy xyz at flow time t
        t          : (B,)       flow time in [0, 1]
        scene_feats: (B, M, d_model)  scene anchor tokens

    Returns:
        v_xyz       : (B, K, 3)
        valid_logit : (B, K)
        edge_logit  : (B, K, K)
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 1024,
        k_verts: int = 64,
        pos_enc_dim: int = POS_ENC_DIM,
        edge_head_dim: int = 0,
    ):
        super().__init__()
        self.k_verts = k_verts
        self.d_model = d_model
        self.pos_enc_dim = int(pos_enc_dim)

        self.time_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.scene_pos_proj = nn.Linear(self.pos_enc_dim, d_model)

        # Vertex token input: noisy xyz(3) + pos_enc(pos_enc_dim) → d_model
        self.vert_in = nn.Linear(3 + self.pos_enc_dim, d_model)

        self.blocks = nn.ModuleList(
            [DenoiserBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )

        self.out_norm = nn.LayerNorm(d_model)
        self.v_head = nn.Linear(d_model, 3)
        self.valid_head = nn.Linear(d_model, 1)
        # Pairwise edge head on (h_i + h_j, |h_i - h_j|): a linear probe (edge_head_dim=0, S23DR) or
        # one GELU hidden layer of width edge_head_dim (Building3D).
        if edge_head_dim > 0:
            self.edge_head = nn.Sequential(
                nn.Linear(2 * d_model, edge_head_dim),
                nn.GELU(),
                nn.Linear(edge_head_dim, 1),
            )
        else:
            self.edge_head = nn.Linear(2 * d_model, 1)
        edge_out = self.edge_head[-1] if edge_head_dim > 0 else self.edge_head
        # Zero-init the velocity head so the ODE starts from rest until the
        # model has learned something useful.
        nn.init.zeros_(self.v_head.weight)
        nn.init.zeros_(self.v_head.bias)
        # Validity logits start at 0 (p=0.5) — neutral prior.
        nn.init.zeros_(self.valid_head.weight)
        nn.init.zeros_(self.valid_head.bias)
        # Edge logits start sparse; the BCE edge loss can then pull true roof
        # adjacencies up without making early inference a complete graph.
        nn.init.zeros_(edge_out.weight)
        nn.init.constant_(edge_out.bias, -4.0)
        self._compiled = None  # compile_step()

    def _embed(self, verts_xyz: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        pos = fourier_3d(verts_xyz, self.pos_enc_dim)
        return self.vert_in(torch.cat([verts_xyz, pos], dim=-1)) + t_emb[:, None, :]

    def _scene_tokens(self, scene_feats: torch.Tensor, scene_xyz: torch.Tensor) -> torch.Tensor:
        # Inject explicit spatial encoding back into pooled scene features
        return scene_feats + self.scene_pos_proj(fourier_3d(scene_xyz, self.pos_enc_dim))

    def heads(self, h: torch.Tensor):
        """Validity (B, K) and symmetric edge (B, K, K) logits from the out-normed tokens."""
        B, K, _ = h.shape
        valid_logit = self.valid_head(h).squeeze(-1)
        hi = h[:, :, None, :].expand(B, K, K, -1)
        hj = h[:, None, :, :].expand(B, K, K, -1)
        edge_logit = self.edge_head(torch.cat([hi + hj, torch.abs(hi - hj)], dim=-1)).squeeze(-1)
        edge_logit = 0.5 * (edge_logit + edge_logit.transpose(1, 2))
        diag = torch.eye(K, device=edge_logit.device, dtype=torch.bool)
        return valid_logit, edge_logit.masked_fill(diag[None], -20.0)

    def forward(
        self,
        verts_xyz: torch.Tensor,    # (B, K, 3)
        t: torch.Tensor,            # (B,)
        scene_feats: torch.Tensor,  # (B, M, d_model)
        scene_xyz: torch.Tensor,    # (B, M, 3)
    ):
        t_emb = self.time_proj(timestep_emb(t, self.d_model))     # (B, d_model)
        scene_t = torch.cat([t_emb[:, None, :], self._scene_tokens(scene_feats, scene_xyz)], dim=1)
        x = self._embed(verts_xyz, t_emb)
        for block in self.blocks:
            x = block(x, scene_t, t_emb)
        h = self.out_norm(x)
        return self.v_head(h), *self.heads(h)

    # ------------------------------------------------------------------ inference fast path
    def prepare(self, scene_feats: torch.Tensor, scene_xyz: torch.Tensor, t: torch.Tensor,
                kv_dtype: torch.dtype) -> dict:
        """Step-invariant state for integrating S scenes on the time grid ``t`` (n,), fp32.

        Returns time embeddings (n, D), per-layer AdaLN modulations (n, 1, 1, 6D), the
        time-token keys/values per step (n, L, H, D/H) and the cross-attention K/V caches
        (L, S, H, 1 + M, D/H) in ``kv_dtype`` with the scene tokens at positions 1..M; slot 0
        (the time token) is written by ``hidden`` for the current step."""
        t_emb = self.time_proj(timestep_emb(t, self.d_model))
        scene = self._scene_tokens(scene_feats, scene_xyz)
        S, M, _ = scene.shape
        mods, kt, vt, kc, vc = [], [], [], [], []
        for blk in self.blocks:
            mods.append(blk.adaLN_modulation(t_emb)[:, None, None, :])
            k, v = blk.cross_attn.kv(scene)                 # (S, H, M, dh)
            k_t, v_t = blk.cross_attn.kv(t_emb[:, None, :])  # (n, H, 1, dh)
            kt.append(k_t[:, :, 0])
            vt.append(v_t[:, :, 0])
            kc.append(F.pad(k, (0, 0, 1, 0)))
            vc.append(F.pad(v, (0, 0, 1, 0)))
        mods = torch.stack(mods, 1)  # (n, L, 1, 1, 6D)
        # per-step slices as separate tensors (no storage offsets: one compiled graph serves every step)
        return {"t_emb": [t_emb[i:i + 1].clone() for i in range(len(t))], "mods": [m.clone() for m in mods],
                "kt": torch.stack(kt, 1).to(kv_dtype), "vt": torch.stack(vt, 1).to(kv_dtype),
                "kc": torch.stack(kc).to(kv_dtype), "vc": torch.stack(vc).to(kv_dtype)}

    def hidden(self, x: torch.Tensor, i: int, st: dict, bf16: bool) -> torch.Tensor:
        """Out-normed fp32 tokens (B, K, D) of all B = S*M members at time index i of the
        grid passed to ``prepare``; ``bf16`` runs the blocks under bf16 autocast (the residual
        stream, embedding, out_norm and heads stay fp32)."""
        st["kc"][:, :, :, 0] = st["kt"][i][:, None]
        st["vc"][:, :, :, 0] = st["vt"][i][:, None]
        return self._blocks_fn(x, st["t_emb"][i], st["mods"][i], st["kc"], st["vc"], bf16)

    def _blocks(self, x, t_emb, mods, kc, vc, bf16: bool) -> torch.Tensor:
        h = self._embed(x, t_emb)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=bf16):
            for l, blk in enumerate(self.blocks):
                h = blk.step(h, mods[l], kc[l], vc[l], attn_fp32=False)
        return self.out_norm(h.float())

    @property
    def _blocks_fn(self):
        return self._compiled if self._compiled is not None else self._blocks

    def compile_step(self) -> None:
        """torch.compile the per-step block stack of the fast path (fuses the elementwise work;
        compiled once per input shape on first use)."""
        self._compiled = torch.compile(self._blocks, dynamic=False)
