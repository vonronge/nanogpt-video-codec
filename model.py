"""Karpathy-style nanoGPT with Zero-Runtime-Gather Gauge Canonicalization.

Implements:
1. Standard nanoGPT (`GPTConfig`, `GPT`) with `LayerNorm`, learned positional
   embeddings (`wpe`), tied token embeddings (`wte` / `lm_head`), causal
   multi-head self-attention, and `GELU` MLP blocks.
2. Proposition 1 (`apply_zero_gather_gauge`): exact offline gauge alignment
   across transformer layers (global Fiedler spectral residual permutation,
   per-layer MLP neuron matching, head permutation, and intra-head O(d_h)
   Orthogonal Procrustes alignment on Q/K and V/O). Preserves exact forward
   logits up to floating-point rounding (`< 1e-4` in FP32) with zero runtime
   gather or permutation FLOPs during inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """LayerNorm with optional bias, matching Karpathy's nanoGPT."""

    def __init__(self, ndim: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: "GPTConfig") -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, c_dim = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        d_h = c_dim // self.n_head
        k = k.view(bsz, seq_len, self.n_head, d_h).transpose(1, 2)
        q = q.view(bsz, seq_len, self.n_head, d_h).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, d_h).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, c_dim)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config: "GPTConfig") -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    def __init__(self, config: "GPTConfig") -> None:
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = True


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = idx.device
        _, t_len = idx.size()
        assert t_len <= self.config.block_size, (
            f"Sequence length {t_len} exceeds block_size {self.config.block_size}"
        )
        pos = torch.arange(0, t_len, dtype=torch.long, device=device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x)
            loss = None
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def _spectral_1d_order(mat: np.ndarray) -> np.ndarray:
    """Order columns of `mat` along their dominant Fiedler / first-right-singular smooth axis."""
    centered = mat.astype(np.float64) - np.mean(mat.astype(np.float64), axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True) + 1e-12
    normed = centered / norms
    _, _, vh = np.linalg.svd(normed, full_matrices=False)
    score = vh[0] if vh.shape[0] > 0 else np.arange(mat.shape[1], dtype=np.float64)
    return np.argsort(score).astype(np.int64)


def _greedy_linear_assignment(sim: np.ndarray) -> np.ndarray:
    """Fast deterministic high-similarity bijection for row alignment across adjacent layers."""
    n = sim.shape[0]
    if n <= 512:
        try:
            from scipy.optimize import linear_sum_assignment  # type: ignore

            _, col_ind = linear_sum_assignment(-sim)
            return col_ind.astype(np.int64)
        except Exception:
            pass
    used = np.zeros(n, dtype=bool)
    perm = np.empty(n, dtype=np.int64)
    row_order = np.argsort(-np.max(sim, axis=1))
    for r in row_order:
        scores = np.where(used, -1e30, sim[r])
        best_c = int(np.argmax(scores))
        used[best_c] = True
        perm[r] = best_c
    # Invert so `aligned[r] = candidate[out[r]]` matches anchor row `r`
    inv = np.empty(n, dtype=np.int64)
    for anchor_r, cand_c in enumerate(perm):
        inv[anchor_r] = cand_c
    return inv


def _orthogonal_procrustes(anchor: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return R in O(d_h) minimizing ||target @ R - anchor||_F (Schonemann, 1966)."""
    m = target.T.astype(np.float64) @ anchor.astype(np.float64)
    u, _, vh = np.linalg.svd(m, full_matrices=False)
    return (u @ vh).astype(np.float64)


@torch.no_grad()
def apply_zero_gather_gauge(model: GPT) -> Dict[str, float]:
    """Apply Proposition-1 Zero-Runtime-Gather Gauge Canonicalization in-place to nanoGPT.

    Aligns:
    1. Global residual stream basis (`pi_res`) across embeddings, LayerNorms, and all block I/O.
    2. Per-layer MLP hidden neurons (`4 * n_embd`) to maximize inter-layer spatial/temporal smoothness.
    3. Per-layer attention heads (`n_head`) plus continuous O(d_h) x O(d_h) Orthogonal Procrustes
       rotations on (Q_h, K_h) and (V_h, O_h) across layers.

    Requires zero runtime gather or permutation operations during forward passes.
    """
    blocks: List[Block] = list(model.transformer.h)
    n_layer = len(blocks)
    d = model.config.n_embd
    n_head = model.config.n_head
    d_h = d // n_head

    if n_layer < 2:
        return {"unaligned_mlp_corr": 1.0, "aligned_mlp_corr": 1.0}

    raw_fc0 = blocks[0].mlp.c_fc.weight.detach().float().cpu().numpy()
    raw_fc1 = blocks[1].mlp.c_fc.weight.detach().float().cpu().numpy()
    unaligned_corr = float(np.corrcoef(raw_fc0.ravel(), raw_fc1.ravel())[0, 1])

    # 1. Global spectral residual ordering `pi_res`
    pi_res_np = _spectral_1d_order(raw_fc0)
    dev = model.transformer.wte.weight.device
    pi_res = torch.from_numpy(pi_res_np).to(device=dev)

    model.transformer.wte.weight.data.copy_(model.transformer.wte.weight.data[:, pi_res])
    model.transformer.wpe.weight.data.copy_(model.transformer.wpe.weight.data[:, pi_res])
    model.transformer.ln_f.weight.data.copy_(model.transformer.ln_f.weight.data[pi_res])
    if model.transformer.ln_f.bias is not None:
        model.transformer.ln_f.bias.data.copy_(model.transformer.ln_f.bias.data[pi_res])

    for blk in blocks:
        for ln in (blk.ln_1, blk.ln_2):
            ln.weight.data.copy_(ln.weight.data[pi_res])
            if ln.bias is not None:
                ln.bias.data.copy_(ln.bias.data[pi_res])

        blk.attn.c_attn.weight.data.copy_(blk.attn.c_attn.weight.data[:, pi_res])
        blk.attn.c_proj.weight.data.copy_(blk.attn.c_proj.weight.data[pi_res, :])
        if blk.attn.c_proj.bias is not None:
            blk.attn.c_proj.bias.data.copy_(blk.attn.c_proj.bias.data[pi_res])

        blk.mlp.c_fc.weight.data.copy_(blk.mlp.c_fc.weight.data[:, pi_res])
        blk.mlp.c_proj.weight.data.copy_(blk.mlp.c_proj.weight.data[pi_res, :])
        if blk.mlp.c_proj.bias is not None:
            blk.mlp.c_proj.bias.data.copy_(blk.mlp.c_proj.bias.data[pi_res])

    # 2. Layer 0 MLP row spectral ordering, then sequential inter-layer neuron matching
    fc0_np = blocks[0].mlp.c_fc.weight.detach().float().cpu().numpy()
    pi_ffn0_np = _spectral_1d_order(fc0_np.T)
    pi_ffn0 = torch.from_numpy(pi_ffn0_np).to(device=dev)
    blocks[0].mlp.c_fc.weight.data.copy_(blocks[0].mlp.c_fc.weight.data[pi_ffn0, :])
    if blocks[0].mlp.c_fc.bias is not None:
        blocks[0].mlp.c_fc.bias.data.copy_(blocks[0].mlp.c_fc.bias.data[pi_ffn0])
    blocks[0].mlp.c_proj.weight.data.copy_(blocks[0].mlp.c_proj.weight.data[:, pi_ffn0])

    anchor_fc = blocks[0].mlp.c_fc.weight.detach().float().cpu().numpy()
    anchor_pr = blocks[0].mlp.c_proj.weight.detach().float().cpu().numpy().T  # (4d, d)
    for li in range(1, n_layer):
        cur_fc = blocks[li].mlp.c_fc.weight.detach().float().cpu().numpy()
        cur_pr = blocks[li].mlp.c_proj.weight.detach().float().cpu().numpy().T
        sim = anchor_fc @ cur_fc.T + anchor_pr @ cur_pr.T
        perm_np = _greedy_linear_assignment(sim)
        perm_t = torch.from_numpy(perm_np).to(device=dev)
        blocks[li].mlp.c_fc.weight.data.copy_(blocks[li].mlp.c_fc.weight.data[perm_t, :])
        if blocks[li].mlp.c_fc.bias is not None:
            blocks[li].mlp.c_fc.bias.data.copy_(blocks[li].mlp.c_fc.bias.data[perm_t])
        blocks[li].mlp.c_proj.weight.data.copy_(blocks[li].mlp.c_proj.weight.data[:, perm_t])
        anchor_fc = blocks[li].mlp.c_fc.weight.detach().float().cpu().numpy()
        anchor_pr = blocks[li].mlp.c_proj.weight.detach().float().cpu().numpy().T

    # 3. Attention head assignment + exact O(d_h) x O(d_h) Orthogonal Procrustes alignment across layers
    def _split_attn_np(blk: Block) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w_qkv = blk.attn.c_attn.weight.detach().float().cpu().numpy()
        wq, wk, wv = np.split(w_qkv, 3, axis=0)
        wo = blk.attn.c_proj.weight.detach().float().cpu().numpy()  # (d, d)
        return (
            wq.reshape(n_head, d_h, d),
            wk.reshape(n_head, d_h, d),
            wv.reshape(n_head, d_h, d),
            wo.reshape(d, n_head, d_h).transpose(1, 2, 0),  # (n_head, d_h, d)
        )

    aq, ak, av, ao = _split_attn_np(blocks[0])
    for li in range(1, n_layer):
        cq, ck, cv, co = _split_attn_np(blocks[li])
        head_sim = np.zeros((n_head, n_head), dtype=np.float64)
        for h_a in range(n_head):
            a_qk = np.concatenate([aq[h_a], ak[h_a]], axis=1)  # (d_h, 2d)
            a_vo = np.concatenate([av[h_a], ao[h_a]], axis=1)
            for h_c in range(n_head):
                c_qk = np.concatenate([cq[h_c], ck[h_c]], axis=1)
                c_vo = np.concatenate([cv[h_c], co[h_c]], axis=1)
                s1 = np.linalg.svd(c_qk @ a_qk.T, compute_uv=False).sum()
                s2 = np.linalg.svd(c_vo @ a_vo.T, compute_uv=False).sum()
                head_sim[h_a, h_c] = float(s1 + s2)
        h_perm = _greedy_linear_assignment(head_sim)

        dt = blocks[li].attn.c_attn.weight.dtype
        has_bias = blocks[li].attn.c_attn.bias is not None
        if has_bias:
            b_qkv = blocks[li].attn.c_attn.bias.detach().float().cpu().numpy()
            bq, bk, bv = [arr.reshape(n_head, d_h) for arr in np.split(b_qkv, 3)]

        new_wq = np.empty_like(cq)
        new_wk = np.empty_like(ck)
        new_wv = np.empty_like(cv)
        new_wo = np.empty_like(co)
        new_bq = np.zeros((n_head, d_h), dtype=np.float32)
        new_bk = np.zeros((n_head, d_h), dtype=np.float32)
        new_bv = np.zeros((n_head, d_h), dtype=np.float32)

        for h_a in range(n_head):
            hc = int(h_perm[h_a])
            # R_qk in O(d_h) aligns [Q_h; K_h] rows: R_qk^T @ [cq; ck] ~ [aq; ak]
            a_qk = np.concatenate([aq[h_a], ak[h_a]], axis=1).T  # (2d, d_h)
            c_qk = np.concatenate([cq[hc], ck[hc]], axis=1).T    # (2d, d_h)
            r_qk = _orthogonal_procrustes(a_qk, c_qk)            # c_qk @ r_qk ~ a_qk -> r_qk.T @ cq[hc]

            a_vo = np.concatenate([av[h_a], ao[h_a]], axis=1).T
            c_vo = np.concatenate([cv[hc], co[hc]], axis=1).T
            r_vo = _orthogonal_procrustes(a_vo, c_vo)

            new_wq[h_a] = (r_qk.T @ cq[hc].astype(np.float64)).astype(np.float32)
            new_wk[h_a] = (r_qk.T @ ck[hc].astype(np.float64)).astype(np.float32)
            new_wv[h_a] = (r_vo.T @ cv[hc].astype(np.float64)).astype(np.float32)
            new_wo[h_a] = (r_vo.T @ co[hc].astype(np.float64)).astype(np.float32)
            if has_bias:
                new_bq[h_a] = (r_qk.T @ bq[hc].astype(np.float64)).astype(np.float32)
                new_bk[h_a] = (r_qk.T @ bk[hc].astype(np.float64)).astype(np.float32)
                new_bv[h_a] = (r_vo.T @ bv[hc].astype(np.float64)).astype(np.float32)

        w_qkv_aligned = np.concatenate(
            [new_wq.reshape(d, d), new_wk.reshape(d, d), new_wv.reshape(d, d)], axis=0
        )
        wo_aligned = new_wo.transpose(2, 0, 1).reshape(d, d)
        blocks[li].attn.c_attn.weight.data.copy_(torch.from_numpy(w_qkv_aligned).to(device=dev, dtype=dt))
        blocks[li].attn.c_proj.weight.data.copy_(torch.from_numpy(wo_aligned).to(device=dev, dtype=dt))
        if has_bias:
            b_qkv_aligned = np.concatenate([new_bq.reshape(d), new_bk.reshape(d), new_bv.reshape(d)], axis=0)
            blocks[li].attn.c_attn.bias.data.copy_(torch.from_numpy(b_qkv_aligned).to(device=dev, dtype=dt))

        aq, ak, av, ao = new_wq, new_wk, new_wv, new_wo

    al_fc0 = blocks[0].mlp.c_fc.weight.detach().float().cpu().numpy()
    al_fc1 = blocks[1].mlp.c_fc.weight.detach().float().cpu().numpy()
    aligned_corr = float(np.corrcoef(al_fc0.ravel(), al_fc1.ravel())[0, 1])
    return {
        "unaligned_mlp_corr": unaligned_corr,
        "aligned_mlp_corr": aligned_corr,
    }


def collect_nanogpt_weight_families(model: GPT) -> Dict[str, List[nn.Parameter]]:
    """Group identically-shaped 2D projection matrices across nanoGPT blocks into (L, H, W) stacks."""
    fams: Dict[str, List[nn.Parameter]] = {
        "attn_c_attn": [],
        "attn_c_proj": [],
        "mlp_c_fc": [],
        "mlp_c_proj": [],
    }
    for blk in model.transformer.h:
        fams["attn_c_attn"].append(blk.attn.c_attn.weight)
        fams["attn_c_proj"].append(blk.attn.c_proj.weight)
        fams["mlp_c_fc"].append(blk.mlp.c_fc.weight)
        fams["mlp_c_proj"].append(blk.mlp.c_proj.weight)
    return fams
