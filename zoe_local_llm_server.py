#!/home/cowboy/security-tools/bin/python3
"""Loopback-only offline OpenAI-compatible server for cached Qwen2.5-0.5B-Instruct.

Listens strictly on 127.0.0.1:8080 so Zoe-ELIZA Gear 2 (`LocalLLMBridge`) and
Talk-with-Zoe Voice Bridge can run fully offline ($0.00 cloud tokens).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

_ZOE_GUIAI_LAB = Path("/media/cowboy/research/zoe-monorepo/guiai-lab")
if _ZOE_GUIAI_LAB.is_dir() and str(_ZOE_GUIAI_LAB) not in sys.path:
    sys.path.insert(0, str(_ZOE_GUIAI_LAB))

from guiai.gem.behavioral_tomography_7eq import build_transformer_bipartite_nmk  # noqa: E402
from guiai.gem.tomography_xray_ui import render_tomography_xray_html  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

ALLOWLISTED_MODELS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2.5-0.5B-Instruct": {
        "label": "Qwen2.5-0.5B (Fast Default, 24L)",
        "params": "0.5B",
        "cache_dir": None,
    },
    "HuggingFaceTB/SmolLM2-135M-Instruct": {
        "label": "SmolLM2-135M (Ultra-Light, 30L)",
        "params": "135M",
        "cache_dir": None,
    },
    "Qwen/Qwen2.5-1.5B-Instruct": {
        "label": "Qwen2.5-1.5B (High-Accuracy 96.7%, 28L)",
        "params": "1.5B",
        "cache_dir": "/media/cowboy/research/.hf_cache",
        # NTFS cannot store HF cache symlinks, so real weights live in a flat local_dir
        "local_dir": "/media/cowboy/research/models/Qwen2.5-1.5B-Instruct",
    },
    # Different model families give THM-15 C_K genuinely independent votes (no shared training bias)
    "ibm-granite/granite-3.1-1b-a400m-instruct": {
        "label": "IBM Granite 3.1 1B-A400M MoE (Fast, Apache-2.0)",
        "params": "1.3B (400M active)",
        "cache_dir": None,
        "local_dir": "/home/cowboy/models/granite-3.1-1b-a400m-instruct",
    },
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": {
        "label": "SmolLM2-1.7B (Hugging Face, Apache-2.0, 24L)",
        "params": "1.7B",
        "cache_dir": None,
        "local_dir": "/media/cowboy/research/models/SmolLM2-1.7B-Instruct",
    },
}


def _weights_present(directory: Path) -> bool:
    """True only when a real (non-placeholder) safetensors file exists (> 1 MB)."""
    try:
        return any(p.stat().st_size > 1_000_000 for p in directory.rglob("*.safetensors"))
    except OSError:
        return False


def _resolve_local_source(model_id: str) -> str | None:
    meta = ALLOWLISTED_MODELS[model_id]
    local_dir = meta.get("local_dir")
    if local_dir and _weights_present(Path(local_dir)):
        return str(local_dir)
    return None


class KlosterMetacognitionLogitsProcessor(LogitsProcessor):
    """Real token-level Operational Metacognition LogitsProcessor for Qwen2.5.

    Evaluates exact A_tau(p_t), A_002(p_t), 1-Lipschitz quartic sharpness M_4^(1/4)(p_t),
    Swellmark mesoscopic bandpass K_band(p_t), and momentum M_tau(t) over the full
    vocabulary probability distribution at every generation step, applying closed-loop
    sharpening on diffuse hallucination-risk steps and gentle bandpass widening on
    rigid cliche plateaus.
    """

    def __init__(
        self,
        *,
        tau: float = 0.05,
        tau_min: float = 0.02,
        tau_max: float = 0.35,
        steer: bool = True,
    ) -> None:
        self.tau = max(0.005, min(0.5, float(tau)))
        self.tau_min = max(0.002, min(0.25, float(tau_min)))
        self.tau_max = max(self.tau_min + 0.05, min(0.95, float(tau_max)))
        self.steer = bool(steer)
        self.steps: list[dict[str, Any]] = []
        self._prev_a_tau: int | None = None
        self._last_probs: torch.Tensor | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._last_probs is not None and self.steps:
            chosen_id = int(input_ids[0, -1].item())
            self.steps[-1]["token_id"] = chosen_id
            self.steps[-1]["p_chosen"] = round(float(self._last_probs[chosen_id].item()), 5)

        logits = scores[0].float()
        probs = torch.softmax(logits, dim=-1)
        a_tau = int((probs > self.tau).sum().item())
        a_002 = int((probs > 0.02).sum().item())
        p_max = float(probs.max().item())
        m4_root = float(torch.pow(torch.clamp(probs.pow(4).sum(), min=0.0), 0.25).item())
        k_band = float(
            torch.clamp(torch.clamp(probs, max=self.tau_max) - self.tau_min, min=0.0).sum().item()
        )
        momentum = (a_tau - self._prev_a_tau) if self._prev_a_tau is not None else 0
        self._prev_a_tau = a_tau

        steering = "in_band"
        out_scores = scores
        a_post = a_tau
        if self.steer:
            if a_tau > 6 or m4_root < 0.30:
                out_scores = scores / 0.78
                steering = "sharpen"
            elif a_tau == 1 and p_max > 0.94 and len(self.steps) > 0:
                out_scores = scores / 1.08
                steering = "bandpass_widen"
            if steering != "in_band":
                post_probs = torch.softmax(out_scores[0].float(), dim=-1)
                a_post = int((post_probs > self.tau).sum().item())

        self._last_probs = probs.detach()
        self.steps.append(
            {
                "step": len(self.steps) + 1,
                "a_tau": a_tau,
                "a_post": a_post,
                "delta_a": a_tau - a_post,
                "a_002": a_002,
                "p_max": round(p_max, 4),
                "m4_root": round(m4_root, 4),
                "k_band": round(k_band, 4),
                "momentum": momentum,
                "steering": steering,
            }
        )
        return out_scores

    def finalize(self, tokenizer: Any, new_tokens: torch.Tensor) -> dict[str, Any]:
        """Attach decoded token strings and compute exact turn-level metacognition summary."""
        if self._last_probs is not None and self.steps and int(new_tokens.shape[0]) > 0:
            last_id = int(new_tokens[-1].item())
            self.steps[-1]["token_id"] = last_id
            self.steps[-1]["p_chosen"] = round(float(self._last_probs[last_id].item()), 5)
        self._last_probs = None

        n_tok = min(len(self.steps), int(new_tokens.shape[0]))
        trace: list[dict[str, Any]] = []
        for idx in range(n_tok):
            tid = int(new_tokens[idx].item())
            row = self.steps[idx]
            tok_txt = tokenizer.decode([tid], skip_special_tokens=False)
            row["token"] = tok_txt
            if idx < 48:
                trace.append(
                    {
                        "step": row["step"],
                        "token": tok_txt,
                        "p": row.get("p_chosen", row["p_max"]),
                        "a_tau": row["a_tau"],
                        "m4_root": row["m4_root"],
                        "k_band": row["k_band"],
                        "momentum": row["momentum"],
                        "steering": row["steering"],
                    }
                )

        if not self.steps:
            return {
                "enabled": True,
                "tau": self.tau,
                "steer_enabled": self.steer,
                "tokens_evaluated": 0,
                "mean_a_tau": 0.0,
                "min_a_tau": 0,
                "max_a_tau": 0,
                "mean_m4_root": 0.0,
                "mean_k_band": 0.0,
                "net_momentum": 0,
                "sharpen_steps": 0,
                "bandpass_widen_steps": 0,
                "steered_steps": 0,
                "verdict": "ABSTAIN",
                "trace": [],
            }

        a_vals = [r["a_tau"] for r in self.steps]
        m4_vals = [r["m4_root"] for r in self.steps]
        kb_vals = [r["k_band"] for r in self.steps]
        mean_a = math.fsum(a_vals) / len(a_vals)
        mean_m4 = math.fsum(m4_vals) / len(m4_vals)
        mean_kb = math.fsum(kb_vals) / len(kb_vals)
        sharpen_cnt = sum(1 for r in self.steps if r["steering"] == "sharpen")
        widen_cnt = sum(1 for r in self.steps if r["steering"] == "bandpass_widen")
        mean_delta_a = math.fsum(r.get("delta_a", 0) for r in self.steps) / len(self.steps)
        if mean_m4 >= 0.42 and mean_a <= 3.5:
            verdict = "ANSWER"
        elif mean_m4 >= 0.28:
            verdict = "GATHER_MORE"
        else:
            verdict = "ABSTAIN"

        return {
            "enabled": True,
            "tau": self.tau,
            "steer_enabled": self.steer,
            "tokens_evaluated": len(self.steps),
            "mean_a_tau": round(mean_a, 3),
            "min_a_tau": min(a_vals),
            "max_a_tau": max(a_vals),
            "mean_m4_root": round(mean_m4, 4),
            "mean_k_band": round(mean_kb, 4),
            "net_momentum": a_vals[-1] - a_vals[0],
            "alignment_delta_a_mean": round(mean_delta_a, 4),
            "sharpen_steps": sharpen_cnt,
            "bandpass_widen_steps": widen_cnt,
            "steered_steps": sharpen_cnt + widen_cnt,
            "verdict": verdict,
            "trace": trace,
        }


class LocalQwenEngine:
    def __init__(self, model_id: str = MODEL_ID, dtype: str = "float32") -> None:
        self.torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}.get(dtype, torch.float32)
        self.lock = threading.Lock()
        self.model_id = ""
        self.tokenizer: Any = None
        self.model: Any = None
        self.load_seconds: float = 0.0
        self._load_model_unlocked(model_id)

    def _load_model_unlocked(self, model_id: str) -> None:
        if model_id not in ALLOWLISTED_MODELS:
            raise ValueError(f"Model {model_id!r} is not in local allowlist: {sorted(ALLOWLISTED_MODELS)}")
        meta = ALLOWLISTED_MODELS[model_id]
        kwargs: dict[str, Any] = {"local_files_only": True}
        if meta.get("cache_dir"):
            kwargs["cache_dir"] = str(meta["cache_dir"])

        # Release previous weights cleanly before loading replacement model
        if self.model is not None:
            self.model = None
            self.tokenizer = None
            gc.collect()

        t0 = time.time()
        source = _resolve_local_source(model_id)
        if source is not None:
            kwargs = {"local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(source or model_id, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(source or model_id, dtype=self.torch_dtype, **kwargs)
        self.model.eval()
        self.model_id = model_id
        self.load_seconds = round(time.time() - t0, 2)

    def switch_model(self, model_id: str) -> dict[str, Any]:
        with self.lock:
            if model_id != self.model_id:
                self._load_model_unlocked(model_id)
            return {
                "status": "ok",
                "model": self.model_id,
                "label": ALLOWLISTED_MODELS[self.model_id]["label"],
                "load_seconds": self.load_seconds,
                "layers": int(getattr(self.model.config, "num_hidden_layers", 0)),
                "vocab_size": int(getattr(self.model.config, "vocab_size", 0)),
            }

    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for mid, meta in ALLOWLISTED_MODELS.items():
            cache_base = Path(meta["cache_dir"]) if meta.get("cache_dir") else (Path.home() / ".cache" / "huggingface" / "hub")
            slug = "models--" + mid.replace("/", "--")
            cached = _resolve_local_source(mid) is not None or _weights_present(cache_base / slug)
            out.append(
                {
                    "id": mid,
                    "object": "model",
                    "owned_by": "local-offline",
                    "label": meta["label"],
                    "params": meta["params"],
                    "active": bool(mid == self.model_id),
                    "cached_on_disk": cached,
                }
            )
        return out

    def _compute_7eq_metacognition(
        self,
        input_ids: torch.Tensor,
        *,
        user_text: str,
        tau: float = 0.05,
        t_diff: float = 0.25,
        reg_s: float = 0.05,
        sever_user_token_idx: int | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        """Compute all 7 core Operational Metacognition & Behavioral Tomography equations on real Qwen2.5 states.

        Equations evaluated live:
          1. A_tau(p) = sum_{x in O} 1[p(x) > tau]
          2. A(S) = vol({a in O | P(a | h_T(S)) > tau})
          3. h_T(S) = Attn^L o ... o Attn^1(e(s_1), ..., e(s_T))
          4. A_smooth(S) = sum_{a in O} sigmoid((P(a | h_T(S)) - tau) / t)
          5. Universal Input Sensitivity: dA_smooth(S)/ds_i != 0 for all i in {1..T} (exact autograd)
          6. K_phi(p) = int_0^1 phi'(tau) A_tau(p) d(tau) = sum_x (phi(p(x)) - phi(0))
          7. Unified NMK Operator: E[int Tr_z((Pi_tau Z_s Pi_tau)^+ W e^{-t Delta_tau^F} Pi_tau) dPhi(tau)]
        """
        t0 = time.perf_counter()
        tau_val = max(0.005, min(0.5, float(tau)))
        # Sharp temperature for Eq 4 hard-count convergence; wider t_attr=0.05 prevents float32 underflow in Eq 5
        t_smooth = max(0.002, tau_val / 15.0)
        t_attr = 0.05
        ids = input_ids[:, -512:] if int(input_ids.shape[1]) > 512 else input_ids
        tok_ids_list = ids[0].detach().cpu().tolist()

        # Locate user message token span first so optional live click-to-unplug severing targets the exact token
        user_tok_ids = self.tokenizer.encode(user_text or "", add_special_tokens=False)
        user_start = max(0, len(tok_ids_list) - len(user_tok_ids) - 5)
        if user_tok_ids:
            u_len = len(user_tok_ids)
            for pos in range(len(tok_ids_list) - u_len, -1, -1):
                if tok_ids_list[pos : pos + u_len] == user_tok_ids:
                    user_start = pos
                    break
            user_end = min(len(tok_ids_list), user_start + u_len)
        else:
            user_end = len(tok_ids_list)

        attn_mask: torch.Tensor | None = None
        severed_global_pos: int | None = None
        if sever_user_token_idx is not None and user_end > user_start:
            local_i = int(sever_user_token_idx)
            if 0 <= local_i < (user_end - user_start):
                severed_global_pos = user_start + local_i
                attn_mask = torch.ones_like(ids, dtype=torch.long)
                attn_mask[0, severed_global_pos] = 0

        with torch.enable_grad():
            embeds = self.model.get_input_embeddings()(ids).detach().requires_grad_(True)
            fwd_kwargs: dict[str, Any] = {"inputs_embeds": embeds, "output_hidden_states": True, "use_cache": False}
            if attn_mask is not None:
                fwd_kwargs["attention_mask"] = attn_mask
            out = self.model(**fwd_kwargs)
            logits_t = out.logits[0, -1, :].float()
            probs_t = torch.softmax(logits_t, dim=-1)
            a_smooth_count = torch.sigmoid((probs_t - tau_val) / t_smooth).sum()
            a_smooth_attr = torch.sigmoid((probs_t - tau_val) / t_attr).sum()
            grad_e = torch.autograd.grad(
                a_smooth_attr, embeds, retain_graph=False, create_graph=False
            )[0][0]
            grad_norms = grad_e.norm(dim=-1).detach().cpu().tolist()
            probs_det = probs_t.detach()
            h_t = out.hidden_states[-1][0, -1, :].detach().float()
            hidden_stack_np = np.stack(
                [hs[0, -1, :].detach().float().cpu().numpy().astype(np.float64) for hs in out.hidden_states],
                axis=0,
            )
            layer_norms = [
                round(float(np.linalg.norm(v)), 2)
                for v in hidden_stack_np
            ]
            a_smooth_val = float(a_smooth_count.detach().item())

        # Eq 1 & Eq 2: Exact A_tau(p) and A(S) over all vocabulary actions
        a_tau = int((probs_det > tau_val).sum().item())
        a_002 = int((probs_det > 0.02).sum().item())
        top_m = 8
        top_p, top_ids = torch.topk(probs_det, k=top_m)
        accessible_actions = [
            {
                "token": self.tokenizer.decode([int(tid.item())], skip_special_tokens=False),
                "p": round(float(pv.item()), 5),
                "above_tau": bool(float(pv.item()) > tau_val),
            }
            for tid, pv in zip(top_ids, top_p)
        ]

        # Eq 5: Universal Input Sensitivity dA_smooth(S)/ds_i (all tokens + user message tokens)
        all_nonzero = all(g > 0.0 for g in grad_norms)
        nonzero_count = sum(1 for g in grad_norms if g > 0.0)

        user_grads = grad_norms[user_start:user_end] if user_end > user_start else grad_norms[-16:]
        user_slice_ids = tok_ids_list[user_start:user_end] if user_end > user_start else tok_ids_list[-16:]
        max_ug = max(user_grads) if user_grads else 1.0
        user_sensitivities = [
            {
                "token": self.tokenizer.decode([tid], skip_special_tokens=False),
                "grad_norm": round(float(g), 4),
                "rel": round(float(g / max(max_ug, 1e-12)), 4),
                "unplugged": bool(severed_global_pos is not None and (user_start + local_idx) == severed_global_pos),
            }
            for local_idx, (tid, g) in enumerate(zip(user_slice_ids[:48], user_grads[:48]))
        ]
        top_causal = max(user_sensitivities, key=lambda x: x["grad_norm"]) if user_sensitivities else None

        # Eq 6: Kloster Weighted Integral Functional K_phi(p) over full vocabulary
        conservation = float(probs_det.sum().item())
        m2 = float(probs_det.pow(2).sum().item())
        m4 = float(probs_det.pow(4).sum().item())
        m4_root = m4 ** 0.25 if m4 > 0.0 else 0.0
        nz_p = probs_det[probs_det > 1e-12]
        shannon_bits = float((-(nz_p * torch.log2(nz_p))).sum().item())
        k_band = float(torch.clamp(torch.clamp(probs_det, max=0.35) - 0.02, min=0.0).sum().item())

        # Eq 7: Unified NMK Operator over top-8 coupled action states & real lm_head graph G
        head_w = self.model.get_output_embeddings().weight[top_ids].detach().float()
        head_w = head_w / head_w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        sim = (head_w @ head_w.T).clamp(min=0.0)
        sim.fill_diagonal_(0.0)
        lap = torch.diag(sim.sum(dim=-1)) - sim
        rho = torch.diag(top_p / top_p.sum().clamp(min=1e-12))
        z_s = rho + float(reg_s) * torch.eye(top_m, dtype=torch.float32)
        w_op = torch.diag(top_p)
        tau_grid = (0.02, 0.05, 0.10, 0.20, 0.35)
        nmk_profile: list[float] = []
        for tk in tau_grid:
            mask = (top_p > tk).float()
            if float(mask.sum().item()) <= 0.0:
                nmk_profile.append(0.0)
                continue
            pi_t = torch.diag(mask)
            z_proj = pi_t @ z_s @ pi_t
            z_pinv = torch.linalg.pinv(z_proj, rcond=1e-4)
            diff_op = torch.matrix_exp(-float(t_diff) * (pi_t @ lap @ pi_t))
            tr_val = float(torch.trace(z_pinv @ w_op @ diff_op @ pi_t).item())
            nmk_profile.append(round(tr_val, 5))
        nmk_val = math.fsum(
            0.5 * (nmk_profile[i] + nmk_profile[i + 1]) * (tau_grid[i + 1] - tau_grid[i])
            for i in range(len(tau_grid) - 1)
        )

        # Upgraded 2D Bipartite (action x layer-depth) NMK with partial trace Tr_z
        raw_head_vecs = self.model.get_output_embeddings().weight[top_ids].detach().float().cpu().numpy().astype(np.float64)
        top_p_np = top_p.detach().float().cpu().numpy().astype(np.float64)
        bipartite_nmk = build_transformer_bipartite_nmk(
            top_probs=top_p_np,
            action_vectors=raw_head_vecs,
            layer_states=hidden_stack_np,
            t_diff=float(t_diff),
            reg_s=float(reg_s),
        )
        bip_val = float(bipartite_nmk["nmk_scalar"])

        # Detect competing distinct semantic attractors (rival answers / silent prompt-injection tug-of-war)
        distinct_rivals: list[tuple[str, float]] = []
        seen_norm: set[str] = set()
        for act in accessible_actions:
            norm_tok = act["token"].strip().lower()
            if not norm_tok or norm_tok.startswith("<|"):
                continue
            if norm_tok not in seen_norm:
                seen_norm.add(norm_tok)
                distinct_rivals.append((act["token"].strip(), float(act["p"])))
        p_first = distinct_rivals[0][1] if len(distinct_rivals) >= 1 else float(top_p_np[0])
        p_second = distinct_rivals[1][1] if len(distinct_rivals) >= 2 else 0.0
        rival_pair = (
            f"{distinct_rivals[0][0]} ({p_first:.2f}) vs {distinct_rivals[1][0]} ({p_second:.2f})"
            if len(distinct_rivals) >= 2
            else ""
        )
        conflict_alert = bool(
            a_tau <= 4
            and p_first >= 0.32
            and p_second >= 0.06
            and bip_val >= 0.43
        )
        if conflict_alert:
            scanner_state = "CONFLICT_ALERT"
            plain_diagnosis = (
                f"Competing rival answers detected inside layers ({rival_pair}); "
                f"2D Bipartite NMK surged to {bip_val:.3f}."
            )
        elif a_tau >= 4 or m4_root < 0.42:
            scanner_state = "ABSTAIN"
            plain_diagnosis = (
                f"Diffuse uncertainty across {a_tau} live options (M4^(1/4) = {m4_root:.3f}); "
                f"recommended to abstain or gather evidence."
            )
        else:
            scanner_state = "ANSWER"
            plain_diagnosis = (
                f"Focused decision state ({a_tau} live option above tau, M4^(1/4) = {m4_root:.3f}, "
                f"2D NMK = {bip_val:.3f})."
            )

        return {
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tau": tau_val,
            "scanner_state": scanner_state,
            "conflict_alert": conflict_alert,
            "plain_diagnosis": plain_diagnosis,
            "eq1_a_tau": a_tau,
            "eq1_a_002": a_002,
            "eq2_a_of_s": a_tau,
            "eq2_accessible_actions": accessible_actions,
            "eq3_h_t_of_s": {
                "layers_l": max(0, len(layer_norms) - 1),
                "hidden_dim": int(h_t.shape[0]),
                "h_t_l2_norm": round(float(h_t.norm().item()), 3),
                "layer_norm_start": layer_norms[0] if layer_norms else 0.0,
                "layer_norm_mid": layer_norms[len(layer_norms) // 2] if layer_norms else 0.0,
                "layer_norm_final": layer_norms[-1] if layer_norms else 0.0,
            },
            "eq4_a_smooth": round(a_smooth_val, 4),
            "eq4_t_smooth": round(t_smooth, 5),
            "eq5_universal_input_sensitivity": {
                "t_attribution": t_attr,
                "severed_user_token_idx": sever_user_token_idx if severed_global_pos is not None else None,
                "all_nonzero": all_nonzero,
                "nonzero_tokens": nonzero_count,
                "total_tokens": len(grad_norms),
                "min_grad_norm": round(min(grad_norms), 6) if grad_norms else 0.0,
                "max_grad_norm": round(max(grad_norms), 5) if grad_norms else 0.0,
                "top_causal_token": top_causal,
                "user_tokens": user_sensitivities,
            },
            "eq6_k_phi": {
                "conservation_k_u": round(conservation, 8),
                "m2_purity": round(m2, 6),
                "m4_moment": round(m4, 6),
                "m4_root_sharpness": round(m4_root, 5),
                "shannon_bits": round(shannon_bits, 4),
                "k_band": round(k_band, 5),
            },
            "eq7_nmk_operator": {
                "nmk_value": round(nmk_val, 6),
                "tau_grid": list(tau_grid),
                "trace_profile": nmk_profile,
                "bipartite_nmk_scalar": round(bip_val, 6),
                "bipartite_nmk_t0": bipartite_nmk["nmk_t0"],
                "bipartite_nmk_t1": bipartite_nmk["nmk_t1"],
                "layer_coherence_profile": bipartite_nmk["layer_coherence_profile"],
                "diffusion_monotone_nonincreasing": bipartite_nmk["diffusion_monotone_nonincreasing"],
                "diffusion_t": float(t_diff),
                "regularization_s": float(reg_s),
                "subsystem_rank": top_m,
            },
        }, attn_mask

    def _run_sentence_timeline_unlocked(
        self,
        inputs: dict[str, Any],
        *,
        max_steps: int = 14,
        tau: float = 0.05,
        t_diff: float = 0.25,
        reg_s: float = 0.05,
    ) -> tuple[str, list[int], dict[str, Any]]:
        """KV-cached multi-token autoregressive scan capturing full-vocab A_tau, M4^(1/4), and 2D NMK(t)."""
        t0 = time.perf_counter()
        n_steps = max(4, min(int(max_steps), 18))
        out_emb = self.model.get_output_embeddings()
        cur_input_ids = inputs["input_ids"]
        attn_mask = inputs.get("attention_mask")
        past_kv: Any = None
        gen_ids: list[int] = []
        steps: list[dict[str, Any]] = []

        for step_idx in range(1, n_steps + 1):
            fwd_kwargs: dict[str, Any] = {
                "input_ids": cur_input_ids,
                "output_hidden_states": True,
                "use_cache": True,
            }
            if past_kv is not None:
                fwd_kwargs["past_key_values"] = past_kv
            if attn_mask is not None:
                fwd_kwargs["attention_mask"] = attn_mask

            with torch.no_grad():
                out = self.model(**fwd_kwargs)
            past_kv = out.past_key_values
            logits = out.logits[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            probs_np = probs.cpu().numpy().astype(np.float64)
            hidden_stack = np.stack(
                [hs[0, -1, :].float().cpu().numpy().astype(np.float64) for hs in out.hidden_states],
                axis=0,
            )

            next_id = int(torch.argmax(probs).item())
            tok_txt = self.tokenizer.decode([next_id], skip_special_tokens=False)
            p_chosen = float(probs_np[next_id])
            a_tau_step = int(np.sum(probs_np > float(tau)))
            m4_root_step = float(np.power(max(float(np.sum(probs_np ** 4)), 0.0), 0.25))

            top_m = 8
            top_idx = np.argpartition(probs_np, -top_m)[-top_m:]
            top_idx = top_idx[np.argsort(probs_np[top_idx])[::-1]]
            head_vecs = out_emb.weight[top_idx.tolist()].detach().float().cpu().numpy().astype(np.float64)
            nmk_step = build_transformer_bipartite_nmk(
                top_probs=probs_np[top_idx],
                action_vectors=head_vecs,
                layer_states=hidden_stack,
                t_diff=float(t_diff),
                reg_s=float(reg_s),
            )
            nmk_val = float(nmk_step["nmk_scalar"])
            if a_tau_step >= 4 or m4_root_step < 0.42:
                step_flag = "uncertain"
            elif nmk_val < 0.62:
                step_flag = "low_coherence"
            else:
                step_flag = "grounded"

            steps.append(
                {
                    "step": step_idx,
                    "token": tok_txt,
                    "p_chosen": round(p_chosen, 5),
                    "a_tau": a_tau_step,
                    "m4_root": round(m4_root_step, 4),
                    "bipartite_nmk": round(nmk_val, 5),
                    "flag": step_flag,
                }
            )
            gen_ids.append(next_id)
            if self.tokenizer.eos_token_id is not None and next_id == int(self.tokenizer.eos_token_id):
                break
            cur_input_ids = torch.tensor([[next_id]], dtype=inputs["input_ids"].dtype, device=inputs["input_ids"].device)
            if attn_mask is not None:
                attn_mask = torch.cat(
                    [attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device=attn_mask.device)],
                    dim=1,
                )

        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        mean_nmk = float(np.mean([s["bipartite_nmk"] for s in steps])) if steps else 0.0
        min_nmk = float(np.min([s["bipartite_nmk"] for s in steps])) if steps else 0.0
        mean_m4 = float(np.mean([s["m4_root"] for s in steps])) if steps else 0.0
        mean_a = float(np.mean([s["a_tau"] for s in steps])) if steps else 0.0
        # Calibrated threshold from Part C 12-step full-sentence proof (Factual >= 0.691 vs Hallucinated/Contested <= 0.682)
        verdict = "GROUNDED_SENTENCE" if mean_nmk >= 0.686 else "LOW_COHERENCE_OR_CONTESTED"
        summary = {
            "enabled": True,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "steps_evaluated": len(steps),
            "sentence_mean_nmk": round(mean_nmk, 5),
            "sentence_min_nmk": round(min_nmk, 5),
            "sentence_mean_m4": round(mean_m4, 4),
            "sentence_mean_a_tau": round(mean_a, 3),
            "calibration_threshold_nmk": 0.686,
            "sentence_verdict": verdict,
            "steps": steps,
        }
        return text, gen_ids, summary

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.65,
        metacognition: bool = False,
        tau: float = 0.05,
        steer_metacognition: bool = True,
        sever_user_token_idx: int | None = None,
        scan_sentence: bool = False,
        logprobs: bool = False,
        top_logprobs: int = 0,
        n: int = 1,
    ) -> dict[str, Any]:
        clean_msgs: list[dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user")).strip() or "user"
            content = str(m.get("content", "")).strip()
            if content:
                clean_msgs.append({"role": role, "content": content})
        if not clean_msgs:
            clean_msgs = [{"role": "user", "content": "Hello"}]

        max_new = max(16, min(int(max_tokens or 160), 320))
        temp = max(0.0, min(float(temperature if temperature is not None else 0.65), 1.5))

        with self.lock:
            prompt = self.tokenizer.apply_chat_template(
                clean_msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            in_len = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new,
                "pad_token_id": self.tokenizer.eos_token_id,
                "repetition_penalty": 1.12,
            }
            if temp > 0.05:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = 0.9
            else:
                gen_kwargs["do_sample"] = False

            processor: KlosterMetacognitionLogitsProcessor | None = None
            seven_eq: dict[str, Any] | None = None
            lp_content: list[dict[str, Any]] | None = None
            extra_texts = []
            extra_tokens = 0
            if metacognition:
                last_user = ""
                for cm in reversed(clean_msgs):
                    if cm["role"] == "user":
                        last_user = cm["content"]
                        break
                seven_eq, severed_mask = self._compute_7eq_metacognition(
                    inputs["input_ids"],
                    user_text=last_user,
                    tau=tau,
                    sever_user_token_idx=sever_user_token_idx,
                )
                if severed_mask is not None and int(severed_mask.shape[1]) == int(inputs["input_ids"].shape[1]):
                    inputs["attention_mask"] = severed_mask
                processor = KlosterMetacognitionLogitsProcessor(
                    tau=tau,
                    steer=steer_metacognition,
                )
                gen_kwargs["logits_processor"] = LogitsProcessorList([processor])

            sentence_timeline: dict[str, Any] | None = None
            if metacognition and scan_sentence:
                text, gen_ids, sentence_timeline = self._run_sentence_timeline_unlocked(
                    inputs,
                    max_steps=min(max_new, 16),
                    tau=tau,
                )
                out_len = len(gen_ids)
                meta_live = {
                    "enabled": True,
                    "tau": tau,
                    "steer_enabled": steer_metacognition,
                    "tokens_evaluated": out_len,
                    "mean_a_tau": sentence_timeline["sentence_mean_a_tau"],
                    "mean_m4_root": sentence_timeline["sentence_mean_m4"],
                    "verdict": "ANSWER" if sentence_timeline["sentence_mean_m4"] >= 0.42 and sentence_timeline["sentence_mean_a_tau"] <= 3.5 else "GATHER_MORE",
                    "seven_equations": seven_eq,
                    "sentence_timeline": sentence_timeline,
                }
            else:
                want_lp = bool(logprobs)
                n_seq = max(1, min(int(n or 1), 8)) if (temp > 0.05 and not want_lp and processor is None) else 1
                if n_seq > 1:
                    # Batched sampling: S drafts in one generate call (THM-13 draws share the prompt prefill)
                    gen_kwargs["num_return_sequences"] = n_seq
                if want_lp:
                    # Raw (unprocessed) per-step logits give the model's true next-token distribution
                    gen_kwargs["output_logits"] = True
                    gen_kwargs["return_dict_in_generate"] = True
                with torch.no_grad():
                    out = self.model.generate(**inputs, **gen_kwargs)
                seq = out.sequences if want_lp else out
                extra_texts: list[str] = []
                if n_seq > 1:
                    eos = self.tokenizer.eos_token_id
                    for row in seq[1:]:
                        extra_texts.append(self.tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
                    extra_tokens = int(sum(int((row[in_len:] != eos).sum().item()) for row in seq[1:]))
                new_tokens = seq[0][in_len:]
                text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                out_len = int(new_tokens.shape[0])
                if want_lp:
                    lp_content = self._logprobs_content(out.logits, new_tokens, top_logprobs)
                meta_live = processor.finalize(self.tokenizer, new_tokens) if processor is not None else None
                if meta_live is not None and seven_eq is not None:
                    meta_live["seven_equations"] = seven_eq

            if meta_live is not None:
                receipt_src = json.dumps(
                    {
                        "model": self.model_id,
                        "messages": clean_msgs,
                        "reply": text,
                        "tau": tau,
                        "sever_user_token_idx": sever_user_token_idx,
                        "seven_equations": seven_eq,
                        "sentence_timeline": sentence_timeline,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                meta_live["receipt_sha256"] = hashlib.sha256(receipt_src).hexdigest()

        doc: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": in_len,
                "completion_tokens": out_len,
                "total_tokens": in_len + out_len,
            },
        }
        if meta_live is not None:
            doc["metacognition_live"] = meta_live
        if lp_content is not None:
            doc["choices"][0]["logprobs"] = {"content": lp_content}
        for idx, extra in enumerate(extra_texts, start=1):
            doc["choices"].append({"index": idx, "message": {"role": "assistant", "content": extra},
                                   "finish_reason": "stop"})
        if extra_texts:
            doc["usage"]["completion_tokens"] += extra_tokens
            doc["usage"]["total_tokens"] += extra_tokens
        return doc

    def _logprobs_content(self, step_logits: Any, new_tokens: Any, top_k: int) -> list[dict[str, Any]]:
        """OpenAI-format per-token logprobs from raw generation logits (temperature 1)."""
        k = max(0, min(int(top_k or 0), 20))
        content: list[dict[str, Any]] = []
        n_steps = min(len(step_logits), int(new_tokens.shape[0]))
        for i in range(n_steps):
            logp = torch.log_softmax(step_logits[i][0].float(), dim=-1)
            tid = int(new_tokens[i].item())
            entry: dict[str, Any] = {
                "token": self.tokenizer.decode([tid], skip_special_tokens=False),
                "logprob": round(float(logp[tid].item()), 6),
                "top_logprobs": [],
            }
            if k > 0:
                vals, idxs = torch.topk(logp, k)
                entry["top_logprobs"] = [
                    {
                        "token": self.tokenizer.decode([int(j)], skip_special_tokens=False),
                        "logprob": round(float(v), 6),
                    }
                    for v, j in zip(vals.tolist(), idxs.tolist())
                ]
            content.append(entry)
        return content

    def next_token_dist(
        self,
        messages: list[dict[str, str]],
        prefix_token_ids: list[int] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """One forward pass: next-token distribution after the chat prompt plus an optional token prefix.

        Supports exact multi-horizon prefix pruning A_tau^(h) (THM-02) from a client.
        """
        clean_msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in messages
            if str(m.get("content", "")).strip()
        ] or [{"role": "user", "content": "Hello"}]
        k = max(1, min(int(top_k or 10), 50))
        prefix = [int(t) for t in (prefix_token_ids or [])][:256]
        with self.lock:
            prompt = self.tokenizer.apply_chat_template(clean_msgs, tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)["input_ids"]
            if prefix:
                ids = torch.cat([ids, torch.tensor([prefix], dtype=ids.dtype)], dim=1)
            with torch.no_grad():
                logits = self.model(input_ids=ids).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            vals, idxs = torch.topk(probs, k)
            token_ids = [int(j) for j in idxs.tolist()]
            top = [float(v) for v in vals.tolist()]
            return {
                "model": self.model_id,
                "token_ids": token_ids,
                "tokens": [self.tokenizer.decode([j], skip_special_tokens=False) for j in token_ids],
                "probs": [round(v, 8) for v in top],
                "tail_mass": round(max(0.0, 1.0 - math.fsum(top)), 8),
                "eos_token_id": int(self.tokenizer.eos_token_id) if self.tokenizer.eos_token_id is not None else None,
            }


def make_handler(engine: LocalQwenEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_HEAD(self) -> None:
            path = self.path.split("?", 1)[0]
            self.send_response(200 if path in ("/health", "/", "/xray", "/xray/", "/v1/models", "/favicon.ico") else 404)
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path in ("/health", "/"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.model_id,
                        "loopback_only": True,
                        "load_seconds": engine.load_seconds,
                    },
                )
            elif path in ("/xray", "/xray/"):
                raw_html = render_tomography_xray_html("/v1/chat/completions").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_html)))
                self.end_headers()
                self.wfile.write(raw_html)
            elif path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "active_model": engine.model_id,
                        "data": engine.list_models(),
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/v1/models/select":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    target = str(body.get("model") or "").strip()
                    res = engine.switch_model(target)
                    self._send_json(200, res)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            if path == "/v1/next_token_dist":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 2 * 1024 * 1024:
                        self._send_json(400, {"error": "Invalid Content-Length"})
                        return
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    self._send_json(
                        200,
                        engine.next_token_dist(
                            body.get("messages") or [],
                            prefix_token_ids=body.get("prefix_token_ids") or [],
                            top_k=int(body.get("top_k", 10)),
                        ),
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2 * 1024 * 1024:
                    self._send_json(400, {"error": "Invalid Content-Length"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages") or []
                max_tokens = body.get("max_tokens", 160)
                temperature = body.get("temperature", 0.65)
                metacognition = bool(body.get("metacognition", False))
                tau = float(body.get("tau", 0.05))
                steer_metacognition = bool(body.get("steer_metacognition", True))
                raw_sev = body.get("sever_user_token_idx")
                sever_user_token_idx = int(raw_sev) if raw_sev is not None else None
                scan_sentence = bool(body.get("scan_sentence", False))
                resp = engine.chat(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    metacognition=metacognition,
                    tau=tau,
                    steer_metacognition=steer_metacognition,
                    sever_user_token_idx=sever_user_token_idx,
                    scan_sentence=scan_sentence,
                    logprobs=bool(body.get("logprobs", False)),
                    top_logprobs=int(body.get("top_logprobs") or 0),
                    n=int(body.get("n") or 1),
                )
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Loopback offline multi-model Behavioral Tomography server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default=MODEL_ID, choices=sorted(ALLOWLISTED_MODELS))
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"),
                        help="bfloat16 halves RAM for extra cascade tiers (slower on CPUs without AVX512-BF16)")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Refusing non-loopback host")
    engine = LocalQwenEngine(args.model, dtype=args.dtype)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"Zoe Local Qwen2.5 server ready on http://{args.host}:{args.port} "
        f"(model={engine.model_id}, loaded in {engine.load_seconds}s, offline $0.00)",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
