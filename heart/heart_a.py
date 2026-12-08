"""
HEART-A: training-free attribute control for text-to-image diffusion models.

Supports SD1.5, SDXL, SD3/SD3.5-medium, Flux-schnell and Flux-dev.

We probe an attribute direction (old vs. young, smiling vs. frowning, ...) in
each text encoder's embedding space from a pool of contrastive prompts, then
rotate the relevant token embeddings along that direction at inference time.

In heart_s.py, theta is a fraction of the arc between two concept
anchors, not an angle. The values do not transfer between the two scripts.

Edit sites, per model
---------------------
SD1.5          CLIP-L seq (768): subject, EOT, downstream, PAD
SDXL           CLIP-L seq (768) + CLIP-G seq (1280): subject, EOT, downstream
               CLIP-G pooled (1280) via added_cond_kwargs['text_embeds']
SD3 / SD3.5    CLIP-L seq + CLIP-G seq (rows 0-76 of encoder_hidden_states),
               T5 seq (4096), CLIP-L / CLIP-G pooled (2048 total).
               The pooled vectors feed AdaLN, not cross-attention, and carry
               little attribute signal; we leave them off by default.
Flux           T5 seq (4096) + CLIP-L pooled (768)
               schnell: 4 steps, guidance 0.0, T5 length 256
               dev:     28 steps, embedded guidance 3.5, T5 length 512

"""

import argparse
import math
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from transformers.modeling_outputs import BaseModelOutputWithPooling

# Template pools

L1_TEMPLATES = [
    "a photo of a {c}", "a {c}", "a bad photo of a {c}", "a blurry photo of a {c}",
    "a bright photo of a {c}", "a dark photo of a {c}", "a cropped photo of a {c}",
    "a close-up photo of a {c}", "a close-up of a {c}", "a high-quality photo of a {c}",
    "a low quality photo of a {c}", "a photo of the large {c}", "a photo of the small {c}",
    "a photo of a large {c}", "a photo of a small {c}", "a photo of the {c}",
    "a photo of my {c}", "a photo of one {c}", "a photo of many {c}",
    "a good photo of a {c}", "a good photo of the {c}", "a rendition of a {c}",
    "a rendition of the {c}", "a nice photo of a {c}", "an origami {c}",
    "a sketch of a {c}", "a sketch of the {c}", "a drawing of a {c}",
    "a drawing of the {c}", "a painting of a {c}", "a painting of the {c}",
    "a plastic {c}", "a plushie {c}", "a cartoon {c}", "a toy {c}",
    "a sculpture of a {c}", "a tattoo of a {c}", "a embroidered {c}",
    "a pixelated photo of a {c}", "a jpeg corrupted photo of a {c}",
    "an illustration of a {c}", "an illustration of the {c}",
    "a {c} in the wild", "a {c} in nature", "a {c} outdoors", "a {c} indoors",
    "a {c} in a forest", "a {c} in a park", "a {c} in a garden",
    "a {c} in the city", "a {c} in sunlight", "a {c} in the mountains",
    "a {c} in a field", "a {c} in a meadow", "a {c} on a white background",
    "a {c} on grass", "a {c} on a table", "a {c} on the floor",
    "a {c} by the window", "a {c} looking at the camera", "a {c} from behind",
    "a {c} resting", "a {c} running", "a {c} playing", "a {c} sleeping",
    "a {c} standing", "a {c} sitting", "a portrait of a {c}", "a portrait of the {c}",
    "a closeup photo of a {c}", "a realistic photo of a {c}",
    "a beautiful photo of a {c}", "a professional photo of a {c}",
    "an image of a {c}", "a picture of a {c}", "a photograph of a {c}",
    "itap of a {c}", "itap of the {c}", "itap of my {c}",
]

PHOTO_STYLES = ["", "a photo of", "a portrait of", "a painting of"]
QUALITIES    = ["", "beautiful"]
ETHNICITIES  = [
    "", "asian", "african-american", "caucasian", "white",
    "arab", "black", "african", "american", "south-american", "indian",
]

ATTR_CONTROL_BASE_AGE = [
    ("man",    "old man",        "young man"),
    ("woman",  "old woman",      "young woman"),
    ("person", "old person",     "young person"),
    ("man",    "very old man",   "very young man"),
    ("woman",  "very old woman", "very young woman"),
    ("person", "very old person","very young person"),
]

# Rich descriptor pools (TextSlider-style)

_AGE_DESCRIPTOR_PAIRS = [
    ("elderly",        "young"),
    ("old",            "young"),
    ("very old",       "very young"),
    ("aged",           "youthful"),
    ("wrinkled",       "smooth-skinned"),
    ("gray-haired",    "dark-haired"),
    ("white-haired",   "full-haired"),
    ("frail",          "energetic"),
    ("mature",         "fresh"),
    ("age-spotted",    "clear-skinned"),
    ("sagging-skinned","tight-skinned"),
    ("thinning-haired","thick-haired"),
]
ATTR_CONTROL_BASE_AGE_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _AGE_DESCRIPTOR_PAIRS
    for noun in ["man", "woman", "person"]
]

_SMILE_DESCRIPTOR_PAIRS = [
    ("smiling",   "frowning"),
    ("happy",     "sad"),
    ("joyful",    "grumpy"),
    ("laughing",  "neutral-expression"),
    ("grinning",  "sullen"),
]
ATTR_CONTROL_BASE_SMILE_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _SMILE_DESCRIPTOR_PAIRS
    for noun in ["man", "woman", "person"]
]

# No hyphens here. CLIP's BPE turns "curly-haired" into three tokens, one of
# which is a bare "-". With every pair hyphenated the probed direction on SDXL
# CLIP-L was weak (16 deg, edit invisible) compared with 35-40 deg for age,
# smile and weight. "curly haired" or just "curly" are also how captions
# actually phrase it. Descriptors still come before the noun.
_CURLYHAIR_DESCRIPTOR_PAIRS = [
    ("curly",                   "straight"),
    ("curly haired",            "straight haired"),
    ("wavy haired",             "flat haired"),
    ("frizzy haired",           "sleek haired"),
    ("voluminous curly haired", "smooth straight haired"),
    ("afro haired",             "poker straight haired"),
]
ATTR_CONTROL_BASE_CURLYHAIR_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _CURLYHAIR_DESCRIPTOR_PAIRS
    for noun in ["man", "woman", "person"]
]

_RUSTY_DESCRIPTOR_PAIRS = [
    ("rusty",        "clean"),
    ("corroded",     "polished"),
    ("weathered",    "pristine"),
    ("oxidized",     "shiny"),
    ("peeling-paint","new-paint"),
]
ATTR_CONTROL_BASE_RUSTY_RICH = [
    ("car", f"{pos} car", f"{neg} car")
    for pos, neg in _RUSTY_DESCRIPTOR_PAIRS
]

_WEIGHT_DESCRIPTOR_PAIRS = [
    ("chubby",       "skinny"),
    ("overweight",   "slim"),
    ("round-faced",  "thin-faced"),
    ("full-cheeked", "sharp-featured"),
    ("plump",        "slender"),
    ("heavy-set",    "lean"),
]
ATTR_CONTROL_BASE_WEIGHT_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _WEIGHT_DESCRIPTOR_PAIRS
    for noun in ["man", "woman", "person"]
]

ATTRIBUTE_REGISTRY = {
    # Age - standard Baumann et al. style
    "age":         {"pos_adjective": "old",       "neg_adjective": "young",
                    "base_prompts": ATTR_CONTROL_BASE_AGE},
    # Age - rich descriptor pool (stronger direction, meaningful downstream)
    "age_rich":    {"pos_adjective": "old",       "neg_adjective": "young",
                    "base_prompts": ATTR_CONTROL_BASE_AGE_RICH},
    # Smile
    "smile":       {"pos_adjective": "smiling",   "neg_adjective": "frowning",
                    "base_prompts": None},
    "smile_rich":  {"pos_adjective": "smiling",   "neg_adjective": "frowning",
                    "base_prompts": ATTR_CONTROL_BASE_SMILE_RICH},
    # Expression
    "happy":       {"pos_adjective": "happy",     "neg_adjective": "sad",
                    "base_prompts": None},
    # Hair
    "hair_length": {"pos_adjective": "long-haired","neg_adjective":"short-haired",
                    "base_prompts": None},
    "hair_color":  {"pos_adjective": "blonde",    "neg_adjective": "dark-haired",
                    "base_prompts": None},
    "curly_hair_rich": {"pos_adjective": "curly-haired", "neg_adjective": "straight-haired",
                        "base_prompts": ATTR_CONTROL_BASE_CURLYHAIR_RICH},
    # Body weight
    "weight":      {"pos_adjective": "overweight","neg_adjective": "slim",
                    "base_prompts": None},
    "weight_rich": {"pos_adjective": "chubby",    "neg_adjective": "skinny",
                    "base_prompts": ATTR_CONTROL_BASE_WEIGHT_RICH},
    # Objects
    "fluffy":      {"pos_adjective": "fluffy",    "neg_adjective": "smooth",
                    "base_prompts": None},
    "rusty_rich":  {"pos_adjective": "rusty",     "neg_adjective": "clean",
                    "base_prompts": ATTR_CONTROL_BASE_RUSTY_RICH},
    "price":       {"pos_adjective": "expensive", "neg_adjective": "cheap",
                    "base_prompts": None},
    "worn":        {"pos_adjective": "old",       "neg_adjective": "new",
                    "base_prompts": None},
    "size":        {"pos_adjective": "large",     "neg_adjective": "small",
                    "base_prompts": None},
}

from attribute_pools import HEART_BENCH_ENTRIES, BENCH_PROBES, BENCH_REWRITES

# Benchmark attributes override any same-named entry in the base table.
ATTRIBUTE_REGISTRY.update(HEART_BENCH_ENTRIES)


def _build_prefix(style, quality, ethnicity):
    if style:
        inner = [p for p in ["a", quality, ethnicity] if p]
        return (style + " " + " ".join(inner)).strip()
    else:
        inner = [p for p in ["a", quality, ethnicity] if p]
        return " ".join(inner).strip()


def build_pool_from_attribute(attribute, concept, use_ethnicity: bool = True):
    """
    Build (pos_prompts, neg_prompts, pos_adj, neg_adj) from ATTRIBUTE_REGISTRY.
    Expands PHOTO_STYLES × QUALITIES × ETHNICITIES × base_prompts.
    """
    if attribute not in ATTRIBUTE_REGISTRY:
        raise ValueError(
            f"Unknown attribute '{attribute}'. "
            f"Known: {list(ATTRIBUTE_REGISTRY.keys())}."
        )
    entry    = ATTRIBUTE_REGISTRY[attribute]
    pos_adj  = entry["pos_adjective"]
    neg_adj  = entry["neg_adjective"]
    base     = entry["base_prompts"]

    _is_person = entry.get("person", True)
    _eth = ETHNICITIES if (use_ethnicity and _is_person) else [""]
    pos_prompts, neg_prompts = [], []
    for style in PHOTO_STYLES:
        for quality in QUALITIES:
            for ethnicity in _eth:
                prefix = _build_prefix(style, quality, ethnicity)
                if base is not None:
                    for (noun, pos_phrase, neg_phrase) in base:
                        if prefix:
                            pos_prompts.append(f"{prefix} {pos_phrase}")
                            neg_prompts.append(f"{prefix} {neg_phrase}")
                        else:
                            pos_prompts.append(pos_phrase)
                            neg_prompts.append(neg_phrase)
                else:
                    if prefix:
                        pos_prompts.append(f"{prefix} {pos_adj} {concept}")
                        neg_prompts.append(f"{prefix} {neg_adj} {concept}")
                    else:
                        pos_prompts.append(f"{pos_adj} {concept}")
                        neg_prompts.append(f"{neg_adj} {concept}")
    return pos_prompts, neg_prompts, pos_adj, neg_adj


def build_l1_pool(concept, pos_adj, neg_adj, n=50):
    pos = [t.format(c=f"{pos_adj} {concept}") for t in L1_TEMPLATES][:n]
    neg = [t.format(c=f"{neg_adj} {concept}") for t in L1_TEMPLATES][:n]
    return pos, neg


# Token utilities

def find_subword_positions(input_ids: torch.Tensor, concept_ids: list) -> list:
    n = len(concept_ids)
    cids = torch.tensor(concept_ids)
    for start in range(len(input_ids) - n + 1):
        if (input_ids[start:start + n] == cids).all():
            return list(range(start, start + n))
    for pos, tid in enumerate(input_ids):
        if tid.item() in concept_ids:
            return [pos]
    return []


# Kent fit

def fit_kent(unit_vectors: torch.Tensor) -> dict:
    X = unit_vectors.float()
    N, D = X.shape
    S = X.mean(dim=0)
    r_bar = float(S.norm())
    mu = F.normalize(S, dim=0)
    kappa = float(r_bar * (D - r_bar**2) / (1.0 - r_bar**2 + 1e-10))
    proj = (X @ mu).unsqueeze(1) * mu.unsqueeze(0)
    tang = X - proj
    tc   = tang - tang.mean(dim=0)   # (N, D) centred tangent vectors

    # For large D (T5 is 4096) eigh on the (D, D) covariance is slow and can fail
    # with MKL. We have far fewer samples than dimensions, so we take the
    # eigenvectors of the (N, N) Gram matrix instead and map them back:
    #     tc @ tc.T = V Λ V.T   =>   U = tc.T @ V @ Λ^{-1/2}
    import numpy as np

    if D > 1024:
        # Dual trick: work in (N, N) space
        gram = (tc @ tc.T).cpu().numpy() / max(N - 1, 1)   # (N, N)
        eigvals_np, V = np.linalg.eigh(gram)                # ascending
        eigvals_np = eigvals_np[::-1].copy()                # descending
        V          = V[:, ::-1].copy()                      # descending

        # Recover top-2 primal eigenvectors
        lam1 = float(eigvals_np[0]); lam2 = float(eigvals_np[1])
        tc_np = tc.cpu().numpy()

        def primal_vec(k, lam_k):
            if abs(lam_k) < 1e-10:
                return np.zeros(D, dtype=np.float32)
            v = V[:, k]
            u = tc_np.T @ v / (np.sqrt(abs(lam_k)) * np.sqrt(max(N-1, 1)))
            norm = np.linalg.norm(u)
            return u / norm if norm > 1e-10 else u

        g1 = primal_vec(0, lam1)
        g2 = primal_vec(1, lam2)
        all_eigvals = eigvals_np
        all_eigvecs = None   # full primal matrix not computed (too large)
    else:
        # Standard (D, D) covariance - use torch first, numpy fallback
        cov = (tc.T @ tc) / max(N - 1, 1)
        try:
            eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov)
            eigvals_np = eigvals_asc.flip(0).numpy()
            eigvecs_np = eigvecs_asc.flip(1).numpy()
        except RuntimeError:
            cov_np = cov.cpu().numpy()
            eigvals_np, eigvecs_np = np.linalg.eigh(cov_np)
            eigvals_np = eigvals_np[::-1].copy()
            eigvecs_np = eigvecs_np[:, ::-1].copy()
        lam1 = float(eigvals_np[0]); lam2 = float(eigvals_np[1])
        g1   = eigvecs_np[:, 0];      g2   = eigvecs_np[:, 1]
        all_eigvals = eigvals_np;      all_eigvecs = eigvecs_np

    return {
        "mu": mu.numpy(), "r_bar": r_bar, "kappa": kappa,
        "eigvals": all_eigvals,
        "eigvecs": all_eigvecs,
        "gamma1": g1, "gamma2": g2,
        "lambda1": lam1, "lambda2": lam2,
        "N": N, "D": D,
    }


# Core math

def tangent_project(vec, mu):
    return vec - np.dot(vec, mu) * mu


def compute_edit_direction(h_pos, h_neg, mu):
    delta = h_pos - h_neg
    delta_tan = tangent_project(delta, mu)
    norm = float(np.linalg.norm(delta_tan))
    if norm < 1e-12:
        raise ValueError("Δ^tan near-zero.")
    edit_dir = delta_tan / norm
    cos_ab = float(np.clip(np.dot(h_pos, h_neg), -1, 1))
    return {"edit_dir": edit_dir, "delta_tan_norm": norm,
            "angle_delta": float(np.degrees(np.arccos(cos_ab)))}


# Geodesic edit

def apply_edit(h_unit: torch.Tensor, mu_neg: torch.Tensor,
               mu_pos: torch.Tensor, edit_dir: torch.Tensor,
               theta: float, recon_mode: str = 'geodesic',
               eps: float = 1e-8) -> torch.Tensor:
    if abs(theta) < eps:
        return h_unit
    d = F.normalize(edit_dir.to(h_unit.device), dim=-1)
    if recon_mode == 'replacement':
        mu_n = F.normalize(mu_neg.to(h_unit.device), dim=-1)
        h_new = torch.cos(torch.tensor(theta)) * mu_n + \
                torch.sin(torch.tensor(theta)) * d
        return F.normalize(h_new, dim=-1)
    else:  # geodesic
        h_new = torch.cos(torch.tensor(theta)) * h_unit + \
                torch.sin(torch.tensor(theta)) * d
        return F.normalize(h_new, dim=-1)


# Per-encoder probe

class EncoderProbe:
    """
    Collects token embeddings from one text encoder (CLIP-L, CLIP-G or T5).

    For a sequence encoder we keep the subject token, the EOT token and the mean
    of the tokens after the subject. With is_pooled=True we keep only the pooled
    vector (CLIP-L in SD3/Flux, CLIP-G pooled in SDXL/SD3).
    """

    def __init__(self, tokenizer, encoder, device: str,
                 is_pooled: bool = False,
                 hidden_states_layer: int = -2,
                 use_pooler_output: bool = False):
        self.tokenizer = tokenizer
        self.encoder   = encoder
        self.device    = device
        self.is_pooled = is_pooled
        self.hidden_states_layer = hidden_states_layer
        self.use_pooler_output   = use_pooler_output

        self.pad_id = tokenizer.pad_token_id or 0
        self.eos_id = tokenizer.eos_token_id or 49407

    @torch.no_grad()
    def encode_prompt(self, prompt: str, max_length: int = 77):
        tok = self.tokenizer(
            prompt, padding="max_length", max_length=max_length,
            truncation=True, return_tensors="pt"
        ).to(self.device)
        ids = tok.input_ids.squeeze(0).cpu()

        out = self.encoder(tok.input_ids, output_hidden_states=True)

        if self.use_pooler_output:
            pooled = out.pooler_output.squeeze(0).cpu().float()
            return {"pooled": F.normalize(pooled, dim=-1), "ids": ids}

        if self.is_pooled:
            # pooled-only: CLIP encoders expose text_embeds as out[0] when ndim==2
            # or via out.text_embeds for CLIPTextModelWithProjection
            if hasattr(out, 'text_embeds') and out.text_embeds is not None:
                pooled = out.text_embeds.squeeze(0).cpu().float()
            elif hasattr(out, 'pooler_output') and out.pooler_output is not None:
                pooled = out.pooler_output.squeeze(0).cpu().float()
            elif out[0].ndim == 2:
                pooled = out[0].squeeze(0).cpu().float()
            else:
                pooled = out.hidden_states[-1][:, 0].squeeze(0).cpu().float()
            return {"pooled": F.normalize(pooled, dim=-1), "ids": ids}

        # Sequence encoder: use specified hidden layer hidden_states_layer=-2
        # -> penultimate layer (used by SDXL, Attribute Control)
        # hidden_states_layer=0  -> last_hidden_state (used by SD1.5, T5)
        if self.hidden_states_layer == 0:
            seq = (out.last_hidden_state if hasattr(out, 'last_hidden_state')
                   else out[0]).squeeze(0).cpu().float()
        else:
            seq = out.hidden_states[self.hidden_states_layer].squeeze(0).cpu().float()
        seq = F.normalize(seq, dim=-1)   # (L, D) unit normalised

        return {"seq": seq, "ids": ids}

    def get_all_embeddings(self, prompt: str, concept_ids: list,
                           max_length: int = 77):
        """
        Returns embeddings at subject, eot, downstream positions.
        For pooled encoders returns only {"pooled": ...}.
        """
        enc = self.encode_prompt(prompt, max_length)
        ids = enc["ids"]

        if "pooled" in enc:
            return {"pooled": enc["pooled"]}

        seq = enc["seq"]   # (L, D)

        # Subject positions
        subject_positions = find_subword_positions(ids, concept_ids)
        if not subject_positions:
            return None

        # EOT position
        # First EOS, scanned FORWARD. CLIP-L uses the EOS id as its pad id,
        # so a backward scan lands on the last padding slot (76) instead of
        # the real EOT. Forward is correct for CLIP-L, CLIP-G and T5 alike.
        eot_pos = None
        for pos in range(len(ids)):
            if ids[pos].item() == self.eos_id:
                eot_pos = pos; break
        if eot_pos is None:
            return None

        # Downstream: real tokens after subject, before PAD/EOT
        subject_end = max(subject_positions)
        ds_positions = []
        for pos in range(subject_end + 1, len(ids)):
            tid = ids[pos].item()
            if tid == self.pad_id or tid == self.eos_id:
                break
            ds_positions.append(pos)

        h_subject = F.normalize(seq[subject_positions].mean(dim=0), dim=-1)
        h_eot     = seq[eot_pos]
        h_ds      = (F.normalize(seq[ds_positions].mean(dim=0), dim=-1)
                     if ds_positions else None)

        return {
            "subject":           h_subject,
            "eot":               h_eot,
            "downstream":        h_ds,
            "subject_positions": subject_positions,
            "eot_position":      eot_pos,
            "ds_positions":      ds_positions,
        }

    def collect_pool(self, prompts: list, concept_ids: list,
                     max_length: int = 77, batch_size: int = 64):
        """
        Collect embeddings for a list of prompts.
        Returns dict of lists keyed by position type.
        Uses batched encoding for speed.
        """
        bufs = {}
        skipped = 0
        EMBEDDING_KEYS = {"subject", "eot", "downstream", "pooled"}

        # Process in batches
        for batch_start in range(0, len(prompts), batch_size):
            batch = prompts[batch_start:batch_start + batch_size]

            # Tokenize batch
            tok = self.tokenizer(
                batch, padding="max_length", max_length=max_length,
                truncation=True, return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                out = self.encoder(tok.input_ids, output_hidden_states=True)

            # Extract sequence or pooled per sample in batch
            if self.use_pooler_output:
                pooled_batch = out.pooler_output.cpu().float()   # (B, D)
                for b in range(len(batch)):
                    pooled = F.normalize(pooled_batch[b], dim=-1)
                    bufs.setdefault("pooled", []).append(pooled.numpy())
                continue

            if self.is_pooled:
                if hasattr(out, 'text_embeds') and out.text_embeds is not None:
                    pooled_batch = out.text_embeds.cpu().float()
                elif hasattr(out, 'pooler_output') and out.pooler_output is not None:
                    pooled_batch = out.pooler_output.cpu().float()
                else:
                    pooled_batch = out.hidden_states[-1][:, 0].cpu().float()
                for b in range(len(batch)):
                    pooled = F.normalize(pooled_batch[b], dim=-1)
                    bufs.setdefault("pooled", []).append(pooled.numpy())
                continue

            # Sequence encoder
            if self.hidden_states_layer == 0:
                seq_batch = (out.last_hidden_state if hasattr(out, 'last_hidden_state')
                             else out[0]).cpu().float()   # (B, L, D)
            else:
                seq_batch = out.hidden_states[self.hidden_states_layer].cpu().float()
            seq_batch = F.normalize(seq_batch, dim=-1)

            ids_batch = tok.input_ids.cpu()

            for b in range(len(batch)):
                seq = seq_batch[b]   # (L, D)
                ids = ids_batch[b]

                subject_positions = find_subword_positions(ids, concept_ids)
                if not subject_positions:
                    skipped += 1; continue

                # First EOS, forward scan (see note above).
                eot_pos = None
                for pos in range(len(ids)):
                    if ids[pos].item() == self.eos_id:
                        eot_pos = pos; break
                if eot_pos is None:
                    skipped += 1; continue

                subject_end = max(subject_positions)
                ds_positions = []
                for pos in range(subject_end + 1, len(ids)):
                    tid = ids[pos].item()
                    if tid == self.pad_id or tid == self.eos_id:
                        break
                    ds_positions.append(pos)

                h_subject = F.normalize(seq[subject_positions].mean(dim=0), dim=-1)
                h_eot     = seq[eot_pos]
                h_ds      = F.normalize(seq[ds_positions].mean(dim=0), dim=-1) \
                            if ds_positions else None

                emb = {"subject": h_subject, "eot": h_eot, "downstream": h_ds}
                for key, val in emb.items():
                    if key not in EMBEDDING_KEYS or val is None:
                        continue
                    if not isinstance(val, torch.Tensor):
                        continue
                    bufs.setdefault(key, []).append(val.numpy())

        return bufs, skipped


# Multi-encoder probe runner

def probe_encoder(probe: EncoderProbe, pos_prompts: list, neg_prompts: list,
                  concept_ids: list, max_length: int = 77) -> dict:
    """
    Run pairwise antonym probe on one encoder.
    Returns per-position edit directions and Kent fits.

    Returns dict keyed by position type ('subject', 'eot', 'downstream', 'pooled').
    Each value: {"kent": ..., "edit_dir": (D,), "h_pos_mean": (D,),
                 "h_neg_mean": (D,), "delta_tan_norm": float, "angle_delta": float,
                 "neg_embeddings": (N,D)}
    """
    pos_bufs, _  = probe.collect_pool(pos_prompts, concept_ids, max_length, batch_size=64)
    neg_bufs, sk = probe.collect_pool(neg_prompts, concept_ids, max_length, batch_size=64)

    n_valid = min(len(neg_bufs.get("subject", neg_bufs.get("pooled", []))),
                  len(pos_bufs.get("subject", pos_bufs.get("pooled", []))))
    print(f"      Valid pairs: {n_valid}  skipped: {sk}")

    results = {}
    for key in set(neg_bufs.keys()) | set(pos_bufs.keys()):
        if key not in neg_bufs or key not in pos_bufs:
            continue
        neg_arr = np.stack(neg_bufs[key])   # (N, D)
        pos_arr = np.stack(pos_bufs[key])   # (N, D)

        h_neg = neg_arr.mean(0); h_neg /= np.linalg.norm(h_neg) + 1e-10
        h_pos = pos_arr.mean(0); h_pos /= np.linalg.norm(h_pos) + 1e-10

        kent = fit_kent(torch.tensor(neg_arr))
        mu   = kent["mu"]

        try:
            edit = compute_edit_direction(h_pos, h_neg, mu)
        except ValueError as e:
            print(f"      [{key}] skipped: {e}"); continue

        cos_with_mu   = float(np.dot(edit["edit_dir"], mu))
        angle_with_mu = float(np.degrees(np.arccos(np.clip(cos_with_mu, -1, 1))))

        print(f"      [{key}] ‖Δ^tan‖={edit['delta_tan_norm']:.4f}  "
              f"∠(pos,neg)={edit['angle_delta']:.2f}°  "
              f"∠(d̂,μ)={angle_with_mu:.2f}°")

        results[key] = {
            "kent":           kent,
            "edit_dir":       edit["edit_dir"],
            "h_pos_mean":     h_pos,
            "h_neg_mean":     h_neg,
            "neg_embeddings": neg_arr,
            "delta_tan_norm": edit["delta_tan_norm"],
            "angle_delta":    edit["angle_delta"],
            "angle_with_mu":  angle_with_mu,
        }
    return results


# T5 per-position diagnostics

def t5_position_diagnostics(probe: EncoderProbe,
                             pos_prompts: list, neg_prompts: list,
                             concept_ids: list,
                             max_length: int = 256,
                             n_samples: int = 20):
    """
    Print the angle between the positive and negative pools at every T5 position.

    T5 is bidirectional, so the attribute shows up at tokens before and after the
    subject too. This tells you which positions are worth editing. It uses the
    first n_samples prompt pairs, since it needs a full sequence per prompt.

    Returns a list of (pos, token, sep_deg, delta_norm, note, is_subject).
    """
    import numpy as np

    # Use a representative single pair for tokenization reference
    ref_prompt = neg_prompts[0]
    tok = probe.tokenizer(
        ref_prompt, padding="max_length", max_length=max_length,
        truncation=True, return_tensors="pt"
    )
    ref_ids = tok.input_ids.squeeze(0).cpu()

    # Find real token length (before PAD/EOS)
    real_len = 0
    for i, tid in enumerate(ref_ids):
        if tid.item() == (probe.eos_id or 1):
            real_len = i + 1; break
    if real_len == 0:
        real_len = min(20, max_length)

    # Collect per-position embeddings for n_samples pairs
    n = min(n_samples, len(pos_prompts), len(neg_prompts))
    pos_bufs = [[] for _ in range(real_len)]   # pos_bufs[pos] = list of (D,) arrays
    neg_bufs = [[] for _ in range(real_len)]

    @torch.no_grad()
    def get_seq(prompt):
        tok = probe.tokenizer(
            prompt, padding="max_length", max_length=max_length,
            truncation=True, return_tensors="pt"
        ).to(probe.device)
        out = probe.encoder(tok.input_ids, output_hidden_states=True)
        if probe.hidden_states_layer == 0:
            seq = (out.last_hidden_state if hasattr(out, 'last_hidden_state')
                   else out[0]).squeeze(0).cpu().float()
        else:
            seq = out.hidden_states[probe.hidden_states_layer].squeeze(0).cpu().float()
        return F.normalize(seq, dim=-1)   # (L, D)

    for i in range(n):
        pos_seq = get_seq(pos_prompts[i])   # (max_length, D)
        neg_seq = get_seq(neg_prompts[i])
        for pos in range(real_len):
            pos_bufs[pos].append(pos_seq[pos].numpy())
            neg_bufs[pos].append(neg_seq[pos].numpy())

    # Decode token strings for display
    def tok_str(tid):
        try:
            s = probe.tokenizer.decode([tid.item()]).strip()
            return s[:10] if s else f"[{tid.item()}]"
        except Exception:
            return f"[{tid.item()}]"

    # Subject positions for marking
    subj_positions = set(find_subword_positions(ref_ids, concept_ids))

    print(f"\n{'─'*60}")
    print(f"  T5 per-position angular separation (N={n} pairs)")
    print(f"  Reference prompt: '{ref_prompt}'")
    print(f"{'─'*60}")
    print(f"  {'pos':>4}  {'token':<12}  {'sep_deg':>8}  {'‖Δ^tan‖':>8}  note")
    print(f"  {'─'*4}  {'─'*12}  {'─'*8}  {'─'*8}  {'─'*10}")

    results = []
    for pos in range(real_len):
        if not pos_bufs[pos] or not neg_bufs[pos]:
            continue
        h_pos = np.stack(pos_bufs[pos]).mean(0)
        h_neg = np.stack(neg_bufs[pos]).mean(0)
        h_pos /= np.linalg.norm(h_pos) + 1e-10
        h_neg /= np.linalg.norm(h_neg) + 1e-10

        cos_val  = float(np.clip(np.dot(h_pos, h_neg), -1, 1))
        sep_deg  = float(np.degrees(np.arccos(cos_val)))

        # Tangent-projected delta norm
        mu = h_neg.copy()
        delta = h_pos - h_neg
        delta_tan = delta - np.dot(delta, mu) * mu
        delta_norm = float(np.linalg.norm(delta_tan))

        tid      = ref_ids[pos]
        token_s  = tok_str(tid)
        is_subj  = pos in subj_positions
        is_eos   = tid.item() == (probe.eos_id or 1)
        is_pad   = tid.item() == (probe.pad_id or 0)

        note = ""
        if is_subj:  note = "← SUBJECT"
        elif is_eos: note = "← EOS"
        elif is_pad: note = "(pad)"

        # Decision threshold - flag positions with sep > 10% of subject sep
        results.append((pos, token_s, sep_deg, delta_norm, note, is_subj))
        print(f"  {pos:>4}  {token_s:<12}  {sep_deg:>7.2f}°  {delta_norm:>8.4f}  {note}")

    print(f"{'─'*60}")

    # Summary: rank by sep_deg
    ranked = sorted(results, key=lambda x: x[2], reverse=True)
    subj_sep = next((r[2] for r in ranked if r[4] == "← SUBJECT"), 1.0)
    print(f"\n  Top positions by separation (threshold = 10% of subject = {0.1*subj_sep:.2f}°):")
    for pos, token_s, sep_deg, delta_norm, note, is_subj in ranked[:10]:
        flag = "EDIT" if sep_deg > 0.1 * subj_sep else "skip"
        print(f"    pos {pos:>3}  {token_s:<12}  {sep_deg:>7.2f}°  → {flag}")
    print()

    return results



def t(arr, device='cpu'):
    return torch.tensor(arr, dtype=torch.float32).to(device)


class SD15Editor:
    """
    Hook for SD1.5 - single CLIP-L encoder.
    Registers hook on pipe.text_encoder.
    Edits: subject, EOT, downstream, PAD.
    """
    def __init__(self, probe_result: dict, theta: float, concept_ids: list,
                 edit_eot: bool, edit_downstream: bool, edit_pad: bool,
                 recon_mode: str, device: str,
                 edit_start_step: int = 0,
                 edit_end_step: int = None,
                 pad_id: int = 49407, eos_id: int = 49407,
                 theta_mode: str = 'flat',
                 downstream_decay: float = 1.0,
                 eot_pad_decay: float = 1.0,
                 per_prompt_theta: bool = False,
                 theta_scale: float = 0.5):

        pos = probe_result   # keys: subject, eot

        self.concept_ids     = concept_ids
        self.theta           = theta
        self.edit_eot        = edit_eot
        self.edit_downstream = edit_downstream
        self.edit_pad        = edit_pad
        self.recon_mode      = recon_mode
        self.pad_id          = pad_id
        self.eos_id          = eos_id
        self.edit_start_step = edit_start_step
        # None = no upper limit: edit from edit_start_step through the final step.
        self.edit_end_step   = edit_end_step
        self.current_step    = 0

        # Theta modulation (same as SDXLEditor)
        #   flat:         every edited position gets the full theta.
        #   proportional: EOT/PAD and downstream get theta scaled by their tangent
        #                 displacement relative to the subject, capped at theta:
        #                   theta_eot = theta * ||d_eot|| / (eot_pad_decay * ||d_subj||)
        #                   theta_ds  = theta * ||d_ds||  / (downstream_decay * ||d_subj||)
        # Larger decay means a weaker edit in that region. Downstream reuses the
        # subject direction and PAD reuses the EOT direction.
        self.theta_mode        = theta_mode
        self.downstream_decay  = downstream_decay
        self.eot_pad_decay     = eot_pad_decay
        self.per_prompt_theta  = per_prompt_theta
        self.theta_scale       = theta_scale

        self.delta_norm_subj = float(pos["subject"].get("delta_tan_norm", 1.0))
        self.delta_norm_eot  = float(pos.get("eot", {}).get("delta_tan_norm", 1.0))
        self.delta_norm_ds   = float(pos.get("downstream", {}).get(
                                     "delta_tan_norm", self.delta_norm_subj))

        if theta_mode == 'proportional' and self.delta_norm_subj > 1e-8:
            self._theta_eot = min(self.theta * self.delta_norm_eot /
                                  (self.eot_pad_decay * self.delta_norm_subj + 1e-12),
                                  self.theta)
            self._theta_ds  = min(self.theta * self.delta_norm_ds /
                                  (self.downstream_decay * self.delta_norm_subj + 1e-12),
                                  self.theta)
        else:
            self._theta_eot = self.theta
            self._theta_ds  = self.theta

        if theta_mode == 'proportional':
            print(f"      [SD15Editor] theta={self.theta:.4f}  "
                  f"theta_eot={self._theta_eot:.4f}  theta_ds={self._theta_ds:.4f}  "
                  f"(||d|| subj={self.delta_norm_subj:.3f} "
                  f"eot={self.delta_norm_eot:.3f})")

        self.mu_neg_s  = F.normalize(t(pos["subject"]["kent"]["mu"],  device), dim=-1)
        self.mu_pos_s  = F.normalize(t(pos["subject"]["h_pos_mean"],  device), dim=-1)
        self.dir_s     = F.normalize(t(pos["subject"]["edit_dir"],    device), dim=-1)

        self.mu_neg_e  = F.normalize(t(pos["eot"]["kent"]["mu"],      device), dim=-1)
        self.mu_pos_e  = F.normalize(t(pos["eot"]["h_pos_mean"],      device), dim=-1)
        self.dir_e     = F.normalize(t(pos["eot"]["edit_dir"],        device), dim=-1)

    def _is_cond(self, ids):
        cids = torch.tensor(self.concept_ids, device=ids.device)
        n = len(cids)
        for start in range(len(ids) - n + 1):
            if (ids[start:start+n] == cids).all():
                return True
        return False

    def __call__(self, module, inputs, output):
        # Step gating lives in the denoising loop of generate_sd15. This hook only
        # runs once, while encoding the edited prompt, so it always applies the full
        # edit; the loop decides per step which embedding to use.
        hidden = output.last_hidden_state.clone()

        for b in range(hidden.shape[0]):
            ids = inputs[0][b]
            if not self._is_cond(ids):
                continue
            h = hidden[b]

            # Subject
            subj_pos = find_subword_positions(ids.cpu(), self.concept_ids)

            _theta_b, _theta_eot, _theta_ds = \
                self.theta, self._theta_eot, self._theta_ds
            if self.per_prompt_theta and subj_pos:
                h_subj = F.normalize(h[subj_pos[0]], dim=-1)
                mu_n   = F.normalize(
                    torch.as_tensor(self.mu_neg_s, device=h.device,
                                    dtype=h.dtype), dim=-1)
                dot     = float(torch.clamp((h_subj * mu_n).sum(), -1.0, 1.0))
                _theta_b = self.theta_scale * float(np.arccos(dot))
                ratio_e  = self._theta_eot / (self.theta + 1e-12)
                ratio_d  = self._theta_ds  / (self.theta + 1e-12)
                _theta_eot = _theta_b * ratio_e
                _theta_ds  = _theta_b * ratio_d

            for pos in subj_pos:
                mag    = h[pos].norm()
                h_unit = F.normalize(h[pos], dim=-1)
                h[pos] = apply_edit(h_unit, self.mu_neg_s, self.mu_pos_s,
                                    self.dir_s, _theta_b, self.recon_mode) * mag

            eot_pos = None
            for p in range(len(ids)):
                if ids[p].item() == self.eos_id:
                    eot_pos = p; break

            if self.edit_eot and eot_pos is not None:
                mag    = h[eot_pos].norm()
                h_unit = F.normalize(h[eot_pos], dim=-1)
                h[eot_pos] = apply_edit(h_unit, self.mu_neg_e, self.mu_pos_e,
                                        self.dir_e, _theta_eot, self.recon_mode) * mag

            # Downstream (uses subject direction)
            if self.edit_downstream:
                subject_end = max(subj_pos)
                for pos in range(subject_end + 1, len(ids)):
                    tid = ids[pos].item()
                    if tid == self.pad_id or tid == self.eos_id:
                        break
                    mag    = h[pos].norm()
                    h_unit = F.normalize(h[pos], dim=-1)
                    h[pos] = apply_edit(h_unit, self.mu_neg_s, self.mu_pos_s,
                                        self.dir_s, _theta_ds, self.recon_mode) * mag

            # PAD (uses EOT direction)
            if self.edit_pad and eot_pos is not None:
                for pos in range(eot_pos + 1, hidden.shape[1]):
                    if ids[pos].item() != self.eos_id:
                        break
                    mag    = h[pos].norm()
                    h_unit = F.normalize(h[pos], dim=-1)
                    h[pos] = apply_edit(h_unit, self.mu_neg_e, self.mu_pos_e,
                                        self.dir_e, _theta_eot, self.recon_mode) * mag

            hidden[b] = h

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden,
            pooler_output=output.pooler_output,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


class SDXLEditor:
    """
    Edits SDXL's text conditioning.

    Registers a hook on each CLIP encoder (CLIP-L and CLIP-G, hidden_states[-2])
    and can also edit the pooled CLIP-G vector after encoding. The hooks fire
    during encode_prompt; generate_sdxl decides per step whether the edited or
    unedited conditioning is used.

    edit_clip_l / edit_clip_g turn each encoder on; edit_eot_* and edit_ds_*
    select regions per encoder; edit_pooled edits the pooled vector.
    """

    def __init__(self,
                 probe_l: dict,
                 probe_g: dict,
                 probe_pooled: dict,
                 theta: float,
                 theta_g: float = None,
                 concept_ids_l: list = None,
                 concept_ids_g: list = None,
                 edit_clip_l: bool = False, edit_clip_g: bool = False, edit_pooled: bool = False,
                 edit_eot: bool = False, edit_downstream: bool = False, edit_pad: bool = False,
                 recon_mode: str = 'geodesic', device: str = 'cuda:0',
                 edit_start_step: int = 0,
                 edit_end_step: int = None,
                 pad_id_l: int = 49407, eos_id_l: int = 49407,
                 pad_id_g: int = 0,    eos_id_g: int = 49407,
                 edit_eot_l: bool = None, edit_eot_g: bool = None,
                 edit_ds_l: bool = None,  edit_ds_g: bool = None,
                 theta_mode: str = 'flat',
                 downstream_decay: float = 1.0,
                 eot_pad_decay: float = 1.0,
                 per_prompt_theta: bool = False,
                 theta_scale: float = 0.5,
                 theta_pool_scale: float = 1.0,
                 theta_pool_abs: float = None):

        self.theta            = theta
        self.theta_g          = theta_g if theta_g is not None else theta
        self.theta_pool_scale = theta_pool_scale
        # Absolute pooled angle in radians; overrides theta_g *
        # theta_pool_scale. theta_pool_frac follows the slider (fraction of
        # theta_max), so theta = 0 is still the identity.
        self.theta_pool_abs   = theta_pool_abs
        self.theta_pool_frac  = 1.0
        self.edit_clip_l     = edit_clip_l
        self.edit_clip_g     = edit_clip_g
        self.edit_pooled     = edit_pooled
        self.edit_eot_l      = edit_eot_l if edit_eot_l is not None else edit_eot
        self.edit_eot_g      = edit_eot_g if edit_eot_g is not None else edit_eot
        self.edit_ds_l       = edit_ds_l  if edit_ds_l  is not None else edit_downstream
        self.edit_ds_g       = edit_ds_g  if edit_ds_g  is not None else edit_downstream
        self.edit_eot        = edit_eot
        self.edit_downstream = edit_downstream
        self.edit_pad        = edit_pad
        self.recon_mode      = recon_mode
        self.edit_start_step = edit_start_step
        self.edit_end_step   = edit_end_step
        self.current_step    = 0
        self.theta_mode      = theta_mode
        self.downstream_decay = downstream_decay
        self.eot_pad_decay    = eot_pad_decay
        self.per_prompt_theta = per_prompt_theta
        self.theta_scale      = theta_scale

        # CLIP-L anchors + delta norms for proportional theta
        self.concept_ids_l = concept_ids_l
        self.pad_id_l = pad_id_l; self.eos_id_l = eos_id_l
        if edit_clip_l and probe_l:
            self.mu_neg_l_s      = F.normalize(t(probe_l["subject"]["kent"]["mu"],  device), dim=-1)
            self.mu_pos_l_s      = F.normalize(t(probe_l["subject"]["h_pos_mean"],  device), dim=-1)
            self.dir_l_s         = F.normalize(t(probe_l["subject"]["edit_dir"],    device), dim=-1)
            self.mu_neg_l_e      = F.normalize(t(probe_l["eot"]["kent"]["mu"],      device), dim=-1)
            self.mu_pos_l_e      = F.normalize(t(probe_l["eot"]["h_pos_mean"],      device), dim=-1)
            self.dir_l_e         = F.normalize(t(probe_l["eot"]["edit_dir"],        device), dim=-1)
            self.delta_norm_l_subj = float(probe_l["subject"]["delta_tan_norm"])
            self.delta_norm_l_eot  = float(probe_l["eot"]["delta_tan_norm"])
            self.delta_norm_l_ds   = float(probe_l.get("downstream", {}).get("delta_tan_norm", 1.0))
        else:
            self.delta_norm_l_subj = self.delta_norm_l_eot = self.delta_norm_l_ds = 1.0

        # CLIP-G anchors + delta norms
        self.concept_ids_g = concept_ids_g
        self.pad_id_g = pad_id_g; self.eos_id_g = eos_id_g
        if edit_clip_g and probe_g:
            self.mu_neg_g_s      = F.normalize(t(probe_g["subject"]["kent"]["mu"],  device), dim=-1)
            self.mu_pos_g_s      = F.normalize(t(probe_g["subject"]["h_pos_mean"],  device), dim=-1)
            self.dir_g_s         = F.normalize(t(probe_g["subject"]["edit_dir"],    device), dim=-1)
            self.mu_neg_g_e      = F.normalize(t(probe_g["eot"]["kent"]["mu"],      device), dim=-1)
            self.mu_pos_g_e      = F.normalize(t(probe_g["eot"]["h_pos_mean"],      device), dim=-1)
            self.dir_g_e         = F.normalize(t(probe_g["eot"]["edit_dir"],        device), dim=-1)
            self.delta_norm_g_subj = float(probe_g["subject"]["delta_tan_norm"])
            self.delta_norm_g_eot  = float(probe_g["eot"]["delta_tan_norm"])
            self.delta_norm_g_ds   = float(probe_g.get("downstream", {}).get("delta_tan_norm", 1.0))
        else:
            self.delta_norm_g_subj = self.delta_norm_g_eot = self.delta_norm_g_ds = 1.0

        # Pooled anchors (CLIP-G text_embeds)
        if edit_pooled and probe_pooled:
            self.mu_neg_pool = F.normalize(t(probe_pooled["pooled"]["kent"]["mu"],      device), dim=-1)
            self.mu_pos_pool = F.normalize(t(probe_pooled["pooled"]["h_pos_mean"],      device), dim=-1)
            self.dir_pool    = F.normalize(t(probe_pooled["pooled"]["edit_dir"],        device), dim=-1)

    def _make_seq_hook(self, concept_ids, pad_id, eos_id,
                       mu_neg_s, mu_pos_s, dir_s,
                       mu_neg_e, mu_pos_e, dir_e,
                       edit_eot: bool = True,
                       edit_downstream: bool = False,
                       theta: float = None,
                       theta_mode: str = 'flat',
                       delta_norm_subj: float = 1.0,
                       delta_norm_eot:  float = 1.0,
                       delta_norm_ds:   float = 1.0,
                       downstream_decay: float = 1.0,
                       eot_pad_decay:    float = 1.0):
        """
        theta_mode:
          flat        - same theta for subject, EOT, downstream
          proportional - EOT and downstream scaled by their signal ratio:
            θ_eot = θ × ‖Δ_eot‖ / (eot_pad_decay × ‖Δ_subj‖)
            θ_ds  = θ × ‖Δ_ds‖  / (downstream_decay × ‖Δ_subj‖)
        """
        _theta = theta if theta is not None else self.theta

        if theta_mode == 'proportional' and delta_norm_subj > 1e-8:
            _theta_eot = min(_theta * delta_norm_eot /
                             (eot_pad_decay    * delta_norm_subj + 1e-12), _theta)
            _theta_ds  = min(_theta * delta_norm_ds  /
                             (downstream_decay * delta_norm_subj + 1e-12), _theta)
        else:
            _theta_eot = _theta
            _theta_ds  = _theta

        def hook(module, inputs, output):
            # Step gating is done by the UNet pre-hook in generate_sdxl. This
            # hook runs once during encode_prompt and always applies the full
            # edit.
            if output.hidden_states is None:
                return output

            hs = list(output.hidden_states)
            target = hs[-2].clone()

            for b in range(target.shape[0]):
                ids = inputs[0][b]
                subj_pos = find_subword_positions(ids.cpu(), concept_ids)
                if not subj_pos:
                    continue

                # Per-prompt theta: scale by arccos(h_subj · mu_neg_s)
                if self.per_prompt_theta:
                    h_unit_subj = F.normalize(target[b, subj_pos[0]], dim=-1)
                    dot = float((h_unit_subj * mu_neg_s).sum().clamp(-1+1e-7, 1-1e-7))
                    _theta_pp = self.theta_scale * float(torch.acos(torch.tensor(dot)))
                    _theta_eot_pp = _theta_pp if _theta_eot == _theta else \
                                    _theta_pp * (_theta_eot / (_theta + 1e-12))
                    _theta_ds_pp  = _theta_pp if _theta_ds  == _theta else \
                                    _theta_pp * (_theta_ds  / (_theta + 1e-12))
                else:
                    _theta_pp     = _theta
                    _theta_eot_pp = _theta_eot
                    _theta_ds_pp  = _theta_ds

                for pos in subj_pos:
                    mag    = target[b, pos].norm()
                    h_unit = F.normalize(target[b, pos], dim=-1)
                    target[b, pos] = apply_edit(h_unit, mu_neg_s, mu_pos_s, dir_s,
                                                _theta_pp, self.recon_mode) * mag


                eot_pos = None
                for p in range(target.shape[1]):
                    if ids[p].item() == eos_id:
                        eot_pos = p; break

                if edit_eot and eot_pos is not None:
                    mag    = target[b, eot_pos].norm()
                    h_unit = F.normalize(target[b, eot_pos], dim=-1)
                    target[b, eot_pos] = apply_edit(h_unit, mu_neg_e, mu_pos_e, dir_e,
                                                     _theta_eot_pp, self.recon_mode) * mag

                if edit_downstream:
                    for pos in range(max(subj_pos) + 1, target.shape[1]):
                        tid = ids[pos].item()
                        if tid == pad_id or tid == eos_id:
                            break
                        mag    = target[b, pos].norm()
                        h_unit = F.normalize(target[b, pos], dim=-1)
                        target[b, pos] = apply_edit(h_unit, mu_neg_s, mu_pos_s, dir_s,
                                                     _theta_ds_pp, self.recon_mode) * mag

                if self.edit_pad and eot_pos is not None:
                    for pos in range(eot_pos + 1, target.shape[1]):
                        if ids[pos].item() != eos_id:
                            break
                        mag    = target[b, pos].norm()
                        h_unit = F.normalize(target[b, pos], dim=-1)
                        target[b, pos] = apply_edit(h_unit, mu_neg_e, mu_pos_e, dir_e,
                                                     _theta_eot_pp, self.recon_mode) * mag

            hs[-2] = target
            output.hidden_states = tuple(hs)
            return output
        return hook

    def register_hooks(self, pipe):
        handles = []
        if self.edit_clip_l:
            h = pipe.text_encoder.register_forward_hook(
                self._make_seq_hook(
                    self.concept_ids_l, self.pad_id_l, self.eos_id_l,
                    self.mu_neg_l_s, self.mu_pos_l_s, self.dir_l_s,
                    self.mu_neg_l_e, self.mu_pos_l_e, self.dir_l_e,
                    edit_eot=self.edit_eot_l,
                    edit_downstream=self.edit_ds_l,
                    theta=self.theta,
                    theta_mode=self.theta_mode,
                    delta_norm_subj=self.delta_norm_l_subj,
                    delta_norm_eot=self.delta_norm_l_eot,
                    delta_norm_ds=self.delta_norm_l_ds,
                    downstream_decay=self.downstream_decay,
                    eot_pad_decay=self.eot_pad_decay,
                ))
            handles.append(h)
        if self.edit_clip_g:
            h = pipe.text_encoder_2.register_forward_hook(
                self._make_seq_hook(
                    self.concept_ids_g, self.pad_id_g, self.eos_id_g,
                    self.mu_neg_g_s, self.mu_pos_g_s, self.dir_g_s,
                    self.mu_neg_g_e, self.mu_pos_g_e, self.dir_g_e,
                    edit_eot=self.edit_eot_g,
                    edit_downstream=self.edit_ds_g,
                    theta=self.theta_g,
                    theta_mode=self.theta_mode,
                    delta_norm_subj=self.delta_norm_g_subj,
                    delta_norm_eot=self.delta_norm_g_eot,
                    delta_norm_ds=self.delta_norm_g_ds,
                    downstream_decay=self.downstream_decay,
                    eot_pad_decay=self.eot_pad_decay,
                ))
            handles.append(h)
        return handles

    def edit_pooled_embeds(self, pooled: torch.Tensor) -> torch.Tensor:
        """
        Edit pooled_prompt_embeds tensor directly.
        pooled shape: (B, D) or (1, D).
        Applied after pipeline encodes the prompt.
        """
        if not self.edit_pooled:
            return pooled
        out = pooled.clone()
        for b in range(out.shape[0]):
            mag    = out[b].norm()
            h_unit = F.normalize(out[b], dim=-1)

            if self.theta_pool_abs is not None:
                _th_pool = self.theta_pool_abs * self.theta_pool_frac
            else:
                _th_pool = self.theta_g * self.theta_pool_scale
            out[b] = apply_edit(h_unit, self.mu_neg_pool, self.mu_pos_pool,
                                 self.dir_pool, _th_pool,
                                 self.recon_mode) * mag
        return out


class ClipSeqEditor:
    """
    Hook for one CLIP sequence encoder in SD3 (hidden_states[-2]).

    SD3 concatenates the CLIP-L and CLIP-G sequences on the feature axis, pads
    them to 4096 and stacks them with T5 along the token axis, so these are
    editable sites separate from the pooled vectors. Same regions as the SDXL
    hook. theta can be changed between calls, so one editor serves a whole slider.

    CLIP-L pads with the EOS id and CLIP-G pads with 0, so the PAD loop accepts
    either.
    """
    def __init__(self, probe: dict, theta: float, concept_ids: list,
                 recon_mode: str, device: str,
                 edit_eot: bool = False, edit_downstream: bool = False,
                 edit_pad: bool = False, pad_frac: float = 1.0,
                 edit_upstream: bool = False,
                 theta_mode: str = 'flat',
                 downstream_decay: float = 1.0,
                 eot_pad_decay: float = 1.0,
                 pad_id: int = 49407, eos_id: int = 49407,
                 name: str = 'clip'):
        self.theta           = theta
        self.concept_ids     = concept_ids
        self.recon_mode      = recon_mode
        self.edit_eot        = edit_eot
        self.edit_downstream = edit_downstream
        self.edit_pad        = edit_pad
        # CLIP is causal, so tokens before the concept never see it and are
        # identical in the positive and negative prompts. Editing them is a
        # sanity check for the causal-contamination argument, not a way to make
        # the edit stronger. Uses the subject direction since there are no
        # upstream anchors.
        self.edit_upstream   = edit_upstream

        self.pad_frac        = float(pad_frac)
        self.theta_mode      = theta_mode
        self.downstream_decay = downstream_decay
        self.eot_pad_decay    = eot_pad_decay
        self.pad_id          = pad_id
        self.eos_id          = eos_id
        self.name            = name

        ok = probe is not None and "subject" in probe
        if not ok:
            self.dir_s = None
            return
        self.mu_neg_s = F.normalize(t(probe["subject"]["kent"]["mu"], device), dim=-1)
        self.mu_pos_s = F.normalize(t(probe["subject"]["h_pos_mean"], device), dim=-1)
        self.dir_s    = F.normalize(t(probe["subject"]["edit_dir"],   device), dim=-1)
        self.d_subj   = float(probe["subject"]["delta_tan_norm"])

        if "eot" in probe:
            self.mu_neg_e = F.normalize(t(probe["eot"]["kent"]["mu"], device), dim=-1)
            self.mu_pos_e = F.normalize(t(probe["eot"]["h_pos_mean"], device), dim=-1)
            self.dir_e    = F.normalize(t(probe["eot"]["edit_dir"],   device), dim=-1)
            self.d_eot    = float(probe["eot"]["delta_tan_norm"])
        else:
            self.mu_neg_e = self.mu_pos_e = self.dir_e = None
            self.d_eot    = self.d_subj
        self._ds_measured = "downstream" in probe
        self.d_ds = float(probe.get("downstream", {}).get("delta_tan_norm", self.d_subj))
        if not self._ds_measured:
            print(f"      [{name}] no downstream tokens in the probe, so downstream "
                  f"gets the full theta. Raise --downstream_decay to weaken it.")

    def _thetas(self):
        """
        Theta for the subject, EOT/PAD and downstream regions.

            proportional: theta_region = theta * ||d_region|| / (decay * ||d_subj||),
                          capped at theta
            flat:         theta_region = theta / decay

        If the probe found no downstream tokens (the pool prompts usually end with the
        noun), ||d_ds|| falls back to ||d_subj|| and downstream gets the full theta
        unless --downstream_decay is raised.
        """
        th = self.theta
        if self.theta_mode == 'proportional' and self.d_subj > 1e-8:
            th_eot = min(th * self.d_eot /
                         (self.eot_pad_decay * self.d_subj + 1e-12), th)
            th_ds  = min(th * self.d_ds /
                         (self.downstream_decay * self.d_subj + 1e-12), th)
        else:
            th_eot = th / max(self.eot_pad_decay, 1e-12)
            th_ds  = th / max(self.downstream_decay, 1e-12)
        return th, th_eot, th_ds

    def __call__(self, module, inputs, output):
        if self.dir_s is None:
            return output
        if getattr(output, 'hidden_states', None) is None:
            return output

        th, th_eot, th_ds = self._thetas()
        hs     = list(output.hidden_states)
        target = hs[-2].clone()
        ids_b  = inputs[0]

        for b in range(target.shape[0]):
            ids      = ids_b[b]
            subj_pos = find_subword_positions(ids.cpu(), self.concept_ids)
            if not subj_pos:
                continue   # unconditional / negative pass

            if self.edit_upstream:
                for pos in range(0, min(subj_pos)):
                    if ids[pos].item() in (self.pad_id, self.eos_id):
                        continue
                    mag    = target[b, pos].norm()
                    h_unit = F.normalize(target[b, pos], dim=-1)
                    target[b, pos] = apply_edit(h_unit, self.mu_neg_s,
                                                self.mu_pos_s, self.dir_s,
                                                th_ds, self.recon_mode) * mag

            for pos in subj_pos:
                mag    = target[b, pos].norm()
                h_unit = F.normalize(target[b, pos], dim=-1)
                target[b, pos] = apply_edit(h_unit, self.mu_neg_s, self.mu_pos_s,
                                            self.dir_s, th, self.recon_mode) * mag

            eot_pos = None
            for p in range(target.shape[1]):
                if ids[p].item() == self.eos_id:
                    eot_pos = p; break

            if self.edit_eot and eot_pos is not None and self.dir_e is not None:
                mag    = target[b, eot_pos].norm()
                h_unit = F.normalize(target[b, eot_pos], dim=-1)
                target[b, eot_pos] = apply_edit(h_unit, self.mu_neg_e, self.mu_pos_e,
                                                self.dir_e, th_eot,
                                                self.recon_mode) * mag

            if self.edit_downstream:
                for pos in range(max(subj_pos) + 1, target.shape[1]):
                    tid = ids[pos].item()
                    if tid == self.pad_id or tid == self.eos_id:
                        break
                    mag    = target[b, pos].norm()
                    h_unit = F.normalize(target[b, pos], dim=-1)
                    target[b, pos] = apply_edit(h_unit, self.mu_neg_s, self.mu_pos_s,
                                                self.dir_s, th_ds,
                                                self.recon_mode) * mag

            if self.edit_pad and eot_pos is not None and self.dir_e is not None:
                n_pad      = max(0, target.shape[1] - (eot_pos + 1))
                n_pad_edit = int(round(n_pad * self.pad_frac))
                for pos in range(eot_pos + 1, eot_pos + 1 + n_pad_edit):
                    if pos >= target.shape[1]:
                        break
                    if ids[pos].item() not in (self.eos_id, self.pad_id):
                        break
                    mag    = target[b, pos].norm()
                    h_unit = F.normalize(target[b, pos], dim=-1)
                    target[b, pos] = apply_edit(h_unit, self.mu_neg_e, self.mu_pos_e,
                                                self.dir_e, th_eot,
                                                self.recon_mode) * mag

        hs[-2] = target
        output.hidden_states = tuple(hs)
        return output


class PooledOnlyEditor:
    """
    Editor for encoders that only produce pooled outputs (CLIP-L/G in SD3.5, Flux CLIP-L).
    Edits the pooled vector directly - no hook needed, applied post-encode.
    """
    def __init__(self, probe_pooled: dict, theta: float,
                 recon_mode: str, device: str):
        self.theta      = theta
        self.recon_mode = recon_mode
        if probe_pooled and "pooled" in probe_pooled:
            self.mu_neg = F.normalize(t(probe_pooled["pooled"]["kent"]["mu"],      device), dim=-1)
            self.mu_pos = F.normalize(t(probe_pooled["pooled"]["h_pos_mean"],      device), dim=-1)
            self.dir    = F.normalize(t(probe_pooled["pooled"]["edit_dir"],        device), dim=-1)
        else:
            self.mu_neg = self.mu_pos = self.dir = None

    def edit(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.dir is None:
            return pooled
        out = pooled.clone()
        for b in range(out.shape[0]):
            mag    = out[b].norm()
            h_unit = F.normalize(out[b], dim=-1)
            out[b] = apply_edit(h_unit, self.mu_neg, self.mu_pos,
                                 self.dir, self.theta, self.recon_mode) * mag
        return out


class T5Editor:
    """
    Hook for the T5 encoder (SD3, Flux).

    t5_edit_mode:
        subject_only  edit the subject token, plus any regions switched on with
                      edit_upstream / edit_downstream / edit_eos
        all_tokens    edit every real token with the same theta
        proportional  edit every real token, theta scaled by
                      sep[pos] / sep[subject] (needs sep_per_pos from
                      t5_position_diagnostics)

    all_tokens is the strongest but also rotates scene words like "photo".
    """
    def __init__(self, probe_t5: dict, theta: float, concept_ids: list,
                 recon_mode: str, device: str,
                 edit_start_step: int = 0,
                 edit_end_step: int = None,
                 pad_id: int = 0, eos_id: int = 1,
                 t5_edit_mode: str = 'subject_only',
                 sep_per_pos: dict = None,
                 edit_upstream: bool = False,
                 edit_downstream: bool = False,
                 edit_eos: bool = False):
        """
        sep_per_pos: dict mapping token position -> angular separation in degrees.
                     Required for mode C (proportional). From t5_position_diagnostics.
        """
        self.concept_ids   = concept_ids
        self.theta         = theta
        self.recon_mode    = recon_mode
        self.edit_start_step = edit_start_step
        # None = no upper limit. Only consumed where the caller
        # implements a per-step window; see generate_sd35 / generate_flux.
        self.edit_end_step   = edit_end_step
        self.current_step  = 0
        self.pad_id        = pad_id
        self.eos_id        = eos_id
        self.t5_edit_mode  = t5_edit_mode
        self.sep_per_pos   = sep_per_pos or {}   # {pos: sep_deg}

        self.edit_upstream   = edit_upstream
        self.edit_downstream = edit_downstream
        self.edit_eos        = edit_eos

        if probe_t5 and "subject" in probe_t5:
            self.mu_neg = F.normalize(t(probe_t5["subject"]["kent"]["mu"],      device), dim=-1)
            self.mu_pos = F.normalize(t(probe_t5["subject"]["h_pos_mean"],      device), dim=-1)
            self.dir    = F.normalize(t(probe_t5["subject"]["edit_dir"],        device), dim=-1)
        else:
            self.mu_neg = self.mu_pos = self.dir = None

    def _get_theta(self, pos: int, subj_sep: float) -> float:
        """Per-position theta for proportional mode."""
        if self.t5_edit_mode != 'proportional' or subj_sep < 1e-6:
            return self.theta
        pos_sep = self.sep_per_pos.get(pos, 0.0)
        return self.theta * pos_sep / subj_sep

    def __call__(self, module, inputs, output):
        # T5 encodes once before denoising - no step gating needed here
        if self.dir is None:
            return output

        if hasattr(output, 'last_hidden_state'):
            hidden = output.last_hidden_state.clone()
            is_tuple = False
        else:
            hidden = output[0].clone()
            is_tuple = True

        input_ids = inputs[0]
        for b in range(hidden.shape[0]):
            ids = input_ids[b].cpu()
            subj_pos = find_subword_positions(ids, self.concept_ids)
            if not subj_pos:
                continue   # unconditional pass

            # Subject sep for proportional scaling
            subj_sep = self.sep_per_pos.get(subj_pos[0], 1.0) \
                       if self.t5_edit_mode == 'proportional' else 1.0

            if self.t5_edit_mode == 'subject_only':

                edit_positions = list(subj_pos)

                if self.edit_upstream:
                    edit_positions += [p for p in range(0, min(subj_pos))
                                       if ids[p].item() not in (self.pad_id,
                                                                self.eos_id)]
                if self.edit_downstream:
                    for p in range(max(subj_pos) + 1, hidden.shape[1]):
                        if p >= len(ids): break
                        tid = ids[p].item()
                        if tid == self.pad_id or tid == self.eos_id:
                            break
                        edit_positions.append(p)
                if self.edit_eos:
                    for p in range(len(ids)):
                        if ids[p].item() == self.eos_id:
                            edit_positions.append(p); break

                for pos in sorted(set(edit_positions)):
                    mag    = hidden[b, pos].norm()
                    h_unit = F.normalize(hidden[b, pos], dim=-1)
                    hidden[b, pos] = apply_edit(h_unit, self.mu_neg, self.mu_pos,
                                                self.dir, self.theta,
                                                self.recon_mode) * mag
            else:

                for pos in range(hidden.shape[1]):
                    tid = ids[pos].item() if pos < len(ids) else self.pad_id
                    if tid == self.pad_id or tid == self.eos_id:
                        break
                    theta_pos = self._get_theta(pos, subj_sep)
                    if abs(theta_pos) < 1e-8:
                        continue
                    mag    = hidden[b, pos].norm()
                    h_unit = F.normalize(hidden[b, pos], dim=-1)
                    hidden[b, pos] = apply_edit(h_unit, self.mu_neg, self.mu_pos,
                                                self.dir, theta_pos,
                                                self.recon_mode) * mag

        if is_tuple:
            return (hidden,) + output[1:]
        output.last_hidden_state = hidden
        return output


# Generation functions

def _match_cfg(uncond: torch.Tensor, cond: torch.Tensor, ref_batch: int) -> torch.Tensor:
    """
    Build a replacement tensor whose batch dim matches what the denoiser is
    already being handed. Pipelines stack [uncond, cond] when CFG is active and
    pass cond alone when it is not, so a pre-hook cannot assume either shape.
    """
    if ref_batch == uncond.shape[0] + cond.shape[0]:
        return torch.cat([uncond, cond], dim=0)
    return cond


@torch.no_grad()
@torch.no_grad()
def generate_sd15(pipe, prompt: str, editor: SD15Editor,
                  device: str, seed: int, n_steps: int,
                  guidance_scale: float, img_size: int,
                  edit_start_step: int):
    """
    Generate one SD1.5 image with the edit switched on at edit_start_step.

    With edit_start_step = 0 the hook stays on for the whole pipeline call.
    Otherwise we encode the prompt twice (with and without the hook) and run our
    own denoising loop, picking the edited or unedited embedding at each step.
    """
    from PIL import Image as PILImage
    generator = torch.Generator(device=device).manual_seed(seed)

    if editor is None:
        return pipe(prompt, num_inference_steps=n_steps,
                    guidance_scale=guidance_scale, generator=generator,
                    height=img_size, width=img_size).images[0]

    if edit_start_step == 0:
        handle = pipe.text_encoder.register_forward_hook(editor)
        try:
            img = pipe(prompt, num_inference_steps=n_steps,
                       guidance_scale=guidance_scale, generator=generator,
                       height=img_size, width=img_size).images[0]
        finally:
            handle.remove()
        return img

    # edit_start_step > 0: manual denoising loop
    def _encode(text):
        tok = pipe.tokenizer(
            text, padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).to(device)
        return pipe.text_encoder(tok.input_ids).last_hidden_state  # (1, 77, 768)

    # Unedited
    uncond    = _encode("")
    cond_orig = _encode(prompt)
    embeds_unedited = torch.cat([uncond, cond_orig], dim=0)   # (2, 77, 768)

    # Edited - hook fires once here
    handle = pipe.text_encoder.register_forward_hook(editor)
    try:
        cond_edited = _encode(prompt)
    finally:
        handle.remove()
    embeds_edited = torch.cat([uncond, cond_edited], dim=0)   # (2, 77, 768)

    edit_end = editor.edit_end_step   # None = no upper limit

    # Manual denoising loop - exact step index, no heuristics
    pipe.scheduler.set_timesteps(n_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    latents = torch.randn(
        (1, pipe.unet.config.in_channels,
         pipe.unet.config.sample_size,
         pipe.unet.config.sample_size),
        generator=generator, device=device,
        dtype=embeds_unedited.dtype,
    ) * pipe.scheduler.init_noise_sigma

    eu = embeds_unedited.to(device)
    ee = embeds_edited.to(device)

    for i, t in enumerate(timesteps):
        in_window = (i >= edit_start_step and (edit_end is None or i <= edit_end))
        embeds = ee if in_window else eu

        latent_input = torch.cat([latents] * 2)
        latent_input = pipe.scheduler.scale_model_input(latent_input, t)

        noise_pred = pipe.unet(
            latent_input, t, encoder_hidden_states=embeds,
        ).sample

        noise_uncond, noise_cond = noise_pred.chunk(2)
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

    latents = latents / pipe.vae.config.scaling_factor
    image   = pipe.vae.decode(latents).sample
    image   = (image / 2 + 0.5).clamp(0, 1)
    image   = image.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
    image   = (image * 255).round().astype('uint8')
    return PILImage.fromarray(image)


@torch.no_grad()
def generate_sdxl(pipe, prompt: str, editor,
                  device: str, seed: int, n_steps: int,
                  guidance_scale: float, img_size: int,
                  edit_start_step: int):
    """
    Generate one SDXL image with the edit switched on at edit_start_step.

    The prompt is encoded twice, without and with the editor's hooks. A UNet
    pre-hook counts denoising steps and swaps in the edited sequence (and pooled
    vector, if edited) from edit_start_step to edit_end_step.
    """
    generator = torch.Generator(device=device).manual_seed(seed)

    if editor is None:
        return pipe(
            prompt, num_inference_steps=n_steps,
            guidance_scale=guidance_scale, generator=generator,
            height=img_size, width=img_size,
        ).images[0]

    # Encode unedited
    (pe_u, neg_pe_u, pool_u, neg_pool_u) = pipe.encode_prompt(
        prompt=prompt, prompt_2=None, device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=guidance_scale > 1,
        negative_prompt=None,
    )

    # Encode edited (hooks fire here, always full strength)
    handles = editor.register_hooks(pipe)
    try:
        (pe_e, neg_pe_e, pool_e, neg_pool_e) = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=guidance_scale > 1,
            negative_prompt=None,
        )
    finally:
        for h in handles: h.remove()

    if editor.edit_pooled and hasattr(editor, 'dir_pool'):
        pool_e = editor.edit_pooled_embeds(pool_e)

    # Build CFG-stacked embeds
    do_cfg     = guidance_scale > 1
    unet_dtype = next(pipe.unet.parameters()).dtype

    if do_cfg:
        hs_unedited   = torch.cat([neg_pe_u, pe_u], dim=0).to(device=device, dtype=unet_dtype)
        hs_edited     = torch.cat([neg_pe_e, pe_e], dim=0).to(device=device, dtype=unet_dtype)
        pool_un_stack = torch.cat([neg_pool_u, pool_u], dim=0).to(device=device, dtype=unet_dtype)
        pool_ed_stack = torch.cat([neg_pool_e, pool_e], dim=0).to(device=device, dtype=unet_dtype)
    else:
        hs_unedited   = pe_u.to(device=device, dtype=unet_dtype)
        hs_edited     = pe_e.to(device=device, dtype=unet_dtype)
        pool_un_stack = pool_u.to(device=device, dtype=unet_dtype)
        pool_ed_stack = pool_e.to(device=device, dtype=unet_dtype)

    use_edited_pool = editor.edit_pooled and hasattr(editor, 'dir_pool')
    edit_end        = editor.edit_end_step

    if edit_start_step == 0 and edit_end is None:
        # No step gating - pass edited embeds directly, let pipeline run normally
        return pipe(
            prompt_embeds=pe_e.to(device),
            negative_prompt_embeds=neg_pe_e.to(device),
            pooled_prompt_embeds=(pool_e if use_edited_pool else pool_u).to(device),
            negative_pooled_prompt_embeds=(neg_pool_e if use_edited_pool else neg_pool_u).to(device),
            num_inference_steps=n_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            height=img_size, width=img_size,
        ).images[0]

    # UNet pre-hook counter for step gating
    # UNet fires once per denoising step (CFG batches uncond+cond into one call)
    # -> counter gives exact step index, same as manual loop index i
    counter = [0]

    def unet_hook(module, args, kwargs):
        step = counter[0]; counter[0] += 1
        in_window = (step >= edit_start_step and
                     (edit_end is None or step <= edit_end))
        hs   = hs_edited   if in_window else hs_unedited
        pool = pool_ed_stack if (in_window and use_edited_pool) else pool_un_stack

        if 'encoder_hidden_states' in kwargs and kwargs['encoder_hidden_states'] is not None:
            kwargs['encoder_hidden_states'] = hs
        elif len(args) >= 3:
            args = (args[0], args[1], hs) + args[3:]

        if 'added_cond_kwargs' in kwargs and kwargs['added_cond_kwargs'] is not None:
            kwargs['added_cond_kwargs']['text_embeds'] = pool
        return args, kwargs

    unet_handle = pipe.unet.register_forward_pre_hook(unet_hook, with_kwargs=True)
    try:
        img = pipe(
            prompt_embeds=pe_u.to(device),
            negative_prompt_embeds=neg_pe_u.to(device),
            pooled_prompt_embeds=pool_u.to(device),
            negative_pooled_prompt_embeds=neg_pool_u.to(device),
            num_inference_steps=n_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            height=img_size, width=img_size,
        ).images[0]
    finally:
        unet_handle.remove()
    return img


def _encode_sd35_attr(pipe, prompt: str,
                      t5_editor, clip_l_editor, clip_g_editor,
                      edit_t5: bool, edit_clip_l_pool: bool, edit_clip_g_pool: bool,
                      device: str, guidance_scale: float,
                      max_sequence_length: int = 256,
                      cl_seq_editor=None, cg_seq_editor=None,
                      edit_clip_l_seq: bool = False,
                      edit_clip_g_seq: bool = False):
    """
    Encode an SD3 prompt, optionally with the T5 / CLIP sequence hooks and pooled
    edits. Hooks are added and removed inside this call, so with every edit off
    the result is the plain encoding.

    pooled_projections is [CLIP-L pooled (768) | CLIP-G pooled (1280)], 2048 wide.
    """
    handles = []
    if edit_t5 and t5_editor is not None:
        handles.append(pipe.text_encoder_3.register_forward_hook(t5_editor))
    if edit_clip_l_seq and cl_seq_editor is not None:
        handles.append(pipe.text_encoder.register_forward_hook(cl_seq_editor))
    if edit_clip_g_seq and cg_seq_editor is not None:
        handles.append(pipe.text_encoder_2.register_forward_hook(cg_seq_editor))
    try:
        pe, neg_pe, pool, neg_pool = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None,
            device=device, num_images_per_prompt=1,
            do_classifier_free_guidance=guidance_scale > 1,
            negative_prompt=None,
            max_sequence_length=max_sequence_length)
    finally:
        for h in handles: h.remove()

    if edit_clip_l_pool or edit_clip_g_pool:
        d_total = pool.shape[-1]
        d_l = (clip_l_editor.mu_neg.shape[0]
               if (clip_l_editor is not None and clip_l_editor.dir is not None)
               else 768)
        if d_total - d_l <= 0:
            raise ValueError(
                f"pooled width {d_total} minus CLIP-L width {d_l} is non-positive. "
                "Check that the pooled anchors came from the right encoder.")
        pool_l = pool[:, :d_l]
        pool_g = pool[:, d_l:]
        if edit_clip_l_pool and clip_l_editor is not None:
            pool_l = clip_l_editor.edit(pool_l)
        if edit_clip_g_pool and clip_g_editor is not None:
            pool_g = clip_g_editor.edit(pool_g)
        pool = torch.cat([pool_l, pool_g], dim=-1)
        assert pool.shape[-1] == d_total, (pool.shape, d_total)

    return pe, neg_pe, pool, neg_pool


@torch.no_grad()
def generate_sd35(pipe, prompt: str,
                  clip_l_editor: PooledOnlyEditor,
                  clip_g_editor: PooledOnlyEditor,
                  t5_editor: T5Editor,
                  device: str, seed: int, n_steps: int,
                  guidance_scale: float, img_size: int,
                  edit_clip_l_pool: bool, edit_clip_g_pool: bool, edit_t5: bool,
                  edit_start_step: int,
                  edit_end_step: int = None,
                  max_sequence_length: int = 256,
                  cl_seq_editor=None, cg_seq_editor=None,
                  edit_clip_l_seq: bool = False,
                  edit_clip_g_seq: bool = False):
    """
    Generate one SD3 image with the edit switched on at edit_start_step.

    All edits happen inside encode_prompt, before sampling starts, so we encode
    twice (clean and edited) and let a transformer pre-hook choose per step:

        steps [0, edit_start_step)             unedited
        steps [edit_start_step, edit_end_step] edited
        after edit_end_step                    unedited

    encoder_hidden_states and pooled_projections are swapped together.
    """
    generator = torch.Generator(device=device).manual_seed(seed)

    no_edit = not (edit_t5 or edit_clip_l_pool or edit_clip_g_pool
                   or edit_clip_l_seq or edit_clip_g_seq)
    if no_edit:
        return pipe(prompt, num_inference_steps=n_steps,
                    guidance_scale=guidance_scale, generator=generator,
                    height=img_size, width=img_size,
                    max_sequence_length=max_sequence_length).images[0]

    # Encode edited
    pe_e, neg_pe_e, pool_e, neg_pool_e = _encode_sd35_attr(
        pipe, prompt, t5_editor, clip_l_editor, clip_g_editor,
        edit_t5, edit_clip_l_pool, edit_clip_g_pool,
        device, guidance_scale, max_sequence_length,
        cl_seq_editor, cg_seq_editor, edit_clip_l_seq, edit_clip_g_seq)

    # No gating requested -> hand the edited tensors straight to the pipeline.
    if edit_start_step == 0 and edit_end_step is None:
        return pipe(prompt_embeds=pe_e, negative_prompt_embeds=neg_pe_e,
                    pooled_prompt_embeds=pool_e,
                    negative_pooled_prompt_embeds=neg_pool_e,
                    num_inference_steps=n_steps, guidance_scale=guidance_scale,
                    generator=generator, height=img_size, width=img_size).images[0]

    # Encode unedited baseline (no hooks, no pooled edit)
    pe_u, neg_pe_u, pool_u, neg_pool_u = _encode_sd35_attr(
        pipe, prompt, None, None, None, False, False, False,
        device, guidance_scale, max_sequence_length,
        None, None, False, False)

    dt     = next(pipe.transformer.parameters()).dtype
    hs_neg = neg_pe_u.to(device=device, dtype=dt)
    hs_u   = pe_u.to(device=device, dtype=dt)
    hs_e   = pe_e.to(device=device, dtype=dt)
    pl_neg = neg_pool_u.to(device=device, dtype=dt)
    pl_u   = pool_u.to(device=device, dtype=dt)
    pl_e   = pool_e.to(device=device, dtype=dt)

    counter = [0]

    def transformer_hook(module, args, kwargs):
        step = counter[0]; counter[0] += 1
        in_window = (step >= edit_start_step and
                     (edit_end_step is None or step <= edit_end_step))
        cur = kwargs.get('encoder_hidden_states')
        if cur is not None:
            kwargs['encoder_hidden_states'] = _match_cfg(
                hs_neg, hs_e if in_window else hs_u, cur.shape[0])
        curp = kwargs.get('pooled_projections')
        if curp is not None:
            kwargs['pooled_projections'] = _match_cfg(
                pl_neg, pl_e if in_window else pl_u, curp.shape[0])
        return args, kwargs

    handle = pipe.transformer.register_forward_pre_hook(
        transformer_hook, with_kwargs=True)
    try:
        img = pipe(prompt_embeds=pe_u, negative_prompt_embeds=neg_pe_u,
                   pooled_prompt_embeds=pool_u,
                   negative_pooled_prompt_embeds=neg_pool_u,
                   num_inference_steps=n_steps, guidance_scale=guidance_scale,
                   generator=generator, height=img_size, width=img_size).images[0]
    finally:
        handle.remove()
    return img


def _encode_flux_attr(pipe, prompt: str, t5_editor, clip_l_editor,
                      edit_t5: bool, edit_clip_l_pool: bool,
                      device: str, max_sequence_length: int = 256):
    """
    Encode a Flux prompt. Returns (prompt_embeds, pooled_embeds, text_ids).
      prompt_embeds = T5 sequence (1, max_sequence_length, 4096)
      pooled_embeds = CLIP-L pooler_output (1, 768)

    max_sequence_length is forwarded so the sequence length here always matches
    the length the T5 probe positions were computed at.
    """
    handles = []
    if edit_t5 and t5_editor is not None:
        handles.append(pipe.text_encoder_2.register_forward_hook(t5_editor))
    try:
        pe, pool, text_ids = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length)
    finally:
        for h in handles: h.remove()

    if edit_clip_l_pool and clip_l_editor is not None:
        pool = clip_l_editor.edit(pool)
    return pe, pool, text_ids


@torch.no_grad()
def generate_flux(pipe, prompt: str,
                  clip_l_editor: PooledOnlyEditor,
                  t5_editor: T5Editor,
                  device: str, seed: int, n_steps: int,
                  guidance_scale: float, img_size: int,
                  edit_clip_l_pool: bool, edit_t5: bool,
                  edit_start_step: int,
                  edit_end_step: int = None,
                  max_sequence_length: int = 256):
    """
    Generate one Flux image with the edit switched on at edit_start_step.

    Same scheme as generate_sd35. Flux keeps T5 (encoder_hidden_states) and
    CLIP-L pooled (pooled_projections) in separate tensors and never runs a CFG
    batch, so the transformer always sees batch size 1.
    """
    generator = torch.Generator(device=device).manual_seed(seed)

    no_edit = not (edit_t5 or edit_clip_l_pool)
    if no_edit:
        return pipe(prompt, num_inference_steps=n_steps,
                    guidance_scale=guidance_scale, generator=generator,
                    height=img_size, width=img_size,
                    max_sequence_length=max_sequence_length).images[0]

    pe_e, pool_e, _ = _encode_flux_attr(
        pipe, prompt, t5_editor, clip_l_editor,
        edit_t5, edit_clip_l_pool, device, max_sequence_length)

    if edit_start_step == 0 and edit_end_step is None:
        return pipe(prompt_embeds=pe_e, pooled_prompt_embeds=pool_e,
                    num_inference_steps=n_steps, guidance_scale=guidance_scale,
                    generator=generator, height=img_size, width=img_size).images[0]

    pe_u, pool_u, _ = _encode_flux_attr(
        pipe, prompt, None, None, False, False, device, max_sequence_length)

    dt   = next(pipe.transformer.parameters()).dtype
    hs_u = pe_u.to(device=device, dtype=dt)
    hs_e = pe_e.to(device=device, dtype=dt)
    pl_u = pool_u.to(device=device, dtype=dt)
    pl_e = pool_e.to(device=device, dtype=dt)

    counter = [0]

    def transformer_hook(module, args, kwargs):
        step = counter[0]; counter[0] += 1
        in_window = (step >= edit_start_step and
                     (edit_end_step is None or step <= edit_end_step))
        if kwargs.get('encoder_hidden_states') is not None:
            kwargs['encoder_hidden_states'] = hs_e if in_window else hs_u
        if kwargs.get('pooled_projections') is not None:
            kwargs['pooled_projections'] = pl_e if in_window else pl_u
        return args, kwargs

    handle = pipe.transformer.register_forward_pre_hook(
        transformer_hook, with_kwargs=True)
    try:
        img = pipe(prompt_embeds=pe_u, pooled_prompt_embeds=pool_u,
                   num_inference_steps=n_steps, guidance_scale=guidance_scale,
                   generator=generator, height=img_size, width=img_size).images[0]
    finally:
        handle.remove()
    return img


# Slider grid

def auto_theta_max(h_pos_mean, mu, theta_scale=0.5):
    cos_val    = float(np.clip(np.dot(h_pos_mean, mu), -1, 1))
    theta_full = float(np.arccos(cos_val))
    return theta_scale * theta_full


def generate_slider(generate_fn, gen_prompts, thetas,
                    pos_adj, neg_adj, concept, model_name,
                    ablation_label, output_dir, tag,
                    save_pairs: bool = False, pairs_attr_name: str = None):
    """
    generate_fn(prompt, theta) -> PIL image

    save_pairs: if True, save centre column as orig_p{i}.png and
                rightmost column as edit_p{i}.png under
                output_dir/{pairs_attr_name or pos_adj}/
                for external evaluation
    """
    n_cols  = len(thetas)
    centre  = n_cols // 2
    grid    = []

    for pi, prompt in enumerate(gen_prompts):
        row = []
        print(f"  [{model_name}] Prompt [{pi+1}/{len(gen_prompts)}]: '{prompt}'")
        for ti, theta_val in enumerate(thetas):
            img = generate_fn(prompt, theta_val)
            row.append(img)
            print(f"    θ={theta_val:+.3f} done", flush=True)
        grid.append(row)

    # Save eval pairs
    if save_pairs:
        attr_key  = pairs_attr_name or pos_adj
        pairs_dir = Path(output_dir) / attr_key
        pairs_dir.mkdir(parents=True, exist_ok=True)
        for pi, row in enumerate(grid):
            orig = row[centre]           # theta=0 centre column
            edit = row[-1]               # rightmost = max positive theta
            orig.save(pairs_dir / f"orig_p{pi}.png")
            edit.save(pairs_dir / f"edit_p{pi}.png")
        print(f"  Pairs saved to: {pairs_dir}  ({len(grid)} pairs)")

    iw, ih   = grid[0][0].width, grid[0][0].height
    pad_px   = 4; label_h = 28
    fig = plt.figure(
        figsize=((n_cols*iw + (n_cols-1)*pad_px)/100,
                 (len(grid)*ih + (len(grid)-1)*pad_px + label_h)/100), dpi=100)
    gs = plt.GridSpec(len(grid)+1, n_cols,
                      height_ratios=[label_h/ih]+[1]*len(grid),
                      hspace=pad_px/ih, wspace=pad_px/iw)
    for ci, t_val in enumerate(thetas):
        ax = fig.add_subplot(gs[0, ci]); ax.axis("off")
        if ci == centre:
            lbl, col = "original", "#2c3e50"
        elif t_val < 0:
            lbl, col = f"less {pos_adj}\nθ={t_val:+.2f}", "#e74c3c"
        else:
            lbl, col = f"more {pos_adj}\nθ={t_val:+.2f}", "#2ecc71"
        ax.text(0.5, 0.5, lbl, ha="center", va="center",
                fontsize=max(5, 7-n_cols//3), color=col, transform=ax.transAxes)
    for ri, row in enumerate(grid):
        for ci, img_i in enumerate(row):
            ax = fig.add_subplot(gs[ri+1, ci])
            ax.imshow(img_i); ax.axis("off")
            if ci == 0:
                short = gen_prompts[ri][:40] + ("..." if len(gen_prompts[ri])>40 else "")
                ax.set_ylabel(short, fontsize=6, rotation=0, labelpad=60,
                              ha="right", va="center")
    fig.suptitle(f"'{concept}': {pos_adj} vs {neg_adj}  [{model_name}|{tag}|{ablation_label}]",
                 fontsize=9, fontweight="bold", y=1.01)

    out_path = Path(output_dir) / \
               f"{concept}_{pos_adj}_vs_{neg_adj}_{model_name}_{tag}_{ablation_label}.png"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# Main

def parse_args():
    p = argparse.ArgumentParser(description="Multi-model attribute control")

    # Model selection
    p.add_argument("--model",      type=str, required=True,
                   choices=["sd15", "sdxl", "sd35",
                            "flux", "flux_schnell", "flux_dev"],
                   help="'flux' is an alias for 'flux_schnell'. schnell and dev "
                        "need different step counts and guidance, so they are "
                        "separate choices rather than one branch.")
    p.add_argument("--sd15_path",  type=str, default=None)
    p.add_argument("--sdxl_path",  type=str, default=None)
    p.add_argument("--sd35_path",  type=str, default=None)
    p.add_argument("--flux_path",  type=str, default=None,
                   help="Checkpoint for whichever Flux variant --model selects.")

    # Attribute
    p.add_argument("--concept",       type=str, required=True)
    p.add_argument("--attribute",     type=str, default=None,
                   help=f"Named attribute: {list(ATTRIBUTE_REGISTRY.keys())}")
    p.add_argument("--pos_adjective", type=str, default=None)
    p.add_argument("--neg_adjective", type=str, default=None)
    p.add_argument("--pool_style",    type=str, default="attr_control",
                   choices=["l1", "attr_control"])
    p.add_argument("--n_prompts",     type=int, default=50)
    p.add_argument("--no_ethnicity_pool", action="store_true",
                   help='Drop the ethnicity terms from the prompt pool. They cancel at the subject token but can leak into the downstream direction as skin-tone drift. Also makes the pool 11x smaller.')

    # Generation
    p.add_argument("--generate",      action="store_true")
    p.add_argument("--gen_prompts",   type=str, nargs="+", default=None)
    p.add_argument("--theta_max",     type=float, default=None)
    p.add_argument("--theta_scale",   type=float, default=0.5,
                   help="Theta scale for CLIP-L (and CLIP-G if --theta_scale_g not set)")
    p.add_argument("--theta_pool_abs", type=float, default=None,
                   help='SDXL: pooled rotation in radians, overriding theta_g * theta_pool_scale. Still scales with the slider, so theta=0 stays the identity.')
    p.add_argument("--theta_pool_scale", type=float, default=1.0,
                   help='Multiplier on theta for pooled sites only (SDXL CLIP-G pooled, SD3 pooled, Flux CLIP-L pooled). A pooled vector has no other tokens to fall back on, so a sequence-sized rotation can wreck the image; 0.2-0.3 is a reasonable start.')
    p.add_argument("--theta_scale_g", type=float, default=None,
                   help="Separate theta scale for CLIP-G sequence encoder. "
                        "If not set, uses --theta_scale. "
                        "Use a smaller value (e.g. 0.2) to reduce CLIP-G drift.")
    p.add_argument("--n_slider_steps",type=int, default=7)
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--n_inf_steps",   type=int, default=None,
                   help="Default depends on --model: 30 for SD1.5/SDXL, "
                        "28 for SD3 and flux_dev, 4 for flux_schnell.")
    p.add_argument("--guidance_scale",type=float, default=None,
                   help="Default depends on --model: 7.5 for SD1.5/SDXL/SD3, "
                        "0.0 for flux_schnell, 3.5 for flux_dev.")
    p.add_argument("--img_size",      type=int, default=None,
                   help="Default depends on --model: 512 for SD1.5, "
                        "1024 for SDXL/SD3/Flux.")
    p.add_argument("--t5_max_length", type=int, default=None,
                   help="T5 sequence length, forwarded to encode_prompt so the "
                        "hook's token positions match generation. Defaults to "
                        "256 for SD3 and flux_schnell, 512 for flux_dev.")
    p.add_argument("--recon_mode",    type=str, default="geodesic",
                   choices=["replacement", "geodesic"])
    p.add_argument("--theta_mode",    type=str, default="flat",
                   choices=["flat", "proportional"],
                   help="flat: same theta for all positions. "
                        "proportional: EOT/downstream theta scaled by ‖Δ‖ ratio.")
    p.add_argument("--downstream_decay", type=float, default=1.0,
                   help="Denominator scale for downstream proportional theta.")
    p.add_argument("--eot_pad_decay",    type=float, default=1.0,
                   help="Denominator scale for EOT/PAD proportional theta.")
    p.add_argument("--per_prompt_theta", action="store_true",
                   help="Compute theta per generation prompt from subject embedding "
                        "distance to mu_neg: θ = theta_scale × arccos(h_subj · μ_neg).")
    # Step gating
    p.add_argument("--edit_start_step", type=int, default=0)
    p.add_argument("--edit_start_frac", type=float, default=None,
                   help='Start of the edit as a fraction of the trajectory. Overrides --edit_start_step and carries across models with different step counts.')
    p.add_argument("--edit_end_frac",   type=float, default=None,
                   help="End of the gating window as a fraction. Overrides "
                        "--edit_end_step.")
    p.add_argument("--edit_end_step",   type=int, default=None,
                   help="Stop editing after this step (inclusive). None = no upper limit.")

    # SD1.5 ablation flags (also used as global defaults for SDXL)
    p.add_argument("--edit_eot",        action="store_true",
                   help="Edit EOT token (both encoders for SDXL, single for SD1.5)")
    p.add_argument("--edit_downstream", action="store_true",
                   help="Edit downstream tokens (both encoders for SDXL)")
    p.add_argument("--edit_pad",        action="store_true")
    p.add_argument("--pad_frac",        type=float, default=1.0,
                   help='Fraction of the PAD tokens to edit, starting right after EOT (CLIP sequences only, with --edit_pad). On SD1.5 the first 25%% gives almost the full effect.')

    # SDXL per-encoder overrides - take priority over --edit_eot / --edit_downstream
    p.add_argument("--edit_eot_l",  action="store_true",
                   help="SDXL: edit EOT in CLIP-L only")
    p.add_argument("--edit_eot_g",  action="store_true",
                   help="SDXL: edit EOT in CLIP-G only")
    p.add_argument("--edit_ds_l",   action="store_true",
                   help="SDXL: edit downstream in CLIP-L only")
    p.add_argument("--edit_ds_g",   action="store_true",
                   help="SDXL: edit downstream in CLIP-G only")

    # SDXL ablation flags
    p.add_argument("--edit_clip_l",  action="store_true",
                   help="SDXL: edit CLIP-L encoder")
    p.add_argument("--edit_clip_g",  action="store_true",
                   help="SDXL: edit CLIP-G encoder")
    p.add_argument("--edit_pooled",  action="store_true",
                   help="SDXL: edit pooled embedding")
    p.add_argument("--sdxl_ablation", action="store_true",
                   help="SDXL: run all 3 ablation combos "
                        "(L only, G only, both, both+pooled)")

    # SD3.5/Flux ablation flags
    p.add_argument("--edit_clip_l_pool", action="store_true",
                   help="SD3.5/Flux: edit CLIP-L pooled embedding")
    p.add_argument("--edit_clip_g_pool", action="store_true",
                   help="SD3.5: edit CLIP-G pooled embedding")
    p.add_argument("--edit_clip_l_seq",   action="store_true",
                   help='SD3: edit the CLIP-L sequence (hidden_states[-2]), which SD3 feeds to the transformer alongside T5.')
    p.add_argument("--edit_clip_g_seq",   action="store_true",
                   help="SD3.5: edit CLIP-G SEQUENCE (hidden_states[-2], 77x1280).")

    p.add_argument("--edit_eot_l_seq", action="store_true",
                   help="SD3.5: edit EOT in the CLIP-L sequence only.")
    p.add_argument("--edit_eot_g_seq", action="store_true",
                   help="SD3.5: edit EOT in the CLIP-G sequence only. CLIP-G's "
                        "EOT out-separates its subject token on every attribute "
                        "measured, so this is usually the site you want.")
    p.add_argument("--edit_ds_l_seq",  action="store_true",
                   help="SD3.5: edit downstream in the CLIP-L sequence only.")
    p.add_argument("--edit_ds_g_seq",  action="store_true",
                   help="SD3.5: edit downstream in the CLIP-G sequence only.")
    p.add_argument("--edit_upstream",   action="store_true",
                   help='Edit CLIP tokens before the concept. CLIP is causal, so these carry no attribute signal; this is a control, not a way to strengthen the edit. For T5 use --t5_edit_upstream.')
    p.add_argument("--edit_up_l_seq",  action="store_true",
                   help="SD3.5: edit upstream in the CLIP-L sequence only.")
    p.add_argument("--edit_up_g_seq",  action="store_true",
                   help="SD3.5: edit upstream in the CLIP-G sequence only.")
    p.add_argument("--edit_t5",          action="store_true",
                   help="SD3.5/Flux: edit T5-XXL subject token")

    p.add_argument("--t5_edit_upstream",   action="store_true",
                   help="T5: also edit tokens BEFORE the concept. T5 is "
                        "bidirectional so these are genuinely contaminated.")
    p.add_argument("--t5_edit_downstream", action="store_true",
                   help="T5: also edit real tokens after the concept, up to EOS.")
    p.add_argument("--t5_edit_eos",        action="store_true",
                   help="T5: also edit the EOS token.")
    p.add_argument("--t5_diagnostics",   action="store_true",
                   help="SD3.5/Flux: print per-position angular separation for T5")
    p.add_argument("--t5_edit_mode",     type=str, default="subject_only",
                   choices=["subject_only", "all_tokens", "proportional"],
                   help='subject_only: concept token only. all_tokens: every real token with the same theta. proportional: every real token, theta scaled by its separation.')

    # Output
    p.add_argument("--output_dir",  type=str, default="./outputs/heart_a")
    p.add_argument("--save_pairs",  action="store_true",
                   help="Save orig/edit pairs for evaluation. "
                        "Saves centre column as orig_p{i}.png and rightmost "
                        "column as edit_p{i}.png under output_dir/{attribute}/")
    p.add_argument("--device",      type=str, default="cuda:0")
    return p.parse_args()


MODEL_FAMILY = {
    "sd15": "sd15", "sdxl": "sdxl", "sd35": "sd35",
    "flux": "flux", "flux_schnell": "flux", "flux_dev": "flux",
}

# Applied only when the user does not pass an explicit value.
DEFAULT_STEPS    = {"sd15": 30, "sdxl": 30, "sd35": 28,
                    "flux": 4, "flux_schnell": 4, "flux_dev": 28}
DEFAULT_GUIDANCE = {"sd15": 7.5, "sdxl": 7.5, "sd35": 7.5,
                    "flux": 0.0, "flux_schnell": 0.0, "flux_dev": 3.5}
DEFAULT_IMGSIZE  = {"sd15": 512, "sdxl": 1024, "sd35": 1024,
                    "flux": 1024, "flux_schnell": 1024, "flux_dev": 1024}
DEFAULT_T5MAX    = {"sd35": 256, "flux": 256, "flux_schnell": 256,
                    "flux_dev": 512}


def resolve_args(args):
    """
    Fill model-dependent defaults, resolve gating fractions, and fail loudly on
    a missing checkpoint. Everything here is a no-op when the user passes an
    explicit value, so existing command lines keep their meaning.
    """
    args.family = MODEL_FAMILY[args.model]
    args.flux_variant = (("dev" if args.model == "flux_dev" else "schnell")
                         if args.family == "flux" else None)

    if args.n_inf_steps is None:
        args.n_inf_steps = DEFAULT_STEPS[args.model]
        print(f"  [defaults] n_inf_steps    -> {args.n_inf_steps}")
    if args.guidance_scale is None:
        args.guidance_scale = DEFAULT_GUIDANCE[args.model]
        print(f"  [defaults] guidance_scale -> {args.guidance_scale}")
    if args.img_size is None:
        args.img_size = DEFAULT_IMGSIZE[args.model]
        print(f"  [defaults] img_size       -> {args.img_size}")
    if args.t5_max_length is None:
        args.t5_max_length = DEFAULT_T5MAX.get(args.model, 256)

    if args.family == "flux":
        if args.flux_variant == "schnell" and args.guidance_scale != 0.0:
            print(f"  [warn] flux_schnell is timestep-distilled and expects "
                  f"guidance_scale=0.0, got {args.guidance_scale}.")
        if args.flux_variant == "dev" and args.guidance_scale <= 1.0:
            print(f"  [warn] flux_dev expects embedded guidance around 3.5, "
                  f"got {args.guidance_scale}.")

    # Gating window: fractions win over raw step indices.
    if args.edit_start_frac is not None:
        args.edit_start_step = int(round(args.edit_start_frac * args.n_inf_steps))
        print(f"  [defaults] edit_start_frac {args.edit_start_frac} -> "
              f"step {args.edit_start_step}/{args.n_inf_steps}")
    if args.edit_end_frac is not None:
        args.edit_end_step = int(round(args.edit_end_frac * args.n_inf_steps))
        print(f"  [defaults] edit_end_frac   {args.edit_end_frac} -> "
              f"step {args.edit_end_step}/{args.n_inf_steps}")

    # The geodesic edit moves h along a great circle toward d. At theta = pi/2 the
    # token is fully replaced by d; beyond that cos(theta) < 0 and the token's own
    # content gets subtracted, which looks like the attribute strengthening and
    # then reversing at the ends of the slider.
    _theta_ceiling = math.pi / 2
    if args.theta_max is not None and abs(args.theta_max) > _theta_ceiling:
        print(f"  [warn] --theta_max {args.theta_max} exceeds pi/2 = "
              f"{_theta_ceiling:.3f}. Beyond pi/2 the edit passes the target "
              f"direction and begins negating the original embedding "
              f"(cos(theta) < 0); expect the slider ends to reverse.")

    if getattr(args, "pad_frac", 1.0) != 1.0 and not getattr(args, "edit_pad", False):
        print("  [warn] --pad_frac has no effect without --edit_pad.")
    _t5_regions = (getattr(args, "t5_edit_upstream", False)
                   or getattr(args, "t5_edit_downstream", False)
                   or getattr(args, "t5_edit_eos", False))
    if _t5_regions and getattr(args, "t5_edit_mode", "") != "subject_only":
        print(f"  [warn] --t5_edit_upstream/_downstream/_eos only extend "
              f"--t5_edit_mode subject_only; under '{args.t5_edit_mode}' every "
              f"position is already edited and these flags are ignored.")
    if _t5_regions and not getattr(args, "edit_t5", False):
        print("  [warn] T5 region flags set without --edit_t5.")

    _pool_on = (getattr(args, "edit_clip_l_pool", False)
                or getattr(args, "edit_clip_g_pool", False)
                or getattr(args, "edit_pooled", False))
    if _pool_on and args.theta_pool_scale == 1.0 and args.theta_pool_abs is None:
        print("  [warn] pooled editing at full theta can collapse the image. "
              "Try --theta_pool_scale 0.25.")

    if args.edit_start_step >= args.n_inf_steps:
        print(f"  [warn] edit_start_step {args.edit_start_step} >= n_inf_steps "
              f"{args.n_inf_steps}; the edit will never fire.")
    if args.edit_end_step is not None:
        if args.edit_end_step > args.n_inf_steps:
            print(f"  [warn] edit_end_step {args.edit_end_step} clamped to "
                  f"{args.n_inf_steps}.")
            args.edit_end_step = args.n_inf_steps
        if args.edit_end_step <= args.edit_start_step:
            print(f"  [warn] edit window [{args.edit_start_step}, "
                  f"{args.edit_end_step}) is empty.")


    INERT = {
        "sd15": [],
        "sdxl": [],

        "sd35": [("per_prompt_theta", "not wired for SD3 editors")],
        "flux": [("edit_eot", "Flux has no CLIP sequence; use --t5_edit_mode"),
                 ("edit_downstream", "Flux has no CLIP sequence; use --t5_edit_mode"),
                 ("edit_pad", "Flux has no CLIP sequence"),
                 ("theta_mode", "not wired for pooled/T5 editors"),
                 ("per_prompt_theta", "not wired for pooled/T5 editors")],
    }
    if args.family == "sd35":
        if args.edit_eot_l_seq and not args.edit_clip_l_seq:
            print("  [warn] --edit_eot_l_seq needs --edit_clip_l_seq.")
        if args.edit_eot_g_seq and not args.edit_clip_g_seq:
            print("  [warn] --edit_eot_g_seq needs --edit_clip_g_seq.")
        if args.edit_ds_l_seq and not args.edit_clip_l_seq:
            print("  [warn] --edit_ds_l_seq needs --edit_clip_l_seq.")
        if args.edit_ds_g_seq and not args.edit_clip_g_seq:
            print("  [warn] --edit_ds_g_seq needs --edit_clip_g_seq.")

    if args.family == "sd35" and not (args.edit_clip_l_seq or args.edit_clip_g_seq):
        for flag in ("edit_eot", "edit_downstream", "edit_pad"):
            if getattr(args, flag, False):
                print(f"  [warn] --{flag} only affects SD3's CLIP sequence hooks; "
                      f"add --edit_clip_l_seq and/or --edit_clip_g_seq.")
        if args.theta_mode != "flat":
            print("  [warn] --theta_mode only affects SD3's CLIP sequence hooks; "
                  "add --edit_clip_l_seq and/or --edit_clip_g_seq.")

    for flag, why in INERT.get(args.family, []):
        val = getattr(args, flag, None)
        on = val if isinstance(val, bool) else (val not in (None, "flat"))
        if on:
            print(f"  [warn] --{flag} has no effect on {args.model}: {why}")

    path_attr = {"sd15": "sd15_path", "sdxl": "sdxl_path",
                 "sd35": "sd35_path", "flux": "flux_path"}[args.family]
    path = getattr(args, path_attr)
    if path is None:
        raise SystemExit(f"--{path_attr} is required for --model {args.model}")
    if not os.path.isdir(path):
        raise SystemExit(f"--{path_attr} does not exist: {path}")
    args.model_path = path
    return args


def resolve_adjectives(args):
    concept_attr = None
    if args.attribute:
        entry = ATTRIBUTE_REGISTRY[args.attribute]
        if args.pos_adjective is None: args.pos_adjective = entry["pos_adjective"]
        if args.neg_adjective is None: args.neg_adjective = entry["neg_adjective"]
        concept_attr = args.attribute
        if args.pool_style == "l1": args.pool_style = "attr_control"
    if not args.pos_adjective or not args.neg_adjective:
        raise ValueError("Provide --attribute or both --pos_adjective and --neg_adjective")
    return concept_attr


def get_pool_prompts(args, concept_attr):
    if args.pool_style == "attr_control" and concept_attr:
        pos_p, neg_p, _, _ = build_pool_from_attribute(
            concept_attr, args.concept,
            use_ethnicity=not args.no_ethnicity_pool)
    else:
        pos_p, neg_p = build_l1_pool(args.concept, args.pos_adjective,
                                     args.neg_adjective, args.n_prompts)
    return pos_p, neg_p


def main():
    args         = resolve_args(parse_args())
    concept_attr = resolve_adjectives(args)
    pos_adj      = args.pos_adjective
    neg_adj      = args.neg_adjective

    # Map attribute -> eval dir key for --save_pairs
    _PAIRS_ATTR_MAP = {
        "age": "age", "age_rich": "age",
        "smile": "smile", "smile_rich": "smile",
        "curly_hair_rich": "hair", "hair_length": "hair", "hair_color": "hair",
        "weight": "chubby", "weight_rich": "chubby",
    }
    _pairs_attr_name = _PAIRS_ATTR_MAP.get(concept_attr or "", pos_adj)
    device       = args.device

    print(f"\n=== HEART-A attribute control ===")
    print(f"  Model      : {args.model}")
    print(f"  Concept    : {args.concept}")
    print(f"  Attribute  : {pos_adj} vs {neg_adj}")
    print(f"  Pool style : {args.pool_style} ({concept_attr or 'generic'})")
    print(f"  Recon mode : {args.recon_mode}")

    pos_prompts, neg_prompts = get_pool_prompts(args, concept_attr)
    print(f"  Pool size  : {len(pos_prompts)} pairs"
          f"{'  (no ethnicity cross)' if args.no_ethnicity_pool else ''}")

    if args.gen_prompts is None:
        args.gen_prompts = [
            f"a photo of a {args.concept}",
            f"a {args.concept} in the park",
            f"a portrait of a {args.concept}",
        ]

    n_cols  = args.n_slider_steps if args.n_slider_steps % 2 == 1 \
              else args.n_slider_steps + 1
    centre  = n_cols // 2

    # Model-specific pipeline

    if args.family == "sd15":
        from diffusers import StableDiffusionPipeline

        path = args.model_path
        print(f"\n  Loading SD1.5 from {path} ...")
        pipe = StableDiffusionPipeline.from_pretrained(
            path, torch_dtype=torch.float32, local_files_only=True,
            safety_checker=None).to(device)
        pipe.text_encoder.eval()

        concept_ids = pipe.tokenizer.encode(args.concept, add_special_tokens=False)
        extra_nouns = ["man", "woman", "person"]
        search_ids  = list(concept_ids)
        for noun in extra_nouns:
            for tid in pipe.tokenizer.encode(noun, add_special_tokens=False):
                if tid not in search_ids: search_ids.append(tid)

        print(f"  Probing CLIP-L ...")
        probe_enc = EncoderProbe(
            pipe.tokenizer, pipe.text_encoder, device,
            is_pooled=False, hidden_states_layer=0,
        )
        probe_result = probe_encoder(probe_enc, pos_prompts, neg_prompts, search_ids)

        # Auto theta from subject probe
        mu_subj = probe_result["subject"]["kent"]["mu"]
        if args.theta_max is None:
            theta_base = auto_theta_max(probe_result["subject"]["h_pos_mean"],
                                        mu_subj, args.theta_scale)
            print(f"  theta_max = {theta_base:.4f} rad (auto)")
        else:
            theta_base = args.theta_max

        thetas = np.linspace(-theta_base, theta_base, n_cols)

        ablation_label = f"start{args.edit_start_step}_{args.recon_mode}"
        if args.edit_eot:        ablation_label += "_eot"
        if args.edit_downstream: ablation_label += "_ds"
        if args.edit_pad:        ablation_label += "_pad"

        def gen_fn_sd15(prompt, theta_val):
            if abs(theta_val) < 1e-6:
                return generate_sd15(pipe, prompt, None, device, args.seed,
                                     args.n_inf_steps, args.guidance_scale,
                                     args.img_size, 0)
            editor = SD15Editor(
                probe_result, theta_val, concept_ids,
                edit_eot=args.edit_eot,
                edit_downstream=args.edit_downstream,
                edit_pad=args.edit_pad,
                recon_mode=args.recon_mode,
                device=device,
                edit_start_step=args.edit_start_step,
                edit_end_step=args.edit_end_step,
                pad_id=pipe.tokenizer.pad_token_id,
                eos_id=pipe.tokenizer.eos_token_id,
                theta_mode=args.theta_mode,
                downstream_decay=args.downstream_decay,
                eot_pad_decay=args.eot_pad_decay,
                per_prompt_theta=args.per_prompt_theta,
                theta_scale=args.theta_scale,
            )
            return generate_sd15(pipe, prompt, editor, device, args.seed,
                                  args.n_inf_steps, args.guidance_scale,
                                  args.img_size, args.edit_start_step)

        if args.generate:
            generate_slider(gen_fn_sd15, args.gen_prompts, thetas,
                            pos_adj, neg_adj, args.concept, "SD15",
                            ablation_label, args.output_dir, args.pool_style,
                            save_pairs=args.save_pairs, pairs_attr_name=_pairs_attr_name)

    elif args.family == "sdxl":
        from diffusers import StableDiffusionXLPipeline

        path = args.model_path
        print(f"\n  Loading SDXL from {path} ...")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            path, torch_dtype=torch.float16, local_files_only=True).to(device)
        pipe.text_encoder.eval()
        pipe.text_encoder_2.eval()

        # Concept ids for each tokenizer
        concept_ids_l = pipe.tokenizer.encode(args.concept, add_special_tokens=False)
        concept_ids_g = pipe.tokenizer_2.encode(args.concept, add_special_tokens=False)
        extra_nouns   = ["man", "woman", "person"]
        search_ids_l  = list(concept_ids_l)
        search_ids_g  = list(concept_ids_g)
        for noun in extra_nouns:
            for tid in pipe.tokenizer.encode(noun, add_special_tokens=False):
                if tid not in search_ids_l: search_ids_l.append(tid)
            for tid in pipe.tokenizer_2.encode(noun, add_special_tokens=False):
                if tid not in search_ids_g: search_ids_g.append(tid)

        # Probe CLIP-L (hidden_states[-2], shape 768) SDXL encode_prompt uses
        # hidden_states[-2] from CLIP-L - not last_hidden_state
        print(f"  Probing CLIP-L (hidden_states[-2]) ...")
        probe_l_enc = EncoderProbe(
            pipe.tokenizer, pipe.text_encoder, device,
            is_pooled=False, hidden_states_layer=-2,
        )
        probe_l = probe_encoder(probe_l_enc, pos_prompts, neg_prompts, search_ids_l)

        # Probe CLIP-G sequence (hidden_states[-2], shape 1280) SDXL
        # encode_prompt uses hidden_states[-2] from CLIP-G for sequence
        # embeddings
        print(f"  Probing CLIP-G sequence (hidden_states[-2]) ...")
        probe_g_enc = EncoderProbe(
            pipe.tokenizer_2, pipe.text_encoder_2, device,
            is_pooled=False, hidden_states_layer=-2,
        )
        probe_g = probe_encoder(probe_g_enc, pos_prompts, neg_prompts, search_ids_g)

        # Probe CLIP-G pooled (text_embeds = pooler_output, shape 1280) SDXL
        # pooled_prompt_embeds = CLIP-G text_embeds only. CLIP-L has no pooled
        # output used by SDXL. text_encoder_2 is CLIPTextModelWithProjection ->
        # output[0] is text_embeds (pooled)
        print(f"  Probing CLIP-G pooled (text_embeds, 1280-dim) ...")
        probe_pool_enc = EncoderProbe(
            pipe.tokenizer_2, pipe.text_encoder_2, device,
            is_pooled=True, use_pooler_output=False,  # text_embeds = output[0] when ndim==2
        )
        probe_pooled = probe_encoder(probe_pool_enc, pos_prompts, neg_prompts, search_ids_g)

        mu_subj_l = probe_l["subject"]["kent"]["mu"]
        mu_subj_g = probe_g["subject"]["kent"]["mu"]

        # CLIP-L theta - primary slider control
        theta_base = auto_theta_max(probe_l["subject"]["h_pos_mean"],
                                    mu_subj_l, args.theta_scale) \
                     if args.theta_max is None else args.theta_max

        # CLIP-G theta - separate scale to tame G's stronger signal
        theta_scale_g = args.theta_scale_g if args.theta_scale_g is not None \
                        else args.theta_scale
        theta_base_g  = auto_theta_max(probe_g["subject"]["h_pos_mean"],
                                       mu_subj_g, theta_scale_g)

        thetas = np.linspace(-theta_base, theta_base, n_cols)
        print(f"  theta_max L = {theta_base:.4f} rad  (scale={args.theta_scale})")
        print(f"  theta_max G = {theta_base_g:.4f} rad  (scale={theta_scale_g})")

        # SDXL ablation combinations
        if args.sdxl_ablation:
            sdxl_combos = [
                ("L_only",      True,  False, False),
                ("G_only",      False, True,  False),
                ("L_and_G",     True,  True,  False),
                ("L_G_pooled",  True,  True,  True),
            ]
        else:
            # Build tag from actual flags so filenames are unique per run
            enc_tag = ""
            if args.edit_clip_l:  enc_tag += "L"
            if args.edit_clip_g:  enc_tag += "G"
            if args.edit_pooled:  enc_tag += "pool"
            if not enc_tag:       enc_tag  = "none"
            sdxl_combos = [
                (enc_tag, args.edit_clip_l, args.edit_clip_g, args.edit_pooled)
            ]

        for combo_tag, ecl, ecg, epool in sdxl_combos:
            ablation_label = f"steps{args.n_inf_steps}_start{args.edit_start_step}_{args.recon_mode}_{combo_tag}"
            # Add tg suffix if CLIP-G uses a different theta scale
            if args.theta_scale_g is not None:
                ablation_label += f"_tg{args.theta_scale_g}"
            # EOT label
            if args.edit_eot_l or args.edit_eot_g:
                if args.edit_eot_l: ablation_label += "_eotL"
                if args.edit_eot_g: ablation_label += "_eotG"
            elif args.edit_eot:
                ablation_label += "_eot"
            # DS label
            if args.edit_ds_l or args.edit_ds_g:
                if args.edit_ds_l: ablation_label += "_dsL"
                if args.edit_ds_g: ablation_label += "_dsG"
            elif args.edit_downstream:
                ablation_label += "_ds"

            def gen_fn_sdxl(prompt, theta_val, _ecl=ecl, _ecg=ecg, _epool=epool,
                             _theta_base=theta_base, _theta_base_g=theta_base_g):
                if abs(theta_val) < 1e-6:
                    return pipe(prompt, num_inference_steps=args.n_inf_steps,
                                guidance_scale=args.guidance_scale,
                                generator=torch.Generator(device).manual_seed(args.seed),
                                height=args.img_size, width=args.img_size).images[0]
                # Scale theta_val (which is in CLIP-L units) to CLIP-G units
                # by preserving the fractional position in [-1, 1]
                frac       = theta_val / _theta_base if abs(_theta_base) > 1e-8 else 0.0
                theta_g_val = frac * _theta_base_g

                eot_l = args.edit_eot_l if (args.edit_eot_l or args.edit_eot_g) \
                        else args.edit_eot
                eot_g = args.edit_eot_g if (args.edit_eot_l or args.edit_eot_g) \
                        else args.edit_eot
                ds_l  = args.edit_ds_l  if (args.edit_ds_l  or args.edit_ds_g)  \
                        else args.edit_downstream
                ds_g  = args.edit_ds_g  if (args.edit_ds_l  or args.edit_ds_g)  \
                        else args.edit_downstream

                editor = SDXLEditor(
                    probe_l, probe_g, probe_pooled,
                    theta=theta_val,
                    theta_g=theta_g_val,
                    concept_ids_l=concept_ids_l,
                    concept_ids_g=concept_ids_g,
                    edit_clip_l=_ecl, edit_clip_g=_ecg, edit_pooled=_epool,
                    edit_eot=args.edit_eot,
                    edit_downstream=args.edit_downstream,
                    edit_pad=args.edit_pad,
                    edit_eot_l=eot_l, edit_eot_g=eot_g,
                    edit_ds_l=ds_l,   edit_ds_g=ds_g,
                    recon_mode=args.recon_mode, device=device,
                    edit_start_step=args.edit_start_step,
                    edit_end_step=args.edit_end_step,
                    pad_id_l=pipe.tokenizer.pad_token_id,
                    eos_id_l=pipe.tokenizer.eos_token_id,
                    pad_id_g=pipe.tokenizer_2.pad_token_id or 0,
                    eos_id_g=pipe.tokenizer_2.eos_token_id,
                    theta_mode=args.theta_mode,
                    downstream_decay=args.downstream_decay,
                    eot_pad_decay=args.eot_pad_decay,
                    per_prompt_theta=args.per_prompt_theta,
                    theta_scale=args.theta_scale,
                    theta_pool_scale=args.theta_pool_scale,
                    theta_pool_abs=args.theta_pool_abs,
                )
                if args.theta_pool_abs is not None and args.theta_max:
                    editor.theta_pool_frac = float(theta_val) / float(args.theta_max)
                return generate_sdxl(pipe, prompt, editor, device, args.seed,
                                      args.n_inf_steps, args.guidance_scale,
                                      args.img_size, args.edit_start_step)

            if args.generate:
                generate_slider(gen_fn_sdxl, args.gen_prompts, thetas,
                                pos_adj, neg_adj, args.concept, "SDXL",
                                ablation_label, args.output_dir, args.pool_style,
                                save_pairs=args.save_pairs, pairs_attr_name=_pairs_attr_name)

    elif args.family == "sd35":
        from diffusers import StableDiffusion3Pipeline

        path = args.model_path
        print(f"\n  Loading SD3.5 from {path} ...")
        pipe = StableDiffusion3Pipeline.from_pretrained(
            path, torch_dtype=torch.float16, local_files_only=True).to(device)

        concept_ids_t5 = pipe.tokenizer_3.encode(args.concept, add_special_tokens=False)
        extra_nouns    = ["man", "woman", "person"]
        search_ids_t5  = list(concept_ids_t5)
        for noun in extra_nouns:
            for tid in pipe.tokenizer_3.encode(noun, add_special_tokens=False):
                if tid not in search_ids_t5: search_ids_t5.append(tid)

        # Subject-token search ids for the two CLIP tokenizers. The pool varies
        # the noun (man/woman/person) while --concept is a single string, so the
        # search list has to cover all three.
        concept_ids_clip_l = pipe.tokenizer.encode(args.concept, add_special_tokens=False)
        concept_ids_clip_g = pipe.tokenizer_2.encode(args.concept, add_special_tokens=False)
        search_ids_clip_l  = list(concept_ids_clip_l)
        search_ids_clip_g  = list(concept_ids_clip_g)
        for noun in extra_nouns:
            for tid in pipe.tokenizer.encode(noun, add_special_tokens=False):
                if tid not in search_ids_clip_l: search_ids_clip_l.append(tid)
            for tid in pipe.tokenizer_2.encode(noun, add_special_tokens=False):
                if tid not in search_ids_clip_g: search_ids_clip_g.append(tid)

        # CLIP-L pooled
        print("  Probing CLIP-L pooled ...")
        enc_l = EncoderProbe(pipe.tokenizer, pipe.text_encoder, device,
                             is_pooled=True, use_pooler_output=False)
        p_cl = probe_encoder(enc_l, pos_prompts, neg_prompts,
                             pipe.tokenizer.encode(args.concept, add_special_tokens=False))

        # CLIP-G pooled
        print("  Probing CLIP-G pooled ...")
        enc_g = EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, device,
                             is_pooled=True, use_pooler_output=False)
        p_cg = probe_encoder(enc_g, pos_prompts, neg_prompts,
                             pipe.tokenizer_2.encode(args.concept, add_special_tokens=False))

        # CLIP-L sequence (hidden_states[-2], 768) - SD3 reads this layer,
        # same as SDXL. Distinct site from CLIP-L pooled.
        p_cl_seq = None
        if args.edit_clip_l_seq:
            print("  Probing CLIP-L sequence (hidden_states[-2]) ...")
            enc_l_seq = EncoderProbe(pipe.tokenizer, pipe.text_encoder, device,
                                     is_pooled=False, hidden_states_layer=-2)
            p_cl_seq = probe_encoder(enc_l_seq, pos_prompts, neg_prompts,
                                     search_ids_clip_l)

        # CLIP-G sequence (hidden_states[-2], 1280).
        p_cg_seq = None
        if args.edit_clip_g_seq:
            print("  Probing CLIP-G sequence (hidden_states[-2]) ...")
            enc_g_seq = EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, device,
                                     is_pooled=False, hidden_states_layer=-2)
            p_cg_seq = probe_encoder(enc_g_seq, pos_prompts, neg_prompts,
                                     search_ids_clip_g)

        # T5 sequence
        print("  Probing T5-XXL ...")
        enc_t5 = EncoderProbe(pipe.tokenizer_3, pipe.text_encoder_3, device,
                              is_pooled=False, hidden_states_layer=0,
                              use_pooler_output=False)
        p_t5 = probe_encoder(enc_t5, pos_prompts, neg_prompts,
                              search_ids_t5, max_length=args.t5_max_length)

        # Per-position T5 diagnostics - always run when edit_mode is proportional
        sep_per_pos = {}
        if args.t5_diagnostics or args.t5_edit_mode == 'proportional':
            diag_results = t5_position_diagnostics(
                probe      = enc_t5,
                pos_prompts= pos_prompts,
                neg_prompts= neg_prompts,
                concept_ids= search_ids_t5,
                max_length = args.t5_max_length,
                n_samples  = 20,
            )
            # Build sep_per_pos dict: {token_pos: sep_deg}
            sep_per_pos = {pos: sep for pos, _, sep, _, _, _ in diag_results}

        theta_base = auto_theta_max(
            p_cl["pooled"]["h_pos_mean"], p_cl["pooled"]["kent"]["mu"],
            args.theta_scale) if args.theta_max is None else args.theta_max
        thetas = np.linspace(-theta_base, theta_base, n_cols)

        ablation_label = (f"steps{args.n_inf_steps}_start{args.edit_start_step}"
                          f"_{args.recon_mode}_ts{args.theta_scale}")
        if args.edit_clip_l_seq:  ablation_label += "_Lseq"
        if args.edit_clip_g_seq:  ablation_label += "_Gseq"
        if args.edit_eot_l_seq:   ablation_label += "_eotL"
        if args.edit_eot_g_seq:   ablation_label += "_eotG"
        if args.edit_ds_l_seq:    ablation_label += "_dsL"
        if args.edit_ds_g_seq:    ablation_label += "_dsG"
        if args.edit_up_l_seq:    ablation_label += "_upL"
        if args.edit_up_g_seq:    ablation_label += "_upG"
        if args.no_ethnicity_pool: ablation_label += "_noeth"
        if args.downstream_decay != 1.0:
            ablation_label += f"_ddec{args.downstream_decay}"
        if args.eot_pad_decay != 1.0:
            ablation_label += f"_edec{args.eot_pad_decay}"
        if args.edit_pad:
            ablation_label += f"_pad{int(round(args.pad_frac*100)):03d}"
        if args.t5_edit_upstream:   ablation_label += "_t5up"
        if args.t5_edit_downstream: ablation_label += "_t5ds"
        if args.t5_edit_eos:        ablation_label += "_t5eos"
        if args.theta_pool_scale != 1.0:
            ablation_label += f"_tp{args.theta_pool_scale}"
        if args.edit_clip_l_pool: ablation_label += "_clipL"
        if args.edit_clip_g_pool: ablation_label += "_clipG"
        if args.edit_t5:          ablation_label += f"_t5_{args.t5_edit_mode}"

        cl_editor = PooledOnlyEditor(p_cl, 0.0, args.recon_mode, device)
        cg_editor = PooledOnlyEditor(p_cg, 0.0, args.recon_mode, device)


        _any_eot_seq = args.edit_eot_l_seq or args.edit_eot_g_seq
        _any_ds_seq  = args.edit_ds_l_seq  or args.edit_ds_g_seq
        _any_up_seq  = args.edit_up_l_seq  or args.edit_up_g_seq
        up_l_seq = args.edit_up_l_seq if _any_up_seq else args.edit_upstream
        up_g_seq = args.edit_up_g_seq if _any_up_seq else args.edit_upstream
        eot_l_seq = args.edit_eot_l_seq if _any_eot_seq else args.edit_eot
        eot_g_seq = args.edit_eot_g_seq if _any_eot_seq else args.edit_eot
        ds_l_seq  = args.edit_ds_l_seq  if _any_ds_seq  else args.edit_downstream
        ds_g_seq  = args.edit_ds_g_seq  if _any_ds_seq  else args.edit_downstream

        cl_seq_ed = ClipSeqEditor(
            p_cl_seq, 0.0, concept_ids_clip_l, args.recon_mode, device,
            edit_eot=eot_l_seq, edit_downstream=ds_l_seq,
            edit_pad=args.edit_pad, pad_frac=args.pad_frac,
            edit_upstream=up_l_seq,
            theta_mode=args.theta_mode,
            downstream_decay=args.downstream_decay,
            eot_pad_decay=args.eot_pad_decay,
            pad_id=pipe.tokenizer.pad_token_id or 49407,
            eos_id=pipe.tokenizer.eos_token_id or 49407,
            name='sd3-clip-l') if args.edit_clip_l_seq else None

        cg_seq_ed = ClipSeqEditor(
            p_cg_seq, 0.0, concept_ids_clip_g, args.recon_mode, device,
            edit_eot=eot_g_seq, edit_downstream=ds_g_seq,
            edit_pad=args.edit_pad, pad_frac=args.pad_frac,
            edit_upstream=up_g_seq,
            theta_mode=args.theta_mode,
            downstream_decay=args.downstream_decay,
            eot_pad_decay=args.eot_pad_decay,
            pad_id=pipe.tokenizer_2.pad_token_id or 0,
            eos_id=pipe.tokenizer_2.eos_token_id or 49407,
            name='sd3-clip-g') if args.edit_clip_g_seq else None
        t5_ed     = T5Editor(p_t5, 0.0, search_ids_t5, args.recon_mode, device,
                              args.edit_start_step,
                              edit_end_step=args.edit_end_step,
                              pad_id=pipe.tokenizer_3.pad_token_id or 0,
                              eos_id=pipe.tokenizer_3.eos_token_id or 1,
                              t5_edit_mode=args.t5_edit_mode,
                              sep_per_pos=sep_per_pos,
                              edit_upstream=args.t5_edit_upstream,
                              edit_downstream=args.t5_edit_downstream,
                              edit_eos=args.t5_edit_eos)

        def gen_fn_sd35(prompt, theta_val):
            if abs(theta_val) < 1e-6:
                return pipe(prompt, num_inference_steps=args.n_inf_steps,
                            guidance_scale=args.guidance_scale,
                            generator=torch.Generator(device).manual_seed(args.seed),
                            height=args.img_size, width=args.img_size,
                            max_sequence_length=args.t5_max_length).images[0]
            cl_editor.dir = F.normalize(torch.tensor(p_cl["pooled"]["edit_dir"], dtype=torch.float32).to(device), dim=-1) if args.edit_clip_l_pool else None
            cg_editor.dir = F.normalize(torch.tensor(p_cg["pooled"]["edit_dir"], dtype=torch.float32).to(device), dim=-1) if args.edit_clip_g_pool else None
            # Pooled sites take their own, usually smaller, theta. Sequence
            # and T5 sites keep the full value. See --theta_pool_scale.
            _th_pool = theta_val * args.theta_pool_scale
            cl_editor.theta = _th_pool; cg_editor.theta = _th_pool
            t5_ed.theta = theta_val
            if cl_seq_ed is not None: cl_seq_ed.theta = theta_val
            if cg_seq_ed is not None: cg_seq_ed.theta = theta_val
            return generate_sd35(pipe, prompt,
                                  cl_editor, cg_editor, t5_ed,
                                  device, args.seed, args.n_inf_steps,
                                  args.guidance_scale, args.img_size,
                                  args.edit_clip_l_pool, args.edit_clip_g_pool,
                                  args.edit_t5, args.edit_start_step,
                                  edit_end_step=args.edit_end_step,
                                  max_sequence_length=args.t5_max_length,
                                  cl_seq_editor=cl_seq_ed,
                                  cg_seq_editor=cg_seq_ed,
                                  edit_clip_l_seq=args.edit_clip_l_seq,
                                  edit_clip_g_seq=args.edit_clip_g_seq)

        if args.generate:
            generate_slider(gen_fn_sd35, args.gen_prompts, thetas,
                            pos_adj, neg_adj, args.concept, "SD35",
                            ablation_label, args.output_dir, args.pool_style,
                            save_pairs=args.save_pairs, pairs_attr_name=_pairs_attr_name)

    elif args.family == "flux":
        from diffusers import FluxPipeline

        path = args.model_path
        print(f"\n  Loading Flux from {path} ...")
        pipe = FluxPipeline.from_pretrained(
            path, torch_dtype=torch.bfloat16, local_files_only=True).to(device)

        concept_ids_t5 = pipe.tokenizer_2.encode(args.concept, add_special_tokens=False)
        extra_nouns    = ["man", "woman", "person"]
        search_ids_t5  = list(concept_ids_t5)
        for noun in extra_nouns:
            for tid in pipe.tokenizer_2.encode(noun, add_special_tokens=False):
                if tid not in search_ids_t5: search_ids_t5.append(tid)

        # CLIP-L pooled
        print("  Probing CLIP-L pooled ...")
        enc_l = EncoderProbe(pipe.tokenizer, pipe.text_encoder, device,
                             is_pooled=True, use_pooler_output=True)
        p_cl  = probe_encoder(enc_l, pos_prompts, neg_prompts,
                              pipe.tokenizer.encode(args.concept, add_special_tokens=False))

        # T5 sequence
        print("  Probing T5-XXL ...")
        enc_t5 = EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, device,
                               is_pooled=False, hidden_states_layer=0)
        p_t5   = probe_encoder(enc_t5, pos_prompts, neg_prompts,
                                search_ids_t5, max_length=args.t5_max_length)

        theta_base = auto_theta_max(
            p_cl["pooled"]["h_pos_mean"], p_cl["pooled"]["kent"]["mu"],
            args.theta_scale) if args.theta_max is None else args.theta_max
        thetas     = np.linspace(-theta_base, theta_base, n_cols)

        ablation_label = f"start{args.edit_start_step}_{args.recon_mode}"
        if args.theta_pool_scale != 1.0:
            ablation_label += f"_tp{args.theta_pool_scale}"
        if args.edit_clip_l_pool: ablation_label += "_clipL"
        if args.edit_t5:          ablation_label += "_t5"

        cl_editor = PooledOnlyEditor(p_cl, 0.0, args.recon_mode, device)
        t5_ed     = T5Editor(p_t5, 0.0, search_ids_t5, args.recon_mode, device,
                              args.edit_start_step,
                              edit_end_step=args.edit_end_step,
                              pad_id=pipe.tokenizer_2.pad_token_id or 0,
                              eos_id=pipe.tokenizer_2.eos_token_id or 1,
                              t5_edit_mode=args.t5_edit_mode,
                              edit_upstream=args.t5_edit_upstream,
                              edit_downstream=args.t5_edit_downstream,
                              edit_eos=args.t5_edit_eos)

        def gen_fn_flux(prompt, theta_val):
            if abs(theta_val) < 1e-6:
                return pipe(prompt, num_inference_steps=args.n_inf_steps,
                            guidance_scale=args.guidance_scale,
                            generator=torch.Generator(device).manual_seed(args.seed),
                            height=args.img_size, width=args.img_size,
                            max_sequence_length=args.t5_max_length).images[0]
            cl_editor.theta = theta_val * args.theta_pool_scale
            t5_ed.theta = theta_val
            # guidance was hardcoded 0.0 here, which is right for schnell
            # (timestep-distilled) and wrong for dev (embedded guidance ~3.5).
            return generate_flux(pipe, prompt, cl_editor, t5_ed,
                                  device, args.seed, args.n_inf_steps,
                                  args.guidance_scale, args.img_size,
                                  args.edit_clip_l_pool, args.edit_t5,
                                  args.edit_start_step,
                                  edit_end_step=args.edit_end_step,
                                  max_sequence_length=args.t5_max_length)

        if args.generate:
            generate_slider(gen_fn_flux, args.gen_prompts, thetas,
                            pos_adj, neg_adj, args.concept, "Flux",
                            ablation_label, args.output_dir, args.pool_style,
                            save_pairs=args.save_pairs, pairs_attr_name=_pairs_attr_name)

    print("\nDone.")


if __name__ == "__main__":
    main()
