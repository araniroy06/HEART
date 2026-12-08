"""
HEART-S: training-free subject control for text-to-image diffusion models.

Supports SD1.5, SDXL, SD3/SD3.5-medium, Flux-schnell and Flux-dev.

The idea: each token embedding carries a concept part (which object is in the
prompt) and a context part (pose, scene, lighting). We estimate a Kent anchor
for the source and target concepts on the text encoder's hypersphere, pull out
the component of each token that lies along the source anchor, rotate only
that component toward the target, and add the untouched context back.

Where the edit goes, per model
------------------------------
SD1.5
    CLIP-L last_hidden_state (77, 768).
    Sites: upstream, subject, downstream, EOT, PAD.
    Gating: manual DDIM loop, exact step index.

SDXL
    CLIP-L and CLIP-G hidden_states[-2], concatenated on the feature axis to
    (77, 2048), plus the CLIP-G pooled vector (1280) that enters through
    added_cond_kwargs['text_embeds'].
    Gating: a UNet forward_pre_hook swaps both the sequence and the pooled
    vector at each step.

SD3 / SD3.5-medium
    encoder_hidden_states = [CLIP-L seq | CLIP-G seq] padded to 4096, stacked
    with T5 along the token axis, so T5 token p sits at row 77 + p.
    pooled_projections = [CLIP-L pooled | CLIP-G pooled] = 2048 wide.
    Sites: CLIP-L seq, CLIP-G seq, T5 seq, CLIP-L pooled, CLIP-G pooled.
    Gating: a transformer forward_pre_hook swaps both tensors per step.
    --t5_max_length is passed to encode_prompt so anchor extraction, hook
    positions and generation all tokenize the same way.

Flux (schnell / dev)
    encoder_hidden_states = T5 seq (L, 4096); pooled_projections = CLIP-L
    pooler output (768).
    schnell: 4 steps, guidance 0.0. dev: ~28 steps, embedded guidance ~3.5.
    Sites: T5 subject region + CLIP-L pooled.
    Gating: same transformer pre-hook as SD3.

Per-encoder injection steps (--start_step_clip_l / --start_step_clip_g /
--start_step_t5) are supported. Each encoder owns a disjoint block of the
conditioning tensors, so blocks whose encoder has not reached its start step
are copied from the unedited encoding and stay identical to the baseline.

Checkpoint paths have to be passed explicitly (--sd15_path, --sdxl_path, ...).
See the README for the per-model settings used in the paper.
"""


import os
import math
import argparse
from typing import Optional, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers.modeling_outputs import BaseModelOutputWithPooling
from diffusers import StableDiffusionPipeline

torch.set_grad_enabled(False)


# L1 template pool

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
    "a {c} from above", "a {c} resting", "a {c} running", "a {c} playing",
    "a {c} sleeping", "a {c} standing", "a {c} sitting", "a {c} lying down",
    "a {c} jumping", "a {c} eating", "a portrait of a {c}", "a portrait of the {c}",
    "a closeup photo of a {c}", "a realistic photo of a {c}",
    "a beautiful photo of a {c}", "a professional photo of a {c}",
    "an image of a {c}", "a picture of a {c}", "a photograph of a {c}",
    "itap of a {c}", "itap of the {c}", "itap of my {c}",
    "a photo of a cute {c}", "a photo of a cool {c}",
    "a photo of a {c} in the middle",
]


def build_anchor_pool(concept: str, n: int = 50) -> List[str]:
    filled = [t.format(c=concept) for t in L1_TEMPLATES]
    while len(filled) < n:
        filled = (filled * 2)[:n]
    return filled[:n]


# Geodesic math

def log_map(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    u = F.normalize(u, dim=-1)
    v = F.normalize(v, dim=-1)
    dot = (u * v).sum().clamp(-1.0 + eps, 1.0 - eps)
    tangent = v - dot * u
    tn = tangent.norm()
    if tn < eps:
        return torch.zeros_like(u)
    return (torch.acos(dot) / tn) * tangent


def exp_map(u: torch.Tensor, tangent: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    theta = tangent.norm()
    if theta < eps:
        return F.normalize(u, dim=-1)
    v_hat = tangent / theta
    return F.normalize(torch.cos(theta) * u + torch.sin(theta) * v_hat, dim=-1)


def geodesic_rotate(src: torch.Tensor, tgt: torch.Tensor, theta: float) -> torch.Tensor:
    tang = log_map(F.normalize(src, dim=-1), F.normalize(tgt, dim=-1))
    return exp_map(F.normalize(src, dim=-1), theta * tang)


def decompose(h_unit: torch.Tensor, mu_src: torch.Tensor):
    mu    = F.normalize(mu_src, dim=-1)
    alpha = float((h_unit * mu).sum())
    return alpha, alpha * mu, h_unit - alpha * mu


def reconstruct(h_concept_new: torch.Tensor, h_context: torch.Tensor) -> torch.Tensor:
    h_raw = h_concept_new + h_context
    norm  = h_raw.norm()
    return h_raw / norm if norm >= 1e-8 else F.normalize(h_concept_new, dim=-1)


def reconstruct_geodesic(h_unit: torch.Tensor, mu_src: torch.Tensor,
                          mu_tgt: Optional[torch.Tensor],
                          theta: float, eps: float = 1e-8) -> torch.Tensor:
    mu_s = F.normalize(mu_src.to(h_unit.device), dim=-1)
    v    = log_map(mu_s, h_unit)
    if mu_tgt is not None:
        mu_t   = F.normalize(mu_tgt.to(h_unit.device), dim=-1)
        u      = log_map(mu_s, mu_t)
        u_norm = u.norm()
        if u_norm < eps:
            return h_unit
        u_hat      = u / u_norm
        v_parallel = (v * u_hat).sum() * u_hat
        v_edited   = theta * v_parallel + (v - v_parallel)
    else:
        v_edited = (1.0 - theta) * v
    return exp_map(mu_s, v_edited)


# Token utilities

def find_concept_positions(tokenizer, prompt: str, concept: str) -> List[int]:
    concept_ids = tokenizer.encode(concept, add_special_tokens=False)
    tok  = tokenizer(prompt, padding="max_length",
                     max_length=getattr(tokenizer, 'model_max_length', 77),
                     truncation=True, return_tensors="pt")
    ids  = tok.input_ids.squeeze(0)
    n    = len(concept_ids)
    cids = torch.tensor(concept_ids)
    for start in range(len(ids) - n + 1):
        if (ids[start:start + n] == cids).all():
            return list(range(start, start + n))
    return []


def find_eot_position(tokenizer, prompt: str) -> int:
    eos_id  = tokenizer.eos_token_id
    tok     = tokenizer(prompt, padding="max_length",
                        max_length=getattr(tokenizer, 'model_max_length', 77),
                        truncation=True, return_tensors="pt")
    ids     = tok.input_ids.squeeze(0)
    matches = (ids == eos_id).nonzero(as_tuple=False)
    return int(matches[0].item()) if len(matches) > 0 else -1


# ConceptAnchors

class ConceptAnchors:
    def __init__(self, mu_subject=None, mu_eot=None, mu_pad_full=None,
                 mu_co_full=None, mu_pooled=None):
        self.mu_subject  = mu_subject
        self.mu_eot      = mu_eot
        self.mu_pad_full = mu_pad_full
        self.mu_co_full  = mu_co_full if mu_co_full is not None else mu_pad_full
        self.mu_pooled   = mu_pooled
        self.sep         = None
        self.concept_pos = -1
        self.eot_pos     = -1


def compute_separations(src: ConceptAnchors, tgt: ConceptAnchors,
                        concept_pos: int, eot_pos: int) -> None:
    cos_sim = (src.mu_pad_full * tgt.mu_pad_full).sum(dim=-1).clamp(-1 + 1e-7, 1 - 1e-7)
    sep_deg = torch.acos(cos_sim) * (180.0 / math.pi)
    src.sep = sep_deg
    src.concept_pos = concept_pos
    src.eot_pos     = eot_pos
    print(f"\n  Per-position separation:")
    print(f"    concept pos {concept_pos}: {sep_deg[concept_pos]:.2f}°")
    print(f"    EOT pos {eot_pos}: {sep_deg[eot_pos]:.2f}°")
    if concept_pos + 1 < eot_pos:
        for p in range(concept_pos + 1, eot_pos):
            ratio = float(sep_deg[p]) / max(float(sep_deg[concept_pos]), 1e-6)
            print(f"    downstream pos {p}: {sep_deg[p]:.2f}°  ratio={ratio:.3f}")


# Anchor extraction

def _get_co_prefix(generation_prompt: str, src_concept: str, tgt_concept: str) -> str:
    swapped     = generation_prompt.replace(src_concept, tgt_concept, 1)
    concept_end = swapped.find(tgt_concept) + len(tgt_concept)
    return swapped[:concept_end]


def extract_anchors_clip_sequence(
        tokenizer, encoder, concept: str, device: str,
        generation_prompt: str, src_concept: str,
        n_prompts: int = 50, subj_anchor_mode: str = 'varied',
        eot_anchor_mode: str = 'varied', hidden_layer: int = 0,
        max_length: int = 77) -> ConceptAnchors:
    """
    Extract anchors from a CLIP sequence encoder.
    hidden_layer=0  -> last_hidden_state  (SD1.5)
    hidden_layer=-2 -> hidden_states[-2]  (SDXL)
    """
    concept_ids = tokenizer.encode(concept, add_special_tokens=False)
    eos_id      = tokenizer.eos_token_id
    co_prefix   = _get_co_prefix(generation_prompt, src_concept, concept)
    print(f"    concept-only prefix: '{co_prefix}'")

    co_tok = tokenizer(co_prefix, padding="max_length", max_length=max_length,
                       truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        co_out = encoder(co_tok.input_ids, output_hidden_states=(hidden_layer != 0))
    co_h = (co_out.last_hidden_state if hidden_layer == 0
            else co_out.hidden_states[hidden_layer]).squeeze(0)
    mu_co_full = F.normalize(co_h, dim=-1).cpu()

    co_ids = co_tok.input_ids.squeeze(0)
    cids   = torch.tensor(concept_ids, device=device)
    co_subj_pos = None
    for start in range(len(co_ids) - len(concept_ids) + 1):
        if (co_ids[start:start + len(concept_ids)] == cids).all():
            co_subj_pos = start; break
    co_eot_matches = (co_ids == eos_id).nonzero(as_tuple=False)
    co_eot_pos     = int(co_eot_matches[0].item()) if len(co_eot_matches) > 0 else -1
    print(f"    subj_pos={co_subj_pos}  eot_pos={co_eot_pos}  r̄=1.000")

    subject_vecs, eot_vecs, all_vecs = [], [], []
    if subj_anchor_mode == 'varied' or eot_anchor_mode == 'varied':
        for prompt in build_anchor_pool(concept, n_prompts):
            tok = tokenizer(prompt, padding="max_length", max_length=max_length,
                            truncation=True, return_tensors="pt").to(device)
            input_ids = tok.input_ids.squeeze(0)
            with torch.no_grad():
                out = encoder(tok.input_ids, output_hidden_states=(hidden_layer != 0))
            h = (out.last_hidden_state if hidden_layer == 0
                 else out.hidden_states[hidden_layer]).squeeze(0)
            h_unit = F.normalize(h, dim=-1)
            all_vecs.append(h_unit.cpu())
            subj_pos = None
            for start in range(len(input_ids) - len(concept_ids) + 1):
                if (input_ids[start:start + len(concept_ids)] == cids).all():
                    subj_pos = start; break
            if subj_pos is not None:
                subject_vecs.append(h_unit[subj_pos].cpu())
            matches = (input_ids == eos_id).nonzero(as_tuple=False)
            if len(matches) > 0:
                eot_vecs.append(h_unit[int(matches[0].item())].cpu())
        rbar = float(torch.stack(subject_vecs).mean(dim=0).norm()) if subject_vecs else 0.0
        print(f"    varied pool: N={len(subject_vecs)}  r̄={rbar:.4f}")

    if subj_anchor_mode == 'concept_only':
        if co_subj_pos is None:
            raise ValueError(f"Concept '{concept}' not found in '{co_prefix}'")
        mu_subject = F.normalize(mu_co_full[co_subj_pos], dim=0)
        print(f"    mu_subject ← concept_only  pos={co_subj_pos}")
    else:
        if not subject_vecs:
            raise ValueError(f"No subject positions found for '{concept}'")
        mu_subject = F.normalize(torch.stack(subject_vecs).mean(dim=0), dim=0)
        print(f"    mu_subject ← varied  N={len(subject_vecs)}")

    if eot_anchor_mode == 'concept_only':
        if co_eot_pos < 0:
            raise ValueError(f"EOT not found in '{co_prefix}'")
        mu_eot = F.normalize(mu_co_full[co_eot_pos], dim=0)
        print(f"    mu_eot ← concept_only  pos={co_eot_pos}")
    else:
        mu_eot = (F.normalize(torch.stack(eot_vecs).mean(dim=0), dim=0)
                  if eot_vecs else mu_subject.clone())
        print(f"    mu_eot ← varied  N={len(eot_vecs)}")

    mu_pad_full = (F.normalize(torch.stack(all_vecs, dim=0).mean(dim=0), dim=-1)
                   if all_vecs else mu_co_full.clone())
    return ConceptAnchors(mu_subject, mu_eot, mu_pad_full, mu_co_full)


def extract_anchors_pooled(
        tokenizer, encoder, concept: str, device: str,
        generation_prompt: str, src_concept: str,
        n_prompts: int = 50, eot_anchor_mode: str = 'varied',
        max_length: int = 77, pooled_extractor=None) -> ConceptAnchors:

    def _extract(out) -> torch.Tensor:
        if pooled_extractor is not None:
            return pooled_extractor(out)
        if hasattr(out, 'text_embeds') and out.text_embeds is not None:
            return out.text_embeds.squeeze(0).float()
        if hasattr(out, 'pooler_output') and out.pooler_output is not None:
            return out.pooler_output.squeeze(0).float()
        h = out[0] if hasattr(out, '__getitem__') else out.last_hidden_state
        return h.squeeze(0).float() if h.ndim == 2 else h.squeeze(0)[0].float()

    co_prefix = _get_co_prefix(generation_prompt, src_concept, concept)
    print(f"    pooled concept-only prefix: '{co_prefix}'")
    co_tok = tokenizer(co_prefix, padding="max_length", max_length=max_length,
                       truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        co_out    = encoder(co_tok.input_ids)
    mu_co_pool    = F.normalize(_extract(co_out), dim=-1).cpu()

    if eot_anchor_mode == 'concept_only':
        print(f"    mu_pooled ← concept_only  r̄=1.000")
        return ConceptAnchors(mu_pooled=mu_co_pool)

    pool_vecs = [mu_co_pool]
    for prompt in build_anchor_pool(concept, n_prompts):
        tok = tokenizer(prompt, padding="max_length", max_length=max_length,
                        truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = encoder(tok.input_ids)
        pool_vecs.append(F.normalize(_extract(out), dim=-1).cpu())
    stacked   = torch.stack(pool_vecs, dim=0)
    mu_pooled = F.normalize(stacked.mean(dim=0), dim=-1)
    rbar      = float(stacked.mean(dim=0).norm())
    print(f"    mu_pooled ← varied  N={len(pool_vecs)}  r̄={rbar:.4f}")
    return ConceptAnchors(mu_pooled=mu_pooled)


def extract_anchors_t5(
        tokenizer, encoder, concept: str, device: str,
        generation_prompt: str, src_concept: str,
        n_prompts: int = 50, subj_anchor_mode: str = 'varied',
        max_length: int = 256) -> ConceptAnchors:
    """
    Per-position anchors for T5.

    T5 is bidirectional, so the concept affects tokens on both sides of it. We
    keep the mean embedding at every real position of the generation prompt so
    the T5 hook can use a position-specific anchor for upstream, subject,
    downstream and EOS tokens.

    """
    concept_ids = tokenizer.encode(concept, add_special_tokens=False)
    eos_id      = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    co_prefix   = _get_co_prefix(generation_prompt, src_concept, concept)

    # Concept-only forward pass (r̄=1.0)
    co_tok = tokenizer(co_prefix, padding="max_length", max_length=max_length,
                       truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        co_out = encoder(co_tok.input_ids)
    co_h = (co_out.last_hidden_state if hasattr(co_out, 'last_hidden_state')
            else co_out[0]).squeeze(0).float()
    mu_co_full  = F.normalize(co_h, dim=-1).cpu()   # (max_length, D)

    co_ids      = co_tok.input_ids.squeeze(0)
    cids        = torch.tensor(concept_ids, device=device)
    co_subj_pos = None
    for start in range(len(co_ids) - len(concept_ids) + 1):
        if (co_ids[start:start + len(concept_ids)] == cids).all():
            co_subj_pos = start; break
    co_eot_matches = (co_ids == eos_id).nonzero(as_tuple=False)
    co_eot_pos     = int(co_eot_matches[0].item()) if len(co_eot_matches) > 0 else -1
    print(f"    T5 concept-only: '{co_prefix}'  subj_pos={co_subj_pos}  eos_pos={co_eot_pos}")

    if subj_anchor_mode == 'concept_only':
        if co_subj_pos is None:
            raise ValueError(f"T5: '{concept}' not found in '{co_prefix}'")
        mu_subject = F.normalize(mu_co_full[co_subj_pos], dim=0)
        mu_eot     = (F.normalize(mu_co_full[co_eot_pos], dim=0)
                      if co_eot_pos >= 0 else mu_subject.clone())
        print(f"    T5 mu_subject ← concept_only  pos={co_subj_pos}  r̄=1.000")
        anch            = ConceptAnchors(mu_subject=mu_subject, mu_eot=mu_eot,
                                         mu_pad_full=mu_co_full, mu_co_full=mu_co_full)
        anch.concept_pos = co_subj_pos
        anch.eot_pos     = co_eot_pos
        return anch

    # Varied pool: per-position means.
    # For T5 the concept lands at different positions in different templates, but
    # the hook runs on the generation prompt, so positions are taken from the
    # generation prompt. The varied L1 templates are only used to get a spread of
    # concept-token embeddings for mu_subject.

    subject_vecs = []
    eot_vecs     = []
    all_vecs     = []   # (n_prompts, max_length, D) for per-position means

    for prompt in build_anchor_pool(concept, n_prompts):
        tok = tokenizer(prompt, padding="max_length", max_length=max_length,
                        truncation=True, return_tensors="pt").to(device)
        input_ids = tok.input_ids.squeeze(0)
        with torch.no_grad():
            out = encoder(tok.input_ids)
        h      = (out.last_hidden_state if hasattr(out, 'last_hidden_state')
                  else out[0]).squeeze(0).float()
        h_unit = F.normalize(h, dim=-1)
        all_vecs.append(h_unit.cpu())

        subj_pos = None
        for start in range(len(input_ids) - len(concept_ids) + 1):
            if (input_ids[start:start + len(concept_ids)] == cids).all():
                subj_pos = start; break
        if subj_pos is not None:
            subject_vecs.append(h_unit[subj_pos].cpu())

        eot_matches = (input_ids == eos_id).nonzero(as_tuple=False)
        if len(eot_matches) > 0:
            eot_vecs.append(h_unit[int(eot_matches[0].item())].cpu())

    if not subject_vecs:
        raise ValueError(f"T5: no subject positions found for '{concept}'")

    mu_subject  = F.normalize(torch.stack(subject_vecs).mean(dim=0), dim=0)
    mu_eot      = (F.normalize(torch.stack(eot_vecs).mean(dim=0), dim=0)
                   if eot_vecs else mu_subject.clone())
    # Per-position mean across varied pool (position mismatch averaged out)
    mu_pad_full = F.normalize(torch.stack(all_vecs, dim=0).mean(dim=0), dim=-1)

    rbar = float(torch.stack(subject_vecs).mean(dim=0).norm())
    print(f"    T5 mu_subject ← varied  N={len(subject_vecs)}  r̄={rbar:.4f}")

    # Find concept and EOS positions in the actual generation prompt
    gen_tok = tokenizer(
        generation_prompt.replace(src_concept, concept, 1),
        padding="max_length", max_length=max_length,
        truncation=True, return_tensors="pt").to(device)
    gen_ids     = gen_tok.input_ids.squeeze(0)
    gen_subj_pos = None
    for start in range(len(gen_ids) - len(concept_ids) + 1):
        if (gen_ids[start:start + len(concept_ids)] == cids).all():
            gen_subj_pos = start; break
    gen_eot_m   = (gen_ids == eos_id).nonzero(as_tuple=False)
    gen_eot_pos = int(gen_eot_m[0].item()) if len(gen_eot_m) > 0 else -1

    anch             = ConceptAnchors(mu_subject=mu_subject, mu_eot=mu_eot,
                                       mu_pad_full=mu_pad_full, mu_co_full=mu_co_full)
    anch.concept_pos = gen_subj_pos if gen_subj_pos is not None else co_subj_pos
    anch.eot_pos     = gen_eot_pos
    return anch


def compute_t5_separations(src: ConceptAnchors, tgt: ConceptAnchors,
                            generation_prompt: str,
                            src_concept: str, tgt_concept: str,
                            tokenizer, encoder, device: str,
                            max_length: int = 256) -> None:
    """
    Per-position angle between the source and target prompt in T5.

    """
    eos_id      = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    concept_ids = tokenizer.encode(tgt_concept, add_special_tokens=False)
    cids        = torch.tensor(concept_ids, device=device)

    # Encode src prompt (original)
    src_tok = tokenizer(generation_prompt,
                        padding="max_length", max_length=max_length,
                        truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        src_out = encoder(src_tok.input_ids)
    h_src = F.normalize(
        (src_out.last_hidden_state if hasattr(src_out, 'last_hidden_state')
         else src_out[0]).squeeze(0).float(), dim=-1).cpu()

    # Encode tgt prompt (src_concept replaced with tgt_concept)
    tgt_prompt = generation_prompt.replace(src_concept, tgt_concept, 1)
    tgt_tok = tokenizer(tgt_prompt,
                        padding="max_length", max_length=max_length,
                        truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        tgt_out = encoder(tgt_tok.input_ids)
    h_tgt = F.normalize(
        (tgt_out.last_hidden_state if hasattr(tgt_out, 'last_hidden_state')
         else tgt_out[0]).squeeze(0).float(), dim=-1).cpu()

    cos_sim = (h_src * h_tgt).sum(dim=-1).clamp(-1 + 1e-7, 1 - 1e-7)
    sep_deg = torch.acos(cos_sim) * (180.0 / math.pi)
    src.sep = sep_deg

    # Find concept position and EOS in src prompt
    src_ids = src_tok.input_ids.squeeze(0)
    src_ids_tgt = tgt_tok.input_ids.squeeze(0)

    # concept pos = where tgt_concept appears in tgt prompt
    concept_pos = None
    for start in range(len(src_ids_tgt) - len(concept_ids) + 1):
        if (src_ids_tgt[start:start + len(concept_ids)] == cids).all():
            concept_pos = start; break

    eot_m   = (src_ids == eos_id).nonzero(as_tuple=False)
    eot_pos = int(eot_m[0].item()) if len(eot_m) > 0 else -1

    src.concept_pos = concept_pos if concept_pos is not None else src.concept_pos
    src.eot_pos     = eot_pos

    # Find first and last real token (non-PAD, non-EOS)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    real_positions = [p for p in range(len(src_ids))
                      if src_ids[p].item() not in (pad_id, eos_id)]

    print(f"\n  T5 per-position separation (bidirectional — symmetric expected):")
    print(f"    EOS pos {eot_pos}: {sep_deg[eot_pos]:.2f}°")
    if concept_pos is not None:
        print(f"    concept pos {concept_pos}: {sep_deg[concept_pos]:.2f}°  ← peak expected")
        # Show all real token positions around concept
        for p in real_positions:
            dist = p - concept_pos
            marker = " ← concept" if dist == 0 else (
                f"  upstream  Δ={dist}" if dist < 0 else f"  downstream Δ=+{dist}")
            print(f"    pos {p:3d}: {sep_deg[p]:.2f}°{marker}")


# Core edit operation

def apply_edit_unit(h_unit: torch.Tensor, mu_src: torch.Tensor,
                    mu_tgt: Optional[torch.Tensor], theta: float,
                    edit_type: str, recon_mode: str, device: str) -> torch.Tensor:
    if abs(theta) < 1e-8:
        return h_unit
    mu_s = F.normalize(mu_src.to(device), dim=-1)
    if recon_mode == 'geodesic':
        mu_t = (F.normalize(mu_tgt.to(device), dim=-1)
                if (mu_tgt is not None and edit_type == 'swap') else None)
        return reconstruct_geodesic(h_unit, mu_s, mu_t, theta)
    else:
        alpha, h_concept, h_context = decompose(h_unit, mu_s)
        if edit_type == 'swap' and mu_tgt is not None:
            mu_t          = F.normalize(mu_tgt.to(device), dim=-1)
            h_concept_new = alpha * geodesic_rotate(mu_s, mu_t, theta)
        else:
            h_concept_new = alpha * (1.0 - theta) * mu_s
        return reconstruct(h_concept_new, h_context)


def edit_pooled_vector(pooled: torch.Tensor,
                       src_anchors: ConceptAnchors,
                       tgt_anchors: Optional[ConceptAnchors],
                       theta: float, edit_type: str, recon_mode: str,
                       device: str) -> torch.Tensor:
    out    = pooled.clone()
    mu_src = src_anchors.mu_pooled.to(device)
    mu_tgt = tgt_anchors.mu_pooled.to(device) if tgt_anchors else None
    for b in range(out.shape[0]):
        mag    = out[b].norm()
        h_unit = F.normalize(out[b], dim=-1)
        out[b] = apply_edit_unit(h_unit, mu_src, mu_tgt, theta,
                                  edit_type, recon_mode, device) * mag
    return out


# AblationHook - SD1.5

class AblationHook:
    """
    SD1.5 text encoder hook. Editable regions: upstream, subject,
    downstream, EOT, PAD. Theta modes: flat, proportional, threshold.
    """
    def __init__(self, pipe, prompt: str,
                 src_anchors: ConceptAnchors, tgt_anchors: Optional[ConceptAnchors],
                 src_concept_ids: list, edit_type: str, theta: float, device: str,
                 edit_eot: bool = True, pad_edit_frac: float = 1.0,
                 edit_downstream: bool = False, edit_upstream: bool = False,
                 theta_mode: str = 'flat', sep_threshold: float = 5.0,
                 downstream_decay: float = 1.0, eot_pad_decay: float = 1.0,
                 recon_mode: str = 'geo_rotate'):

        self.pipe             = pipe
        self.src_anchors      = src_anchors
        self.tgt_anchors      = tgt_anchors
        self.src_concept_ids  = src_concept_ids
        self.edit_type        = edit_type
        self.theta            = theta
        self.device           = device
        self.edit_eot         = edit_eot
        self.edit_downstream  = edit_downstream
        self.edit_upstream    = edit_upstream
        self.theta_mode       = theta_mode
        self.sep_threshold    = sep_threshold
        self.downstream_decay = downstream_decay
        self.eot_pad_decay    = eot_pad_decay
        self.recon_mode       = recon_mode
        self._handle          = None

        eos_id = pipe.tokenizer.eos_token_id
        tok    = pipe.tokenizer(prompt, padding="max_length",
                                max_length=pipe.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt")
        ids    = tok.input_ids.squeeze(0)
        eot_m  = (ids == eos_id).nonzero(as_tuple=False)
        self._eot_pos = int(eot_m[0].item()) if len(eot_m) > 0 else -1

        n    = len(src_concept_ids)
        cids = torch.tensor(src_concept_ids)
        self._subj_positions = []
        for start in range(len(ids) - n + 1):
            if (ids[start:start + n] == cids).all():
                self._subj_positions = list(range(start, start + n)); break

        first_subj = self._subj_positions[0] if self._subj_positions else 0
        self._upstream_positions = list(range(0, first_subj))
        last_subj  = self._subj_positions[-1] if self._subj_positions else 0
        self._downstream_positions = (list(range(last_subj + 1, self._eot_pos))
                                       if self._subj_positions and self._eot_pos > 0 else [])
        pad_start                = self._eot_pos + 1
        n_pad                    = max(0, 77 - pad_start)
        n_pad_edit               = int(round(n_pad * float(pad_edit_frac)))
        self._pad_edit_positions = set(range(pad_start, pad_start + n_pad_edit))

        print(f"  [AblationHook] upstream={self._upstream_positions}  "
              f"subject={self._subj_positions}  EOT={self._eot_pos}  "
              f"downstream={self._downstream_positions}  "
              f"PAD={n_pad_edit}/{n_pad}  "
              f"theta_mode={theta_mode}  recon={recon_mode}")

    def _get_theta(self, pos: int, region: str) -> float:
        if self.theta_mode == 'flat' or region in ('subject', 'eot'):
            return self.theta
        sep = self.src_anchors.sep
        if sep is None: return self.theta
        sep_p = float(sep[pos])
        if self.theta_mode == 'threshold':
            return self.theta if sep_p > self.sep_threshold else 0.0
        if region in ('upstream', 'downstream'):
            cp    = self.src_anchors.concept_pos
            ref   = float(sep[cp]) if cp >= 0 else sep_p
            denom = self.downstream_decay * ref
        else:
            ep    = self.src_anchors.eot_pos
            ref   = float(sep[ep]) if ep >= 0 else sep_p
            denom = self.eot_pad_decay * ref
        return self.theta * min(sep_p / denom, 1.0) if denom >= 1e-6 else self.theta

    def _is_conditional(self, input_ids: torch.Tensor) -> bool:
        n    = len(self.src_concept_ids)
        cids = torch.tensor(self.src_concept_ids, device=input_ids.device)
        for start in range(len(input_ids) - n + 1):
            if (input_ids[start:start + n] == cids).all(): return True
        return False

    def _hook_fn(self, module, inputs, output):
        input_ids = inputs[0]
        h_all     = output.last_hidden_state.clone()
        for b in range(input_ids.shape[0]):
            if not self._is_conditional(input_ids[b]): continue
            h           = h_all[b].clone()
            mu_src_subj = self.src_anchors.mu_subject
            mu_tgt_subj = self.tgt_anchors.mu_subject if self.tgt_anchors else None
            mu_src_eot  = self.src_anchors.mu_eot
            mu_tgt_eot  = self.tgt_anchors.mu_eot  if self.tgt_anchors else None

            if self.edit_upstream:
                for pos in self._upstream_positions:
                    tp = self._get_theta(pos, 'upstream')
                    if tp > 1e-8:
                        mag = h[pos].norm()
                        h[pos] = apply_edit_unit(
                            F.normalize(h[pos], dim=0),
                            self.src_anchors.mu_co_full[pos],
                            self.tgt_anchors.mu_co_full[pos] if self.tgt_anchors else None,
                            tp, self.edit_type, self.recon_mode, self.device) * mag

            for pos in self._subj_positions:
                mag = h[pos].norm()
                h[pos] = apply_edit_unit(
                    F.normalize(h[pos], dim=0), mu_src_subj, mu_tgt_subj,
                    self._get_theta(pos, 'subject'),
                    self.edit_type, self.recon_mode, self.device) * mag

            if self.edit_downstream:
                for pos in self._downstream_positions:
                    tp = self._get_theta(pos, 'downstream')
                    if tp > 1e-8:
                        mag = h[pos].norm()
                        h[pos] = apply_edit_unit(
                            F.normalize(h[pos], dim=0),
                            self.src_anchors.mu_co_full[pos],
                            self.tgt_anchors.mu_co_full[pos] if self.tgt_anchors else None,
                            tp, self.edit_type, self.recon_mode, self.device) * mag

            if self.edit_eot and self._eot_pos >= 0:
                mag = h[self._eot_pos].norm()
                h[self._eot_pos] = apply_edit_unit(
                    F.normalize(h[self._eot_pos], dim=0), mu_src_eot, mu_tgt_eot,
                    self._get_theta(self._eot_pos, 'eot'),
                    self.edit_type, self.recon_mode, self.device) * mag

            for pos in self._pad_edit_positions:
                if pos >= 77: continue
                tp = self._get_theta(pos, 'pad')
                if tp > 1e-8:
                    mag = h[pos].norm()
                    h[pos] = apply_edit_unit(
                        F.normalize(h[pos], dim=0), mu_src_eot, mu_tgt_eot,
                        tp, self.edit_type, self.recon_mode, self.device) * mag

            h_all[b] = h
        return BaseModelOutputWithPooling(
            last_hidden_state=h_all, pooler_output=output.pooler_output,
            hidden_states=output.hidden_states, attentions=output.attentions)

    def __enter__(self):
        self._handle = self.pipe.text_encoder.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *args):
        if self._handle: self._handle.remove()


# SDXLSequenceHook

class SDXLSequenceHook:
    """
    CLIP sequence hook on hidden_states[-2].

    Used for both CLIP encoders in SDXL and for the CLIP sequence part of SD3's
    conditioning; both read the penultimate layer.

    Regions: upstream, subject, downstream, EOT, PAD.
    Theta modes: flat, proportional, threshold (same as AblationHook).

    """
    def __init__(self, prompt: str, tokenizer,
                 src_anchors: ConceptAnchors, tgt_anchors: Optional[ConceptAnchors],
                 src_concept_ids: list, edit_type: str, theta: float, device: str,
                 edit_eot: bool = True, pad_edit_frac: float = 1.0,
                 edit_downstream: bool = False, edit_upstream: bool = False,
                 recon_mode: str = 'geo_rotate',
                 theta_mode: str = 'flat', sep_threshold: float = 5.0,
                 downstream_decay: float = 1.0, eot_pad_decay: float = 1.0,
                 eos_id: int = 49407, pad_id: int = 49407,
                 max_length: int = 77, name: str = 'clip'):

        self.src_anchors      = src_anchors
        self.tgt_anchors      = tgt_anchors
        self.src_concept_ids  = src_concept_ids
        self.edit_type        = edit_type
        self.theta            = theta
        self.device           = device
        self.edit_eot         = edit_eot
        self.edit_downstream  = edit_downstream
        self.edit_upstream    = edit_upstream
        self.recon_mode       = recon_mode
        self.theta_mode       = theta_mode
        self.sep_threshold    = sep_threshold
        self.downstream_decay = downstream_decay
        self.eot_pad_decay    = eot_pad_decay
        self.eos_id           = eos_id
        self.pad_id           = pad_id
        self.name             = name

        tok = tokenizer(prompt, padding="max_length", max_length=max_length,
                        truncation=True, return_tensors="pt")
        ids = tok.input_ids.squeeze(0)
        eot_m = (ids == eos_id).nonzero(as_tuple=False)
        self._eot_pos = int(eot_m[0].item()) if len(eot_m) > 0 else -1

        n    = len(src_concept_ids)
        cids = torch.tensor(src_concept_ids)
        self._subj_positions = []
        for start in range(len(ids) - n + 1):
            if (ids[start:start + n] == cids).all():
                self._subj_positions = list(range(start, start + n)); break

        first_subj = self._subj_positions[0] if self._subj_positions else 0
        self._upstream_positions = list(range(0, first_subj))
        last_subj = self._subj_positions[-1] if self._subj_positions else 0
        self._downstream_positions = (list(range(last_subj + 1, self._eot_pos))
                                       if self._subj_positions and self._eot_pos > 0 else [])
        pad_start                = self._eot_pos + 1
        n_pad                    = max(0, max_length - pad_start)
        n_pad_edit               = int(round(n_pad * float(pad_edit_frac)))
        self._pad_edit_positions = set(range(pad_start, pad_start + n_pad_edit))

        print(f"  [SDXLSeqHook:{name}] upstream={self._upstream_positions}  "
              f"subject={self._subj_positions}  EOT={self._eot_pos}  "
              f"downstream={self._downstream_positions}  "
              f"PAD={n_pad_edit}/{n_pad}  theta={theta:.3f}  "
              f"theta_mode={theta_mode}  recon={recon_mode}")

    def _get_theta(self, pos: int, region: str) -> float:
        if self.theta_mode == 'flat' or region in ('subject', 'eot'):
            return self.theta
        sep = self.src_anchors.sep
        if sep is None:
            return self.theta
        sep_p = float(sep[pos])
        if self.theta_mode == 'threshold':
            return self.theta if sep_p > self.sep_threshold else 0.0
        if region in ('upstream', 'downstream'):
            cp    = self.src_anchors.concept_pos
            ref   = float(sep[cp]) if cp >= 0 else sep_p
            denom = self.downstream_decay * ref
        else:
            ep    = self.src_anchors.eot_pos
            ref   = float(sep[ep]) if ep >= 0 else sep_p
            denom = self.eot_pad_decay * ref
        return self.theta * min(sep_p / denom, 1.0) if denom >= 1e-6 else self.theta

    def _is_conditional(self, input_ids):
        n    = len(self.src_concept_ids)
        cids = torch.tensor(self.src_concept_ids, device=input_ids.device)
        for start in range(len(input_ids) - n + 1):
            if (input_ids[start:start + n] == cids).all(): return True
        return False

    def _edit(self, vec, mu_s, mu_t, theta):
        mag = vec.norm()
        return apply_edit_unit(F.normalize(vec, dim=-1), mu_s, mu_t, theta,
                               self.edit_type, self.recon_mode, self.device) * mag

    def __call__(self, module, inputs, output):
        if getattr(output, 'hidden_states', None) is None:
            return output
        hs     = list(output.hidden_states)
        target = hs[-2].clone()

        mu_src_subj = self.src_anchors.mu_subject
        mu_tgt_subj = self.tgt_anchors.mu_subject if self.tgt_anchors else None
        mu_src_eot  = self.src_anchors.mu_eot
        mu_tgt_eot  = self.tgt_anchors.mu_eot if self.tgt_anchors else None

        for b in range(target.shape[0]):
            ids = inputs[0][b]
            if not self._is_conditional(ids):
                continue

            if self.edit_upstream:
                for pos in self._upstream_positions:
                    tp = self._get_theta(pos, 'upstream')
                    if tp <= 1e-8: continue
                    target[b, pos] = self._edit(
                        target[b, pos], self.src_anchors.mu_co_full[pos],
                        self.tgt_anchors.mu_co_full[pos] if self.tgt_anchors else None,
                        tp)

            for pos in self._subj_positions:
                target[b, pos] = self._edit(
                    target[b, pos], mu_src_subj, mu_tgt_subj,
                    self._get_theta(pos, 'subject'))

            if self.edit_downstream:
                for pos in self._downstream_positions:
                    if ids[pos].item() in (self.pad_id, self.eos_id):
                        break
                    tp = self._get_theta(pos, 'downstream')
                    if tp <= 1e-8: continue
                    target[b, pos] = self._edit(
                        target[b, pos], self.src_anchors.mu_co_full[pos],
                        self.tgt_anchors.mu_co_full[pos] if self.tgt_anchors else None,
                        tp)

            if self.edit_eot and self._eot_pos >= 0:
                target[b, self._eot_pos] = self._edit(
                    target[b, self._eot_pos], mu_src_eot, mu_tgt_eot,
                    self._get_theta(self._eot_pos, 'eot'))

            for pos in self._pad_edit_positions:
                if pos >= target.shape[1]: continue
                tp = self._get_theta(pos, 'pad')
                if tp <= 1e-8: continue
                target[b, pos] = self._edit(target[b, pos], mu_src_eot, mu_tgt_eot, tp)

        hs[-2] = target
        output.hidden_states = tuple(hs)
        return output


# T5SubjectHook

class T5SubjectHook:
    """
    T5 hook (SD3: text_encoder_3, Flux: text_encoder_2).

    Regions:
        subject     always edited
        upstream    tokens before the concept   (edit_upstream)
        downstream  tokens after the concept    (edit_downstream)
        EOS         final real token            (edit_eos)
    PAD is masked in T5 and never edited.

    Theta:
        flat          same theta everywhere
        proportional  theta * sep[p] / (decay * sep[concept_pos]); EOS is scaled
                      against eot_pos instead
        threshold     theta where sep[p] > sep_threshold, else 0

    The subject uses mu_subject, EOS uses mu_eot, other positions use mu_co_full[pos].
    """
    def __init__(self, tokenizer,
                 src_anchors: ConceptAnchors,
                 tgt_anchors: Optional[ConceptAnchors],
                 concept: str,
                 generation_prompt: str,
                 edit_type: str, theta: float, device: str,
                 recon_mode: str      = 'geodesic',
                 max_length: int      = 256,
                 edit_upstream: bool   = False,
                 edit_downstream: bool = False,
                 edit_eos: bool        = False,
                 theta_mode: str       = 'flat',
                 sep_threshold: float  = 5.0,
                 t5_decay: float       = 1.0):
        """
        t5_decay : denominator scale for proportional theta in T5.
                   theta_p = theta * sep[p] / (t5_decay * sep[concept_pos])
                   1.0 -> standard proportional. 2.0 -> half strength.
                   Applied to both upstream and downstream uniformly,
                   reflecting T5's symmetric contamination.
        """
        self.src_anchors     = src_anchors
        self.tgt_anchors     = tgt_anchors
        self.edit_type       = edit_type
        self.theta           = theta
        self.device          = device
        self.recon_mode      = recon_mode
        self.edit_upstream   = edit_upstream
        self.edit_downstream = edit_downstream
        self.edit_eos        = edit_eos
        self.theta_mode      = theta_mode
        self.sep_threshold   = sep_threshold
        self.t5_decay        = t5_decay
        self.concept_ids     = tokenizer.encode(concept, add_special_tokens=False)

        eos_id  = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
        pad_id  = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        # Tokenize the generation prompt itself (with the target concept swapped in)
        # to get exact positions, since that is what the hook sees at inference.
        gen_prompt_tgt = generation_prompt.replace(
            concept, concept, 1)  # no-op here; positions found below
        tok = tokenizer(generation_prompt, padding="max_length", max_length=max_length,
                        truncation=True, return_tensors="pt")
        ids = tok.input_ids.squeeze(0)

        # Subject positions
        n    = len(self.concept_ids)
        cids = torch.tensor(self.concept_ids)
        self._subj_positions = []
        for start in range(len(ids) - n + 1):
            if (ids[start:start + n] == cids).all():
                self._subj_positions = list(range(start, start + n)); break

        # EOS position (first occurrence)
        eos_m = (ids == eos_id).nonzero(as_tuple=False)
        self._eos_pos = int(eos_m[0].item()) if len(eos_m) > 0 else -1

        # Upstream: BOS (pos 0) through concept-1
        first_subj = self._subj_positions[0] if self._subj_positions else 0
        self._upstream_positions = list(range(0, first_subj))

        # Downstream: last_concept+1 through EOS-1 (real tokens only, not PAD)
        last_subj = self._subj_positions[-1] if self._subj_positions else 0
        if self._subj_positions and self._eos_pos > 0:
            self._downstream_positions = [
                p for p in range(last_subj + 1, self._eos_pos)
                if ids[p].item() != pad_id
            ]
        else:
            self._downstream_positions = []

        print(f"  [T5Hook] upstream={self._upstream_positions}  "
              f"subject={self._subj_positions}  "
              f"downstream={self._downstream_positions}  "
              f"EOS={self._eos_pos}  "
              f"theta_mode={theta_mode}  recon={recon_mode}")

    def _get_theta(self, pos: int, region: str) -> float:
        if self.theta_mode == 'flat' or region == 'subject':
            return self.theta
        sep = self.src_anchors.sep
        if sep is None:
            return self.theta
        sep_p = float(sep[pos])
        if self.theta_mode == 'threshold':
            return self.theta if sep_p > self.sep_threshold else 0.0
        # proportional - both upstream and downstream use concept_pos as ref
        # (symmetric contamination -> same decay for both directions)
        if region in ('upstream', 'downstream'):
            cp    = self.src_anchors.concept_pos
            ref   = float(sep[cp]) if (cp is not None and cp >= 0) else sep_p
            denom = self.t5_decay * ref
        else:  # eos
            ep    = self.src_anchors.eot_pos
            ref   = float(sep[ep]) if (ep is not None and ep >= 0) else sep_p
            denom = self.t5_decay * ref
        return self.theta * min(sep_p / denom, 1.0) if denom >= 1e-6 else self.theta

    def _find_subj(self, input_ids):
        n    = len(self.concept_ids)
        cids = torch.tensor(self.concept_ids, device=input_ids.device)
        for start in range(len(input_ids) - n + 1):
            if (input_ids[start:start + n] == cids).all():
                return list(range(start, start + n))
        return []

    def __call__(self, module, inputs, output):
        input_ids = inputs[0]
        if hasattr(output, 'last_hidden_state'):
            hidden = output.last_hidden_state.clone(); is_nt = True
        else:
            hidden = output[0].clone(); is_nt = False

        mu_src_subj = self.src_anchors.mu_subject
        mu_tgt_subj = self.tgt_anchors.mu_subject if self.tgt_anchors else None
        mu_src_eos  = self.src_anchors.mu_eot
        mu_tgt_eos  = self.tgt_anchors.mu_eot  if self.tgt_anchors else None

        for b in range(hidden.shape[0]):
            ids      = input_ids[b].cpu()
            subj_pos = self._find_subj(ids)

            # Upstream - bidirectionally contaminated
            if self.edit_upstream:
                first = subj_pos[0] if subj_pos else 0
                for pos in range(0, first):
                    tp = self._get_theta(pos, 'upstream')
                    if tp < 1e-8: continue
                    mag = hidden[b, pos].norm()
                    mu_s = self.src_anchors.mu_co_full[pos]
                    mu_t = (self.tgt_anchors.mu_co_full[pos]
                            if self.tgt_anchors is not None else None)
                    hidden[b, pos] = apply_edit_unit(
                        F.normalize(hidden[b, pos], dim=-1),
                        mu_s, mu_t, tp,
                        self.edit_type, self.recon_mode, self.device) * mag

            # Subject
            for pos in subj_pos:
                mag = hidden[b, pos].norm()
                hidden[b, pos] = apply_edit_unit(
                    F.normalize(hidden[b, pos], dim=-1),
                    mu_src_subj, mu_tgt_subj,
                    self._get_theta(pos, 'subject'),
                    self.edit_type, self.recon_mode, self.device) * mag

            # Downstream - bidirectionally contaminated
            if self.edit_downstream:
                last = subj_pos[-1] if subj_pos else 0
                for pos in self._downstream_positions:
                    if pos <= last: continue
                    tp = self._get_theta(pos, 'downstream')
                    if tp < 1e-8: continue
                    mag = hidden[b, pos].norm()
                    mu_s = self.src_anchors.mu_co_full[pos]
                    mu_t = (self.tgt_anchors.mu_co_full[pos]
                            if self.tgt_anchors is not None else None)
                    hidden[b, pos] = apply_edit_unit(
                        F.normalize(hidden[b, pos], dim=-1),
                        mu_s, mu_t, tp,
                        self.edit_type, self.recon_mode, self.device) * mag

            # EOS - bidirectional global summary
            if self.edit_eos and self._eos_pos >= 0:
                mag = hidden[b, self._eos_pos].norm()
                hidden[b, self._eos_pos] = apply_edit_unit(
                    F.normalize(hidden[b, self._eos_pos], dim=-1),
                    mu_src_eos, mu_tgt_eos,
                    self._get_theta(self._eos_pos, 'eos'),
                    self.edit_type, self.recon_mode, self.device) * mag

        if is_nt:
            output.last_hidden_state = hidden; return output
        return (hidden,) + output[1:]


# Generation utilities

def _match_cfg(uncond: torch.Tensor, cond: torch.Tensor, ref_batch: int) -> torch.Tensor:
    """
    Build a replacement tensor whose batch dim matches what the denoiser is
    already being handed. Pipelines stack [uncond, cond] when CFG is active and
    pass cond alone when it is not, so a pre-hook cannot assume either shape.
    """
    if ref_batch == uncond.shape[0] + cond.shape[0]:
        return torch.cat([uncond, cond], dim=0)
    return cond


def _gate_plan(name_to_step: dict, default_step: int) -> str:
    """One-line summary of which encoder is injected at which step."""
    return "  ".join(f"{k}@s{v}" for k, v in name_to_step.items()) + \
           f"   (default s{default_step})"


# --- SD1.5

def get_prompt_embeds_sd15(pipe, prompt: str, device: str) -> torch.Tensor:
    """Encode with whatever hooks are registered. Returns (2, 77, 768) CFG stack."""
    def _enc(text):
        tok = pipe.tokenizer(text, padding="max_length",
                             max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").to(device)
        return pipe.text_encoder(tok.input_ids).last_hidden_state
    return torch.cat([_enc(""), _enc(prompt)], dim=0)


@torch.no_grad()
def generate_image_sd15(pipe, prompt: str, seed: int,
                        n_steps: int, guidance: float, device: str) -> Image.Image:
    generator = torch.Generator(device).manual_seed(seed)
    return pipe(prompt, num_inference_steps=n_steps,
                guidance_scale=guidance, generator=generator).images[0]


@torch.no_grad()
def generate_image_sd15_step_gated(
        pipe, seed: int,
        embeds_unedited: torch.Tensor, embeds_edited: torch.Tensor,
        edit_start_step: int, n_steps: int, guidance: float,
        device: str) -> Image.Image:
    """
    Manual denoising loop. Exact step index - no hook counting.
    Steps [0, edit_start_step) -> embeds_unedited
    Steps [edit_start_step, T) -> embeds_edited
    """
    scheduler = pipe.scheduler
    scheduler.set_timesteps(n_steps, device=device)
    generator = torch.Generator(device).manual_seed(seed)
    latents   = torch.randn(
        (1, pipe.unet.config.in_channels,
         pipe.unet.config.sample_size,
         pipe.unet.config.sample_size),
        generator=generator, device=device,
        dtype=embeds_unedited.dtype) * scheduler.init_noise_sigma
    eu = embeds_unedited.to(device)
    ee = embeds_edited.to(device)
    for i, t in enumerate(scheduler.timesteps):
        embeds       = eu if i < edit_start_step else ee
        latent_input = scheduler.scale_model_input(torch.cat([latents] * 2), t)
        noise_pred   = pipe.unet(latent_input, t, encoder_hidden_states=embeds).sample
        nu, nc       = noise_pred.chunk(2)
        noise_pred   = nu + guidance * (nc - nu)
        latents      = scheduler.step(noise_pred, t, latents).prev_sample
    latents = latents / pipe.vae.config.scaling_factor
    image   = pipe.vae.decode(latents).sample
    image   = (image / 2 + 0.5).clamp(0, 1)
    return Image.fromarray(
        (image.squeeze(0).permute(1, 2, 0).cpu().float().numpy() * 255
         ).round().astype('uint8'))


# --- SDXL

def _encode_sdxl_prompt(pipe, prompt: str, hook_l, hook_g,
                         src_pooled, tgt_pooled,
                         theta: float, edit_type: str, recon_mode: str,
                         edit_pooled: bool, device: str, guidance: float) -> Tuple:
    """Sequence hooks live only for the duration of this encode_prompt call."""
    handles = []
    if hook_l is not None: handles.append(pipe.text_encoder.register_forward_hook(hook_l))
    if hook_g is not None: handles.append(pipe.text_encoder_2.register_forward_hook(hook_g))
    try:
        pe, neg_pe, pool, neg_pool = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=guidance > 1,
            negative_prompt=None)          # was "" - SDXL zeros the uncond when None
    finally:
        for h in handles: h.remove()
    if edit_pooled and src_pooled is not None:
        pool = edit_pooled_vector(pool, src_pooled, tgt_pooled,
                                   theta, edit_type, recon_mode, device)
    return pe, neg_pe, pool, neg_pool


@torch.no_grad()
def generate_image_sdxl(pipe, prompt: str, hook_l, hook_g,
                         src_pooled, tgt_pooled,
                         theta: float, edit_type: str, recon_mode: str,
                         edit_pooled: bool, seed: int, n_steps: int,
                         guidance: float, device: str,
                         img_size: int = 1024) -> Image.Image:
    """edit_start_step == 0 path: edited embeds used for the whole trajectory."""
    generator = torch.Generator(device).manual_seed(seed)
    pe, neg_pe, pool, neg_pool = _encode_sdxl_prompt(
        pipe, prompt, hook_l, hook_g, src_pooled, tgt_pooled,
        theta, edit_type, recon_mode, edit_pooled, device, guidance)
    return pipe(prompt_embeds=pe.to(device),
                negative_prompt_embeds=neg_pe.to(device),
                pooled_prompt_embeds=pool.to(device),
                negative_pooled_prompt_embeds=neg_pool.to(device),
                num_inference_steps=n_steps, guidance_scale=guidance,
                generator=generator, height=img_size, width=img_size).images[0]


@torch.no_grad()
def generate_image_sdxl_step_gated(
        pipe, prompt: str, hook_l, hook_g, src_pooled, tgt_pooled,
        theta: float, edit_type: str, recon_mode: str, edit_pooled: bool,
        edit_start_step: int, seed: int, n_steps: int, guidance: float,
        device: str, img_size: int = 1024,
        start_clip_l: Optional[int] = None,
        start_clip_g: Optional[int] = None,
        d_clip_l: int = 768) -> Image.Image:
    """
    SDXL generation with the edit switched on at a given step, per encoder.
    """
    k_l = edit_start_step if start_clip_l is None else start_clip_l
    k_g = edit_start_step if start_clip_g is None else start_clip_g
    print(f"  [gate:sdxl] {_gate_plan({'clip-l': k_l, 'clip-g+pooled': k_g}, edit_start_step)}")

    generator = torch.Generator(device=device).manual_seed(seed)

    pe_u, neg_pe_u, pool_u, neg_pool_u = _encode_sdxl_prompt(
        pipe, prompt, None, None, None, None,
        0.0, edit_type, recon_mode, False, device, guidance)
    pe_e, neg_pe_e, pool_e, neg_pool_e = _encode_sdxl_prompt(
        pipe, prompt, hook_l, hook_g, src_pooled, tgt_pooled,
        theta, edit_type, recon_mode, edit_pooled, device, guidance)

    dt      = next(pipe.unet.parameters()).dtype
    hs_neg  = neg_pe_u.to(device=device, dtype=dt)
    hs_u    = pe_u.to(device=device, dtype=dt)
    hs_e    = pe_e.to(device=device, dtype=dt)
    pl_neg  = neg_pool_u.to(device=device, dtype=dt)
    pl_u    = pool_u.to(device=device, dtype=dt)
    pl_e    = pool_e.to(device=device, dtype=dt)

    same_k  = (k_l == k_g)

    def _seq(step):
        if same_k:
            return hs_e if step >= k_l else hs_u
        l = (hs_e if step >= k_l else hs_u)[..., :d_clip_l]
        g = (hs_e if step >= k_g else hs_u)[..., d_clip_l:]
        return torch.cat([l, g], dim=-1)

    counter = [0]

    def unet_hook(module, args, kwargs):
        step = counter[0]; counter[0] += 1

        cur = kwargs.get('encoder_hidden_states')
        if cur is None and len(args) >= 3:
            cur = args[2]
        if cur is not None:
            hs = _match_cfg(hs_neg, _seq(step), cur.shape[0])
            if kwargs.get('encoder_hidden_states') is not None:
                kwargs['encoder_hidden_states'] = hs
            elif len(args) >= 3:
                args = (args[0], args[1], hs) + args[3:]

        ack = kwargs.get('added_cond_kwargs')
        if isinstance(ack, dict) and ack.get('text_embeds') is not None:
            ref = ack['text_embeds'].shape[0]
            ack = dict(ack)
            ack['text_embeds'] = _match_cfg(
                pl_neg, pl_e if step >= k_g else pl_u, ref)
            kwargs['added_cond_kwargs'] = ack

        return args, kwargs

    handle = pipe.unet.register_forward_pre_hook(unet_hook, with_kwargs=True)
    try:
        img = pipe(prompt_embeds=pe_u, negative_prompt_embeds=neg_pe_u,
                   pooled_prompt_embeds=pool_u,
                   negative_pooled_prompt_embeds=neg_pool_u,
                   num_inference_steps=n_steps, guidance_scale=guidance,
                   generator=generator, height=img_size, width=img_size).images[0]
    finally:
        handle.remove()
    return img




# --- SD3 / SD3.5

def _encode_sd35_prompt(pipe, prompt: str, t5_hook, cl_seq_hook, cg_seq_hook,
                         src_cl, tgt_cl, src_cg, tgt_cg,
                         theta: float, edit_type: str, recon_mode: str,
                         edit_clip_l_pool: bool, edit_clip_g_pool: bool,
                         device: str, guidance: float,
                         max_sequence_length: int = 256) -> Tuple:
    """
    Encode an SD3 prompt, optionally with T5 / CLIP sequence hooks and pooled
    edits.
    prompt_embeds = [pad([CLIP-L seq | CLIP-G seq], 4096) ; T5 seq] (token axis)
    pooled_embeds = [CLIP-L pooled (768) | CLIP-G pooled (1280)]
    """
    handles = []
    if t5_hook is not None:
        handles.append(pipe.text_encoder_3.register_forward_hook(t5_hook))
    if cl_seq_hook is not None:
        handles.append(pipe.text_encoder.register_forward_hook(cl_seq_hook))
    if cg_seq_hook is not None:
        handles.append(pipe.text_encoder_2.register_forward_hook(cg_seq_hook))
    try:
        pe, neg_pe, pool, neg_pool = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None,
            device=device, num_images_per_prompt=1,
            do_classifier_free_guidance=guidance > 1, negative_prompt=None,
            max_sequence_length=max_sequence_length)
    finally:
        for h in handles: h.remove()

    if edit_clip_l_pool or edit_clip_g_pool:
        d_total = pool.shape[-1]
        d_l     = src_cl.mu_pooled.shape[0] if src_cl is not None else 768
        d_g     = d_total - d_l
        if d_g <= 0:
            raise ValueError(
                f"pooled width {d_total} minus CLIP-L width {d_l} left {d_g}. "
                "Check that the pooled anchors came from the right encoder.")
        pl = pool[:, :d_l].to(device)
        pg = pool[:, d_l:].to(device)
        if edit_clip_l_pool and src_cl is not None:
            pl = edit_pooled_vector(pl, src_cl, tgt_cl, theta, edit_type,
                                     recon_mode, device)
        if edit_clip_g_pool and src_cg is not None:
            pg = edit_pooled_vector(pg, src_cg, tgt_cg, theta, edit_type,
                                     recon_mode, device)
        pool = torch.cat([pl, pg], dim=-1)
        assert pool.shape[-1] == d_total, (pool.shape, d_total)
    return pe, neg_pe, pool, neg_pool


@torch.no_grad()
def generate_image_sd35(pipe, prompt: str, t5_hook, cl_seq_hook, cg_seq_hook,
                         src_cl, tgt_cl, src_cg, tgt_cg,
                         theta: float, edit_type: str, recon_mode: str,
                         edit_clip_l_pool: bool, edit_clip_g_pool: bool,
                         seed: int, n_steps: int, guidance: float,
                         device: str, img_size: int = 1024,
                         max_sequence_length: int = 256) -> Image.Image:
    generator = torch.Generator(device).manual_seed(seed)
    pe, neg_pe, pool, neg_pool = _encode_sd35_prompt(
        pipe, prompt, t5_hook, cl_seq_hook, cg_seq_hook,
        src_cl, tgt_cl, src_cg, tgt_cg,
        theta, edit_type, recon_mode,
        edit_clip_l_pool, edit_clip_g_pool, device, guidance,
        max_sequence_length)
    return pipe(prompt_embeds=pe, negative_prompt_embeds=neg_pe,
                pooled_prompt_embeds=pool,
                negative_pooled_prompt_embeds=neg_pool,
                num_inference_steps=n_steps, guidance_scale=guidance,
                generator=generator, height=img_size, width=img_size).images[0]


@torch.no_grad()
def generate_image_sd35_step_gated(
        pipe, prompt: str, t5_hook, cl_seq_hook, cg_seq_hook,
        src_cl, tgt_cl, src_cg, tgt_cg,
        theta: float, edit_type: str, recon_mode: str,
        edit_clip_l_pool: bool, edit_clip_g_pool: bool,
        edit_t5: bool, edit_start_step: int,
        seed: int, n_steps: int, guidance: float,
        device: str, img_size: int = 1024,
        max_sequence_length: int = 256,
        start_clip_l: Optional[int] = None,
        start_clip_g: Optional[int] = None,
        start_t5: Optional[int] = None,
        d_clip_l_seq: int = 768, d_clip_g_seq: int = 1280,
        d_clip_l_pool: int = 768) -> Image.Image:
    """
    SD3 generation with the edit switched on at a given step, per encoder.

    encoder_hidden_states:
        rows [0, 77)     CLIP block: features [0, 768) CLIP-L, [768, 2048)
                         CLIP-G, [2048, 4096) zero padding
        rows [77, 77+L)  T5
    pooled_projections: [0, 768) CLIP-L, [768, 2048) CLIP-G
    """
    k_l = edit_start_step if start_clip_l is None else start_clip_l
    k_g = edit_start_step if start_clip_g is None else start_clip_g
    k_t = edit_start_step if start_t5     is None else start_t5
    print(f"  [gate:sd3] {_gate_plan({'clip-l': k_l, 'clip-g': k_g, 't5': k_t}, edit_start_step)}")

    generator = torch.Generator(device).manual_seed(seed)
    dt        = next(pipe.transformer.parameters()).dtype

    pe_u, neg_pe_u, pool_u, neg_pool_u = _encode_sd35_prompt(
        pipe, prompt, None, None, None, None, None, None, None,
        0.0, edit_type, recon_mode, False, False, device, guidance,
        max_sequence_length)

    _t5 = t5_hook if edit_t5 else None
    pe_e, neg_pe_e, pool_e, neg_pool_e = _encode_sd35_prompt(
        pipe, prompt, _t5, cl_seq_hook, cg_seq_hook,
        src_cl, tgt_cl, src_cg, tgt_cg,
        theta, edit_type, recon_mode,
        edit_clip_l_pool, edit_clip_g_pool, device, guidance,
        max_sequence_length)

    hs_neg  = neg_pe_u.to(device=device, dtype=dt)
    hs_u    = pe_u.to(device=device, dtype=dt)
    hs_e    = pe_e.to(device=device, dtype=dt)
    pl_neg  = neg_pool_u.to(device=device, dtype=dt)
    pl_u    = pool_u.to(device=device, dtype=dt)
    pl_e    = pool_e.to(device=device, dtype=dt)

    # CLIP rows precede T5 rows; derive the boundary rather than assuming 77.
    n_clip = hs_u.shape[1] - max_sequence_length
    if n_clip <= 0:
        raise ValueError(
            f"sequence length {hs_u.shape[1]} is not longer than "
            f"max_sequence_length {max_sequence_length}; cannot locate the "
            "CLIP/T5 boundary.")
    g_end   = d_clip_l_seq + d_clip_g_seq
    same_k  = (k_l == k_g == k_t)

    def _seq(step):
        if same_k:
            return hs_e if step >= k_l else hs_u
        s_l = hs_e if step >= k_l else hs_u
        s_g = hs_e if step >= k_g else hs_u
        s_t = hs_e if step >= k_t else hs_u
        clip = torch.cat([
            s_l[:, :n_clip, :d_clip_l_seq],
            s_g[:, :n_clip, d_clip_l_seq:g_end],
            hs_u[:, :n_clip, g_end:],          # zero padding, identical either way
        ], dim=-1)
        return torch.cat([clip, s_t[:, n_clip:, :]], dim=-2)

    def _pool(step):
        if k_l == k_g:
            return pl_e if step >= k_l else pl_u
        return torch.cat([
            (pl_e if step >= k_l else pl_u)[:, :d_clip_l_pool],
            (pl_e if step >= k_g else pl_u)[:, d_clip_l_pool:],
        ], dim=-1)

    counter = [0]

    def transformer_hook(module, args, kwargs):
        step = counter[0]; counter[0] += 1
        cur = kwargs.get('encoder_hidden_states')
        if cur is not None:
            kwargs['encoder_hidden_states'] = _match_cfg(hs_neg, _seq(step), cur.shape[0])
        curp = kwargs.get('pooled_projections')
        if curp is not None:
            kwargs['pooled_projections'] = _match_cfg(pl_neg, _pool(step), curp.shape[0])
        return args, kwargs

    handle = pipe.transformer.register_forward_pre_hook(transformer_hook, with_kwargs=True)
    try:
        img = pipe(prompt_embeds=pe_u, negative_prompt_embeds=neg_pe_u,
                   pooled_prompt_embeds=pool_u,
                   negative_pooled_prompt_embeds=neg_pool_u,
                   num_inference_steps=n_steps, guidance_scale=guidance,
                   generator=generator, height=img_size, width=img_size).images[0]
    finally:
        handle.remove()
    return img




# --- Flux

def _encode_flux_prompt(pipe, prompt: str, t5_hook,
                         src_cl, tgt_cl,
                         theta: float, edit_type: str, recon_mode: str,
                         edit_clip_l_pool: bool, device: str,
                         max_sequence_length: int = 512) -> Tuple:
    """
    Returns (prompt_embeds, pooled_embeds, text_ids).
    prompt_embeds = T5 sequence (1, max_sequence_length, 4096)
    pooled_embeds = CLIP-L pooler_output (1, 768)

    max_sequence_length is forwarded so the sequence length here always matches
    the length the T5 anchors and hook positions were computed at.
    """
    handles = []
    if t5_hook is not None:
        handles.append(pipe.text_encoder_2.register_forward_hook(t5_hook))
    try:
        pe, pool, text_ids = pipe.encode_prompt(
            prompt=prompt, prompt_2=None,
            device=device, num_images_per_prompt=1,
            max_sequence_length=max_sequence_length)
    finally:
        for h in handles: h.remove()
    if edit_clip_l_pool and src_cl is not None:
        pool = edit_pooled_vector(pool, src_cl, tgt_cl,
                                   theta, edit_type, recon_mode, device)
    return pe, pool, text_ids


@torch.no_grad()
def generate_image_flux(pipe, prompt: str, t5_hook,
                         src_cl, tgt_cl,
                         theta: float, edit_type: str, recon_mode: str,
                         edit_clip_l_pool: bool, seed: int, n_steps: int,
                         device: str, img_size: int = 1024,
                         guidance: float = 0.0,
                         max_sequence_length: int = 512) -> Image.Image:
    generator = torch.Generator(device).manual_seed(seed)
    pe, pool, text_ids = _encode_flux_prompt(
        pipe, prompt, t5_hook, src_cl, tgt_cl,
        theta, edit_type, recon_mode, edit_clip_l_pool, device,
        max_sequence_length)
    return pipe(prompt_embeds=pe, pooled_prompt_embeds=pool,
                num_inference_steps=n_steps, guidance_scale=guidance,
                generator=generator, height=img_size, width=img_size).images[0]


@torch.no_grad()
def generate_image_flux_step_gated(
        pipe, prompt: str, t5_hook,
        src_cl, tgt_cl,
        theta: float, edit_type: str, recon_mode: str,
        edit_clip_l_pool: bool, edit_t5: bool,
        edit_start_step: int, seed: int, n_steps: int,
        device: str, img_size: int = 1024,
        guidance: float = 0.0,
        max_sequence_length: int = 512,
        start_clip_l: Optional[int] = None,
        start_t5: Optional[int] = None) -> Image.Image:
    """
    Flux generation with the edit switched on at a given step, per encoder.

    T5 (encoder_hidden_states, start_t5) and CLIP-L pooled (pooled_projections,
    start_clip_l) are already separate tensors, so each is chosen per step. Flux
    never runs a CFG batch, so the transformer always sees batch size 1.
    """
    k_c = edit_start_step if start_clip_l is None else start_clip_l
    k_t = edit_start_step if start_t5     is None else start_t5
    print(f"  [gate:flux] {_gate_plan({'clip-l pooled': k_c, 't5': k_t}, edit_start_step)}")

    generator = torch.Generator(device).manual_seed(seed)
    dt        = next(pipe.transformer.parameters()).dtype

    pe_u, pool_u, _ = _encode_flux_prompt(
        pipe, prompt, None, None, None,
        0.0, edit_type, recon_mode, False, device, max_sequence_length)

    _t5 = t5_hook if edit_t5 else None
    pe_e, pool_e, _ = _encode_flux_prompt(
        pipe, prompt, _t5, src_cl, tgt_cl,
        theta, edit_type, recon_mode, edit_clip_l_pool, device,
        max_sequence_length)

    hs_u = pe_u.to(device=device, dtype=dt)
    hs_e = pe_e.to(device=device, dtype=dt)
    pl_u = pool_u.to(device=device, dtype=dt)
    pl_e = pool_e.to(device=device, dtype=dt)

    counter = [0]

    def transformer_hook(module, args, kwargs):
        step = counter[0]; counter[0] += 1
        if kwargs.get('encoder_hidden_states') is not None:
            kwargs['encoder_hidden_states'] = hs_e if step >= k_t else hs_u
        if kwargs.get('pooled_projections') is not None:
            kwargs['pooled_projections'] = pl_e if step >= k_c else pl_u
        return args, kwargs

    handle = pipe.transformer.register_forward_pre_hook(transformer_hook, with_kwargs=True)
    try:
        img = pipe(prompt_embeds=pe_u, pooled_prompt_embeds=pool_u,
                   num_inference_steps=n_steps, guidance_scale=guidance,
                   generator=generator, height=img_size, width=img_size).images[0]
    finally:
        handle.remove()
    return img




# Strip utility

def make_strip(images: List[Image.Image], labels: List[str],
               title: str) -> Image.Image:
    W, H  = images[0].size
    n     = len(images)
    strip = Image.new('RGB', (W * n, H + 30), (240, 240, 240))
    draw  = ImageDraw.Draw(strip)
    for i, (img, label) in enumerate(zip(images, labels)):
        strip.paste(img, (i * W, 30))
        draw.text((i * W + 4, 5), label, fill=(30, 30, 30))
    draw.text((4, 5), title[:60], fill=(30, 30, 30))
    return strip


# Argument parser

MODEL_FAMILY = {
    'sd15': 'sd15', 'sdxl': 'sdxl', 'sd35': 'sd35',
    'flux': 'flux', 'flux_schnell': 'flux', 'flux_dev': 'flux',
}

# Resolved only when the user does not pass an explicit value.
DEFAULT_STEPS = {
    'sd15': 50, 'sdxl': 50, 'sd35': 28,
    'flux': 4, 'flux_schnell': 4, 'flux_dev': 28,
}
DEFAULT_GUIDANCE = {
    'sd15': 7.5, 'sdxl': 7.5, 'sd35': 7.0,
    'flux': 0.0, 'flux_schnell': 0.0, 'flux_dev': 3.5,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="HEART-S: training-free subject control")

    p.add_argument('--model', required=True,
                   choices=['sd15', 'sdxl', 'sd35',
                            'flux', 'flux_schnell', 'flux_dev'],
                   help="'flux' is an alias for 'flux_schnell'. schnell and dev "
                        "differ in step count and guidance, so they are separate "
                        "choices rather than one branch.")
    p.add_argument('--sd15_path', default=None)
    p.add_argument('--sdxl_path', default=None)
    p.add_argument('--sd35_path', default=None)
    p.add_argument('--flux_path', default=None,
                   help='Checkpoint for whichever Flux variant --model selects.')
    p.add_argument('--device',    default='cuda:0')

    p.add_argument('--prompt',      required=True)
    p.add_argument('--src_concept', required=True)
    p.add_argument('--tgt_concept', default=None)
    p.add_argument('--edit_type',   choices=['swap', 'erase'], default='swap')

    p.add_argument('--theta',        type=float, default=1.0)
    p.add_argument('--theta_sweep',  action='store_true')
    p.add_argument('--theta_values', default='0,0.25,0.5,0.75,1.0')
    p.add_argument('--theta_max',    type=float, default=None,
                   help='If set, overrides theta_values with a linear sweep '
                        '0,0.25,0.5,0.75,1.0 scaled to this max. '
                        'e.g. --theta_max 2.0 -> 0,0.5,1.0,1.5,2.0. '
                        'Useful for pooled/T5 edits where theta>1 may be needed.')
    p.add_argument('--recon_mode',   default='geo_rotate',
                   choices=['geo_rotate', 'geodesic'])

    p.add_argument('--subj_anchor_mode', default='varied',
                   choices=['varied', 'concept_only'])
    p.add_argument('--eot_anchor_mode',  default='varied',
                   choices=['varied', 'concept_only'])

    p.add_argument('--theta_mode',       default='flat',
                   choices=['flat', 'proportional', 'threshold'],
                   help='Applies to SD1.5 and to SDXL / SD3 CLIP sequence hooks.')
    p.add_argument('--sep_threshold',    type=float, default=5.0)
    p.add_argument('--downstream_decay', type=float, default=1.0)
    p.add_argument('--eot_pad_decay',    type=float, default=1.0)

    p.add_argument('--edit_eot',        action='store_true', default=True)
    p.add_argument('--no_edit_eot',     action='store_false', dest='edit_eot')
    p.add_argument('--edit_downstream', action='store_true',
                   help='No-op when the concept is the last real token: the '
                        'downstream range is then empty.')
    p.add_argument('--edit_upstream',   action='store_true',
                   help='CLIP is causal, so upstream separation is exactly 0 and '
                        'proportional theta yields no rotation. Kept as a '
                        'positive control for the contamination claim.')
    p.add_argument('--pad_frac',        type=float, default=1.0)
    p.add_argument('--pad_ablation',    action='store_true')

    # SDXL
    p.add_argument('--edit_clip_l',   action='store_true')
    p.add_argument('--edit_clip_g',   action='store_true')
    p.add_argument('--edit_pooled',   action='store_true')
    p.add_argument('--theta_g',       type=float, default=None,
                   help='Pin CLIP-G to a fixed theta. Left unset, CLIP-G tracks '
                        'the swept theta so --theta_sweep stays joint.')
    p.add_argument('--img_size_sdxl', type=int,   default=1024)

    # SD3 / Flux
    p.add_argument('--edit_clip_l_pool', action='store_true')
    p.add_argument('--edit_clip_g_pool', action='store_true')
    p.add_argument('--edit_clip_l_seq',  action='store_true',
                   help='SD3: edit CLIP-L sequence (hidden_states[-2]) via a hook '
                        'on text_encoder. Lets CLIP-L be isolated from CLIP-G.')
    p.add_argument('--edit_clip_g_seq',  action='store_true',
                   help='SD3: edit CLIP-G sequence (hidden_states[-2]) via a hook '
                        'on text_encoder_2, before encode_prompt concatenates it '
                        'with the CLIP-L and T5 sequences.')
    p.add_argument('--edit_t5',          action='store_true')
    p.add_argument('--t5_edit_upstream',   action='store_true',
                   help='T5: edit upstream tokens. T5 is bidirectional so '
                        'upstream IS contaminated, unlike CLIP.')
    p.add_argument('--t5_edit_downstream', action='store_true')
    p.add_argument('--t5_edit_eos',        action='store_true')
    p.add_argument('--t5_theta_mode',      default='flat',
                   choices=['flat', 'proportional', 'threshold'])
    p.add_argument('--t5_decay',           type=float, default=1.0)
    p.add_argument('--t5_max_length',    type=int, default=256,
                   help='Forwarded to encode_prompt, so anchors, hook positions '
                        'and generation all tokenize at one length. SD3 uses this '
                        'value directly; Flux raises it to at least 512.')
    p.add_argument('--img_size_sd35',    type=int, default=1024)
    p.add_argument('--img_size_flux',    type=int, default=1024)
    p.add_argument('--flux_guidance',    type=float, default=None,
                   help='Override Flux guidance. Defaults: schnell 0.0, dev 3.5.')

    # Step gating
    p.add_argument('--edit_start_step', type=int, default=0,
                   help='Global injection step. Per-encoder flags below override '
                        'it for individual encoders.')
    p.add_argument('--step_ablation',   action='store_true',
                   help='Sweep edit_start_step over [0,1,2,3,4,5,10,15,20,25,30,40], '
                        'dropping any value >= num_inference_steps.')


    p.add_argument('--start_step_clip_l', type=int, default=None,
                   help='Injection step for CLIP-L. Defaults to --edit_start_step.')
    p.add_argument('--start_step_clip_g', type=int, default=None,
                   help='Injection step for CLIP-G (sequence and pooled). '
                        'Defaults to --edit_start_step.')
    p.add_argument('--start_step_t5',     type=int, default=None,
                   help='Injection step for T5. Defaults to --edit_start_step.')

    p.add_argument('--seed',                type=int,   default=42)
    p.add_argument('--n_seeds',             type=int,   default=1)
    p.add_argument('--num_inference_steps', type=int,   default=None,
                   help='Default depends on --model: 50 for SD1.5/SDXL/SD3, '
                        '4 for flux_schnell, 28 for flux_dev.')
    p.add_argument('--guidance_scale',      type=float, default=None,
                   help='Default depends on --model: 7.5 for SD1.5/SDXL/SD3, '
                        '0.0 for flux_schnell, 3.5 for flux_dev.')
    p.add_argument('--n_anchor_prompts',    type=int,   default=50)
    p.add_argument('--output_dir',          default='./outputs/heart_s')

    return resolve_args(p.parse_args())


def resolve_args(args):
    """Fill model-dependent defaults and fail loudly on a missing checkpoint."""
    args.family = MODEL_FAMILY[args.model]
    if args.family == 'flux':
        args.flux_variant = 'dev' if args.model == 'flux_dev' else 'schnell'
    else:
        args.flux_variant = None

    if args.num_inference_steps is None:
        args.num_inference_steps = DEFAULT_STEPS[args.model]
        print(f"[defaults] num_inference_steps -> {args.num_inference_steps} "
              f"({args.model})")
    if args.guidance_scale is None:
        args.guidance_scale = DEFAULT_GUIDANCE[args.model]
        print(f"[defaults] guidance_scale -> {args.guidance_scale} ({args.model})")

    if args.family == 'flux':
        if args.flux_guidance is not None:
            args.guidance_scale = args.flux_guidance
        if args.flux_variant == 'schnell' and args.guidance_scale != 0.0:
            print(f"[warn] flux_schnell is timestep-distilled and expects "
                  f"guidance_scale=0.0, got {args.guidance_scale}.")
        if args.flux_variant == 'dev' and args.guidance_scale <= 1.0:
            print(f"[warn] flux_dev expects embedded guidance around 3.5, got "
                  f"{args.guidance_scale}.")

    path_attr = {'sd15': 'sd15_path', 'sdxl': 'sdxl_path',
                 'sd35': 'sd35_path', 'flux': 'flux_path'}[args.family]
    if getattr(args, path_attr) is None:
        raise SystemExit(f"--{path_attr} is required for --model {args.model}")
    if not os.path.isdir(getattr(args, path_attr)):
        raise SystemExit(f"--{path_attr} does not exist: {getattr(args, path_attr)}")
    return args


# Main

def _make_step_loop(thetas, edit_start_steps, seeds, args, tgt_str,
                    gen_fn_start0, gen_fn_stepped, exp_name,
                    orig_fn, output_dir):
    """
    Shared step-ablation + theta-sweep loop for all models.

    gen_fn_start0(theta, seed)           -> Image  (edit_start=0, fast path)
    gen_fn_stepped(theta, seed, start)   -> Image  (edit_start>0, step-gated)
    orig_fn(seed)                        -> Image  (no edit)
    """
    for seed_val in seeds:
        img_orig = orig_fn(seed_val)
        img_orig.save(os.path.join(output_dir,
            f"{exp_name}_seed{seed_val}_original.png"))

        step_abl_imgs   = [img_orig]
        step_abl_labels = ["orig"]

        for edit_start in edit_start_steps:
            step_label    = f"s{edit_start:02d}"
            edited_images = [img_orig]
            edited_labels = ["theta=0.00"]

            for theta_val in thetas:
                if theta_val == 0.0: continue
                print(f"  theta={theta_val:.2f}  start={edit_start} ...")

                if edit_start == 0:
                    img = gen_fn_start0(theta_val, seed_val)
                else:
                    img = gen_fn_stepped(theta_val, seed_val, edit_start)

                fname = (f"{exp_name}_seed{seed_val}_{step_label}"
                         f"_theta{theta_val:.2f}.png")
                img.save(os.path.join(output_dir, fname))
                edited_images.append(img)
                edited_labels.append(f"theta={theta_val:.2f}")

                if abs(theta_val - 1.0) < 1e-6 and len(edit_start_steps) > 1:
                    step_abl_imgs.append(img)
                    step_abl_labels.append(f"s={edit_start}")

            if len(edited_images) > 1:
                strip = make_strip(edited_images, edited_labels,
                    f"{exp_name} {step_label} seed={seed_val}")
                strip.save(os.path.join(output_dir,
                    f"{exp_name}_seed{seed_val}_{step_label}_strip.png"))
                print(f"  Saved: ..._{step_label}_strip.png")

        if len(edit_start_steps) > 1 and len(step_abl_imgs) > 1:
            comp = make_strip(step_abl_imgs, step_abl_labels,
                f"{exp_name} theta=1.0 step ablation seed={seed_val}")
            comp.save(os.path.join(output_dir,
                f"{exp_name}_seed{seed_val}_step_ablation_comparison.png"))
            print(f"  Step ablation strip saved.")


def _resolve_step_grid(args):
    """Step-ablation values at or beyond the trajectory length are meaningless."""
    if not args.step_ablation:
        return [args.edit_start_step]
    grid = [0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 40]
    keep = sorted({s for s in grid if s < args.num_inference_steps})
    dropped = [s for s in grid if s >= args.num_inference_steps]
    if dropped:
        print(f"[step_ablation] dropped {dropped} (>= num_inference_steps="
              f"{args.num_inference_steps}) -> running {keep}")
    return keep


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.tgt_concept is None and args.edit_type == 'swap':
        print("[Info] No --tgt_concept -> forcing erase.")
        args.edit_type = 'erase'

    thetas  = ([float(t) for t in args.theta_values.split(',')]
               if args.theta_sweep else [args.theta])
    if args.theta_max is not None:
        thetas = [round(args.theta_max * f, 4) for f in [0, 0.25, 0.5, 0.75, 1.0]]
        print(f"[theta_max] sweep overridden to: {thetas}")
    seeds   = list(range(args.n_seeds)) if args.n_seeds > 1 else [args.seed]
    tgt_str = args.tgt_concept if args.tgt_concept else "erased"

    edit_start_steps = _resolve_step_grid(args)

    # SD1.5
    if args.family == 'sd15':
        print(f"\nLoading SD1.5 from {args.sd15_path} ...")
        pipe = StableDiffusionPipeline.from_pretrained(
            args.sd15_path, torch_dtype=torch.float32,
            local_files_only=True, safety_checker=None).to(args.device)
        pipe.text_encoder.eval()

        src_ids = pipe.tokenizer.encode(args.src_concept, add_special_tokens=False)
        print(f"\nExtracting anchors (SD1.5) ...")
        src_anch = extract_anchors_clip_sequence(
            pipe.tokenizer, pipe.text_encoder,
            args.src_concept, args.device, args.prompt, args.src_concept,
            args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
            hidden_layer=0)
        tgt_anch = None
        if args.edit_type == 'swap' and args.tgt_concept:
            tgt_anch = extract_anchors_clip_sequence(
                pipe.tokenizer, pipe.text_encoder,
                args.tgt_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                hidden_layer=0)
            sp = find_concept_positions(pipe.tokenizer, args.prompt, args.src_concept)
            ep = find_eot_position(pipe.tokenizer, args.prompt)
            if sp and ep > 0:
                compute_separations(src_anch, tgt_anch, sp[0], ep)

        pad_fracs = [0.0, 0.25, 0.5, 0.75, 1.0] if args.pad_ablation else [args.pad_frac]

        us_tag  = "_upstream"   if args.edit_upstream   else ""
        ds_tag  = "_downstream" if args.edit_downstream else ""
        tm_tag  = f"_{args.theta_mode}" if args.theta_mode != 'flat' else ""
        sa_tag  = "_sc" if args.subj_anchor_mode != 'varied' else ""
        ea_tag  = "_ec" if args.eot_anchor_mode  != 'varied' else ""
        rm_tag  = "_geo" if args.recon_mode != 'geo_rotate' else ""
        st_tag  = f"_s{args.edit_start_step}" if (args.edit_start_step > 0
                                                    and not args.step_ablation) else ""
        exp_name = (f"iii{us_tag}{ds_tag}{tm_tag}{sa_tag}{ea_tag}"
                    f"{rm_tag}{st_tag}_{args.src_concept}_to_{tgt_str}")

        for seed_val in seeds:
            print(f"\n--- Seed {seed_val} ---")
            img_orig = generate_image_sd15(pipe, args.prompt, seed_val,
                args.num_inference_steps, args.guidance_scale, args.device)
            img_orig.save(os.path.join(args.output_dir,
                f"{exp_name}_seed{seed_val}_original.png"))

            embeds_unedited = get_prompt_embeds_sd15(pipe, args.prompt, args.device)

            for pad_frac in pad_fracs:
                pad_label = f"pad{int(pad_frac * 100):03d}"

                for edit_start in edit_start_steps:
                    step_label    = f"s{edit_start:02d}"
                    edited_images = [img_orig]
                    edited_labels = ["theta=0.00"]

                    for theta_val in thetas:
                        if theta_val == 0.0: continue
                        print(f"  pad={pad_frac:.2f}  start={edit_start}  "
                              f"theta={theta_val:.2f}")

                        hook = AblationHook(
                            pipe=pipe, prompt=args.prompt,
                            src_anchors=src_anch, tgt_anchors=tgt_anch,
                            src_concept_ids=src_ids,
                            edit_type=args.edit_type, theta=theta_val,
                            device=args.device, edit_eot=args.edit_eot,
                            pad_edit_frac=pad_frac,
                            edit_downstream=args.edit_downstream,
                            edit_upstream=args.edit_upstream,
                            theta_mode=args.theta_mode,
                            sep_threshold=args.sep_threshold,
                            downstream_decay=args.downstream_decay,
                            eot_pad_decay=args.eot_pad_decay,
                            recon_mode=args.recon_mode)

                        if edit_start == 0:
                            with hook:
                                img_e = generate_image_sd15(
                                    pipe, args.prompt, seed_val,
                                    args.num_inference_steps,
                                    args.guidance_scale, args.device)
                        else:
                            with hook:
                                embeds_edited = get_prompt_embeds_sd15(
                                    pipe, args.prompt, args.device)
                            img_e = generate_image_sd15_step_gated(
                                pipe, seed_val, embeds_unedited, embeds_edited,
                                edit_start, args.num_inference_steps,
                                args.guidance_scale, args.device)

                        img_e.save(os.path.join(args.output_dir,
                            f"{exp_name}_seed{seed_val}_{pad_label}"
                            f"_{step_label}_theta{theta_val:.2f}.png"))
                        edited_images.append(img_e)
                        edited_labels.append(f"theta={theta_val:.2f}")

                    make_strip(edited_images, edited_labels,
                        f"SD1.5 {args.src_concept}->{tgt_str} {pad_label} "
                        f"{step_label} s={seed_val}").save(
                        os.path.join(args.output_dir,
                            f"{exp_name}_seed{seed_val}_{pad_label}"
                            f"_{step_label}_strip.png"))

        print(f"\nDone. Results in: {args.output_dir}")
        return

    # SDXL
    if args.family == 'sdxl':
        from diffusers import StableDiffusionXLPipeline
        print(f"\nLoading SDXL from {args.sdxl_path} ...")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            args.sdxl_path, torch_dtype=torch.float16,
            local_files_only=True).to(args.device)
        pipe.text_encoder.eval(); pipe.text_encoder_2.eval()

        src_ids_l = pipe.tokenizer.encode(args.src_concept, add_special_tokens=False)
        src_ids_g = pipe.tokenizer_2.encode(args.src_concept, add_special_tokens=False)

        print(f"\nExtracting anchors (SDXL) ...")
        src_cl, tgt_cl = None, None
        if args.edit_clip_l:
            print(f"  CLIP-L source '{args.src_concept}':")
            src_cl = extract_anchors_clip_sequence(
                pipe.tokenizer, pipe.text_encoder,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                hidden_layer=-2)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-L target '{args.tgt_concept}':")
                tgt_cl = extract_anchors_clip_sequence(
                    pipe.tokenizer, pipe.text_encoder,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                    hidden_layer=-2)

        src_cg, tgt_cg = None, None
        if args.edit_clip_g:
            print(f"  CLIP-G source '{args.src_concept}':")
            src_cg = extract_anchors_clip_sequence(
                pipe.tokenizer_2, pipe.text_encoder_2,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                hidden_layer=-2)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-G target '{args.tgt_concept}':")
                tgt_cg = extract_anchors_clip_sequence(
                    pipe.tokenizer_2, pipe.text_encoder_2,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                    hidden_layer=-2)

        # Per-position separations, required by proportional / threshold theta.
        if args.theta_mode != 'flat' and args.edit_type == 'swap':
            ep_l = find_eot_position(pipe.tokenizer, args.prompt)
            sp_l = find_concept_positions(pipe.tokenizer, args.prompt, args.src_concept)
            if src_cl is not None and tgt_cl is not None and sp_l and ep_l > 0:
                print("\n  CLIP-L separations:")
                compute_separations(src_cl, tgt_cl, sp_l[0], ep_l)
            ep_g = find_eot_position(pipe.tokenizer_2, args.prompt)
            sp_g = find_concept_positions(pipe.tokenizer_2, args.prompt, args.src_concept)
            if src_cg is not None and tgt_cg is not None and sp_g and ep_g > 0:
                print("\n  CLIP-G separations:")
                compute_separations(src_cg, tgt_cg, sp_g[0], ep_g)

        def sdxl_pool_extractor(out):
            if hasattr(out, 'text_embeds') and out.text_embeds is not None:
                return out.text_embeds.squeeze(0).float()
            h = out[0]
            return h.squeeze(0).float() if h.ndim == 2 else h.squeeze(0)[0].float()

        src_pool, tgt_pool = None, None
        if args.edit_pooled:
            print(f"  CLIP-G pooled source '{args.src_concept}':")
            src_pool = extract_anchors_pooled(
                pipe.tokenizer_2, pipe.text_encoder_2,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.eot_anchor_mode,
                pooled_extractor=sdxl_pool_extractor)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-G pooled target '{args.tgt_concept}':")
                tgt_pool = extract_anchors_pooled(
                    pipe.tokenizer_2, pipe.text_encoder_2,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.eot_anchor_mode,
                    pooled_extractor=sdxl_pool_extractor)

        enc_tag = (("L" if args.edit_clip_l else "") +
                   ("G" if args.edit_clip_g else "") +
                   ("P" if args.edit_pooled  else "")) or "none"
        tm_tag  = f"_{args.theta_mode}" if args.theta_mode != 'flat' else ""
        exp_name = f"iii_sdxl_{enc_tag}{tm_tag}_{args.src_concept}_to_{tgt_str}"

        def _make_hooks(theta_val):
            # Resolve theta_g against the theta being swept, not args.theta, otherwise
            # CLIP-G stays fixed while CLIP-L sweeps.
            theta_g_cur = args.theta_g if args.theta_g is not None else theta_val

            hl = SDXLSequenceHook(
                args.prompt, pipe.tokenizer, src_cl, tgt_cl,
                src_ids_l, args.edit_type, theta_val, args.device,
                edit_eot=args.edit_eot, pad_edit_frac=args.pad_frac,
                edit_downstream=args.edit_downstream,
                edit_upstream=args.edit_upstream,
                recon_mode=args.recon_mode,
                theta_mode=args.theta_mode, sep_threshold=args.sep_threshold,
                downstream_decay=args.downstream_decay,
                eot_pad_decay=args.eot_pad_decay,
                eos_id=pipe.tokenizer.eos_token_id,
                pad_id=pipe.tokenizer.pad_token_id,
                name='clip-l',
            ) if args.edit_clip_l and src_cl is not None else None

            hg = SDXLSequenceHook(
                args.prompt, pipe.tokenizer_2, src_cg, tgt_cg,
                src_ids_g, args.edit_type, theta_g_cur, args.device,
                edit_eot=args.edit_eot, pad_edit_frac=args.pad_frac,
                edit_downstream=args.edit_downstream,
                edit_upstream=args.edit_upstream,
                recon_mode=args.recon_mode,
                theta_mode=args.theta_mode, sep_threshold=args.sep_threshold,
                downstream_decay=args.downstream_decay,
                eot_pad_decay=args.eot_pad_decay,
                eos_id=pipe.tokenizer_2.eos_token_id,
                pad_id=pipe.tokenizer_2.pad_token_id or 0,
                name='clip-g',
            ) if args.edit_clip_g and src_cg is not None else None
            return hl, hg

        def orig_fn(seed_val):
            return pipe(
                args.prompt, num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator(args.device).manual_seed(seed_val),
                height=args.img_size_sdxl, width=args.img_size_sdxl).images[0]

        def gen_start0(theta_val, seed_val):
            hl, hg = _make_hooks(theta_val)
            return generate_image_sdxl(
                pipe, args.prompt, hl, hg, src_pool, tgt_pool,
                theta_val, args.edit_type, args.recon_mode, args.edit_pooled,
                seed_val, args.num_inference_steps,
                args.guidance_scale, args.device, args.img_size_sdxl)

        d_clip_l_sdxl = getattr(pipe.text_encoder.config, 'hidden_size', 768)

        def gen_stepped(theta_val, seed_val, edit_start):
            hl, hg = _make_hooks(theta_val)
            return generate_image_sdxl_step_gated(
                pipe, args.prompt, hl, hg, src_pool, tgt_pool,
                theta_val, args.edit_type, args.recon_mode, args.edit_pooled,
                edit_start, seed_val, args.num_inference_steps,
                args.guidance_scale, args.device, args.img_size_sdxl,
                start_clip_l=args.start_step_clip_l,
                start_clip_g=args.start_step_clip_g,
                d_clip_l=d_clip_l_sdxl)

        _make_step_loop(thetas, edit_start_steps, seeds, args, tgt_str,
                        gen_start0, gen_stepped, exp_name, orig_fn, args.output_dir)
        print(f"\nDone. Results in: {args.output_dir}")
        return

    # SD3 / SD3.5
    if args.family == 'sd35':
        from diffusers import StableDiffusion3Pipeline
        print(f"\nLoading SD3 from {args.sd35_path} ...")
        pipe = StableDiffusion3Pipeline.from_pretrained(
            args.sd35_path, torch_dtype=torch.float16,
            local_files_only=True).to(args.device)

        t5_max = args.t5_max_length

        def pool_extractor(out):
            if hasattr(out, 'pooler_output') and out.pooler_output is not None:
                return out.pooler_output.squeeze(0).float()
            if hasattr(out, 'text_embeds') and out.text_embeds is not None:
                return out.text_embeds.squeeze(0).float()
            h = out[0]
            return h.squeeze(0).float() if h.ndim == 2 else h.squeeze(0)[0].float()

        print(f"\nExtracting anchors (SD3) ...")
        src_cl, tgt_cl = None, None
        if args.edit_clip_l_pool:
            print(f"  CLIP-L pooled source '{args.src_concept}':")
            src_cl = extract_anchors_pooled(
                pipe.tokenizer, pipe.text_encoder,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.eot_anchor_mode,
                pooled_extractor=pool_extractor)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-L pooled target '{args.tgt_concept}':")
                tgt_cl = extract_anchors_pooled(
                    pipe.tokenizer, pipe.text_encoder,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.eot_anchor_mode,
                    pooled_extractor=pool_extractor)

        src_cg, tgt_cg = None, None
        if args.edit_clip_g_pool:
            print(f"  CLIP-G pooled source '{args.src_concept}':")
            src_cg = extract_anchors_pooled(
                pipe.tokenizer_2, pipe.text_encoder_2,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.eot_anchor_mode,
                pooled_extractor=pool_extractor)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-G pooled target '{args.tgt_concept}':")
                tgt_cg = extract_anchors_pooled(
                    pipe.tokenizer_2, pipe.text_encoder_2,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.eot_anchor_mode,
                    pooled_extractor=pool_extractor)

        # CLIP-L sequence (hidden_states[-2]) - lets CLIP-L be isolated.
        src_cl_seq, tgt_cl_seq = None, None
        if args.edit_clip_l_seq:
            print(f"  CLIP-L sequence source '{args.src_concept}':")
            src_cl_seq = extract_anchors_clip_sequence(
                pipe.tokenizer, pipe.text_encoder,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                hidden_layer=-2)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-L sequence target '{args.tgt_concept}':")
                tgt_cl_seq = extract_anchors_clip_sequence(
                    pipe.tokenizer, pipe.text_encoder,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                    hidden_layer=-2)

        # CLIP-G sequence (hidden_states[-2]).
        src_cg_seq, tgt_cg_seq = None, None
        if args.edit_clip_g_seq:
            print(f"  CLIP-G sequence source '{args.src_concept}':")
            src_cg_seq = extract_anchors_clip_sequence(
                pipe.tokenizer_2, pipe.text_encoder_2,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                hidden_layer=-2)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-G sequence target '{args.tgt_concept}':")
                tgt_cg_seq = extract_anchors_clip_sequence(
                    pipe.tokenizer_2, pipe.text_encoder_2,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.subj_anchor_mode, args.eot_anchor_mode,
                    hidden_layer=-2)

        if args.theta_mode != 'flat' and args.edit_type == 'swap':
            if src_cl_seq is not None and tgt_cl_seq is not None:
                sp = find_concept_positions(pipe.tokenizer, args.prompt, args.src_concept)
                ep = find_eot_position(pipe.tokenizer, args.prompt)
                if sp and ep > 0:
                    print("\n  CLIP-L sequence separations:")
                    compute_separations(src_cl_seq, tgt_cl_seq, sp[0], ep)
            if src_cg_seq is not None and tgt_cg_seq is not None:
                sp = find_concept_positions(pipe.tokenizer_2, args.prompt, args.src_concept)
                ep = find_eot_position(pipe.tokenizer_2, args.prompt)
                if sp and ep > 0:
                    print("\n  CLIP-G sequence separations:")
                    compute_separations(src_cg_seq, tgt_cg_seq, sp[0], ep)

        src_t5, tgt_t5 = None, None
        if args.edit_t5:
            print(f"  T5 source '{args.src_concept}':")
            src_t5 = extract_anchors_t5(
                pipe.tokenizer_3, pipe.text_encoder_3,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, t5_max)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  T5 target '{args.tgt_concept}':")
                tgt_t5 = extract_anchors_t5(
                    pipe.tokenizer_3, pipe.text_encoder_3,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.subj_anchor_mode, t5_max)
                if (args.t5_theta_mode != 'flat'
                        or args.t5_edit_upstream
                        or args.t5_edit_downstream):
                    compute_t5_separations(
                        src_t5, tgt_t5, args.prompt,
                        args.src_concept, args.tgt_concept,
                        pipe.tokenizer_3, pipe.text_encoder_3,
                        args.device, t5_max)

        enc_tag = (("Ls" if args.edit_clip_l_seq  else "") +
                   ("Gs" if args.edit_clip_g_seq  else "") +
                   ("Lp" if args.edit_clip_l_pool else "") +
                   ("Gp" if args.edit_clip_g_pool else "") +
                   ("T5" if args.edit_t5          else "")) or "none"
        exp_name = f"iii_sd35_{enc_tag}_{args.src_concept}_to_{tgt_str}"

        src_ids_l_sd35 = pipe.tokenizer.encode(args.src_concept, add_special_tokens=False)
        src_ids_g_sd35 = pipe.tokenizer_2.encode(args.src_concept, add_special_tokens=False)

        def _make_hooks_sd35(theta_val):
            """
            Build fresh hooks per theta. They are handed to the generation
            helpers rather than registered here, so the step-gated baseline
            encode can be taken with no hooks attached at all.
            """
            t5_hook = None
            if args.edit_t5 and src_t5 is not None:
                t5_hook = T5SubjectHook(
                    pipe.tokenizer_3, src_t5, tgt_t5,
                    args.src_concept, args.prompt,
                    args.edit_type, theta_val, args.device,
                    recon_mode=args.recon_mode,
                    max_length=t5_max,
                    edit_upstream=args.t5_edit_upstream,
                    edit_downstream=args.t5_edit_downstream,
                    edit_eos=args.t5_edit_eos,
                    theta_mode=args.t5_theta_mode,
                    sep_threshold=args.sep_threshold,
                    t5_decay=args.t5_decay)

            cl_seq_hook = None
            if args.edit_clip_l_seq and src_cl_seq is not None:
                cl_seq_hook = SDXLSequenceHook(
                    args.prompt, pipe.tokenizer,
                    src_cl_seq, tgt_cl_seq,
                    src_ids_l_sd35, args.edit_type, theta_val, args.device,
                    edit_eot=args.edit_eot, pad_edit_frac=args.pad_frac,
                    edit_downstream=args.edit_downstream,
                    edit_upstream=args.edit_upstream,
                    recon_mode=args.recon_mode,
                    theta_mode=args.theta_mode, sep_threshold=args.sep_threshold,
                    downstream_decay=args.downstream_decay,
                    eot_pad_decay=args.eot_pad_decay,
                    eos_id=pipe.tokenizer.eos_token_id,
                    pad_id=pipe.tokenizer.pad_token_id or 0,
                    name='sd3-clip-l')

            cg_seq_hook = None
            if args.edit_clip_g_seq and src_cg_seq is not None:
                cg_seq_hook = SDXLSequenceHook(
                    args.prompt, pipe.tokenizer_2,
                    src_cg_seq, tgt_cg_seq,
                    src_ids_g_sd35, args.edit_type, theta_val, args.device,
                    edit_eot=args.edit_eot, pad_edit_frac=args.pad_frac,
                    edit_downstream=args.edit_downstream,
                    edit_upstream=args.edit_upstream,
                    recon_mode=args.recon_mode,
                    theta_mode=args.theta_mode, sep_threshold=args.sep_threshold,
                    downstream_decay=args.downstream_decay,
                    eot_pad_decay=args.eot_pad_decay,
                    eos_id=pipe.tokenizer_2.eos_token_id,
                    pad_id=pipe.tokenizer_2.pad_token_id or 0,
                    name='sd3-clip-g')
            return t5_hook, cl_seq_hook, cg_seq_hook

        def orig_fn(seed_val):
            return pipe(
                args.prompt, num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator(args.device).manual_seed(seed_val),
                height=args.img_size_sd35, width=args.img_size_sd35,
                max_sequence_length=t5_max).images[0]

        def gen_start0(theta_val, seed_val):
            t5_hook, cl_seq_hook, cg_seq_hook = _make_hooks_sd35(theta_val)
            return generate_image_sd35(
                pipe, args.prompt, t5_hook, cl_seq_hook, cg_seq_hook,
                src_cl, tgt_cl, src_cg, tgt_cg,
                theta_val, args.edit_type, args.recon_mode,
                args.edit_clip_l_pool, args.edit_clip_g_pool,
                seed_val, args.num_inference_steps,
                args.guidance_scale, args.device, args.img_size_sd35, t5_max)

        d_l_seq  = getattr(pipe.text_encoder.config,   'hidden_size', 768)
        d_g_seq  = getattr(pipe.text_encoder_2.config, 'hidden_size', 1280)
        d_l_pool = getattr(pipe.text_encoder.config,   'projection_dim', 768)

        def gen_stepped(theta_val, seed_val, edit_start):
            t5_hook, cl_seq_hook, cg_seq_hook = _make_hooks_sd35(theta_val)
            return generate_image_sd35_step_gated(
                pipe, args.prompt, t5_hook, cl_seq_hook, cg_seq_hook,
                src_cl, tgt_cl, src_cg, tgt_cg,
                theta_val, args.edit_type, args.recon_mode,
                args.edit_clip_l_pool, args.edit_clip_g_pool,
                args.edit_t5, edit_start,
                seed_val, args.num_inference_steps,
                args.guidance_scale, args.device, args.img_size_sd35, t5_max,
                start_clip_l=args.start_step_clip_l,
                start_clip_g=args.start_step_clip_g,
                start_t5=args.start_step_t5,
                d_clip_l_seq=d_l_seq, d_clip_g_seq=d_g_seq,
                d_clip_l_pool=d_l_pool)

        _make_step_loop(thetas, edit_start_steps, seeds, args, tgt_str,
                        gen_start0, gen_stepped, exp_name, orig_fn, args.output_dir)
        print(f"\nDone. Results in: {args.output_dir}")
        return

    # Flux (schnell / dev)
    if args.family == 'flux':
        from diffusers import FluxPipeline
        print(f"\nLoading Flux ({args.flux_variant}) from {args.flux_path} ...")
        pipe = FluxPipeline.from_pretrained(
            args.flux_path, torch_dtype=torch.bfloat16,
            local_files_only=True).to(args.device)

        # schnell is capped at 256 T5 tokens; dev takes 512.
        t5_max = 256 if args.flux_variant == 'schnell' else 512
        if args.t5_max_length > t5_max:
            print(f"[flux] --t5_max_length {args.t5_max_length} exceeds the "
                  f"{args.flux_variant} limit; using {t5_max}.")
        print(f"[flux] variant={args.flux_variant}  steps={args.num_inference_steps}  "
              f"guidance={args.guidance_scale}  t5_max={t5_max}")

        def flux_pool_extractor(out):
            if hasattr(out, 'pooler_output') and out.pooler_output is not None:
                return out.pooler_output.squeeze(0).float()
            if hasattr(out, 'text_embeds') and out.text_embeds is not None:
                return out.text_embeds.squeeze(0).float()
            h = out[0]
            return h.squeeze(0).float() if h.ndim == 2 else h.squeeze(0)[0].float()

        print(f"\nExtracting anchors (Flux) ...")
        src_cl, tgt_cl = None, None
        if args.edit_clip_l_pool:
            print(f"  CLIP-L pooled source '{args.src_concept}':")
            src_cl = extract_anchors_pooled(
                pipe.tokenizer, pipe.text_encoder,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.eot_anchor_mode,
                pooled_extractor=flux_pool_extractor)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  CLIP-L pooled target '{args.tgt_concept}':")
                tgt_cl = extract_anchors_pooled(
                    pipe.tokenizer, pipe.text_encoder,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.eot_anchor_mode,
                    pooled_extractor=flux_pool_extractor)

        src_t5, tgt_t5 = None, None
        if args.edit_t5:
            print(f"  T5 source '{args.src_concept}':")
            src_t5 = extract_anchors_t5(
                pipe.tokenizer_2, pipe.text_encoder_2,
                args.src_concept, args.device, args.prompt, args.src_concept,
                args.n_anchor_prompts, args.subj_anchor_mode, t5_max)
            if args.edit_type == 'swap' and args.tgt_concept:
                print(f"  T5 target '{args.tgt_concept}':")
                tgt_t5 = extract_anchors_t5(
                    pipe.tokenizer_2, pipe.text_encoder_2,
                    args.tgt_concept, args.device, args.prompt, args.src_concept,
                    args.n_anchor_prompts, args.subj_anchor_mode, t5_max)
                if (args.t5_theta_mode != 'flat'
                        or args.t5_edit_upstream
                        or args.t5_edit_downstream):
                    compute_t5_separations(
                        src_t5, tgt_t5, args.prompt,
                        args.src_concept, args.tgt_concept,
                        pipe.tokenizer_2, pipe.text_encoder_2,
                        args.device, t5_max)

        enc_tag = (("Lp" if args.edit_clip_l_pool else "") +
                   ("T5" if args.edit_t5 else "")) or "none"
        exp_name = f"iii_flux_{args.flux_variant}_{enc_tag}_{args.src_concept}_to_{tgt_str}"

        def _make_t5_hook(theta_val):
            if args.edit_t5 and src_t5 is not None:
                return T5SubjectHook(
                    pipe.tokenizer_2, src_t5, tgt_t5,
                    args.src_concept, args.prompt,
                    args.edit_type, theta_val, args.device,
                    recon_mode=args.recon_mode,
                    max_length=t5_max,
                    edit_upstream=args.t5_edit_upstream,
                    edit_downstream=args.t5_edit_downstream,
                    edit_eos=args.t5_edit_eos,
                    theta_mode=args.t5_theta_mode,
                    sep_threshold=args.sep_threshold,
                    t5_decay=args.t5_decay)
            return None

        def orig_fn(seed_val):
            return pipe(
                args.prompt, num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator(args.device).manual_seed(seed_val),
                height=args.img_size_flux, width=args.img_size_flux,
                max_sequence_length=t5_max).images[0]

        def gen_start0(theta_val, seed_val):
            return generate_image_flux(
                pipe, args.prompt, _make_t5_hook(theta_val),
                src_cl, tgt_cl,
                theta_val, args.edit_type, args.recon_mode,
                args.edit_clip_l_pool, seed_val,
                args.num_inference_steps, args.device, args.img_size_flux,
                args.guidance_scale, t5_max)

        def gen_stepped(theta_val, seed_val, edit_start):
            return generate_image_flux_step_gated(
                pipe, args.prompt, _make_t5_hook(theta_val),
                src_cl, tgt_cl,
                theta_val, args.edit_type, args.recon_mode,
                args.edit_clip_l_pool, args.edit_t5, edit_start,
                seed_val, args.num_inference_steps,
                args.device, args.img_size_flux,
                args.guidance_scale, t5_max,
                start_clip_l=args.start_step_clip_l,
                start_t5=args.start_step_t5)

        _make_step_loop(thetas, edit_start_steps, seeds, args, tgt_str,
                        gen_start0, gen_stepped, exp_name, orig_fn, args.output_dir)
        print(f"\nDone. Results in: {args.output_dir}")
        return
        print(f"peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB")


if __name__ == '__main__':
    main()
