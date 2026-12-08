"""
Per-backbone settings used for the results in the paper.

Each backbone has its own tuned configuration because the text-encoder
geometry differs: edited sites, theta, injection step and sampler all change.
theta is an angle (HEART-A) or an arc fraction (HEART-S) against that
backbone's own encoders, so values are not comparable across backbones.

`ckpt` is the folder name we used for each checkpoint; please pass your own path when
you load a model.
"""

import torch

# ---------------------------------------------------------------------------
# HEART-S (subject control)
# ---------------------------------------------------------------------------


SUBJECT_CONFIGS = {
    "sd15": dict(
        family="sd15", ckpt="sd-v1-5", dtype=torch.float32,
        steps=50, guidance=7.5, gen_res=512,
        theta=1.0, injection=11,
        theta_mode="proportional", pad_frac=0.25,
        downstream_decay=1.0, eot_pad_decay=1.0,
        subj_anchor_mode="concept_only", eot_anchor_mode="concept_only",
        edit_downstream=True, edit_eot=True, edit_upstream=False,
        recon_mode="geo_rotate",
    ),
    "sdxl": dict(
        family="sdxl", ckpt="sdxl-base-1.0", dtype=torch.float16,
        steps=50, guidance=7.5, gen_res=1024,
        theta=1.0, injection=12,
        theta_mode="proportional", pad_frac=0.10,
        downstream_decay=1.0, eot_pad_decay=1.0,
        subj_anchor_mode="concept_only", eot_anchor_mode="concept_only",
        edit_downstream=True, edit_eot=True, edit_upstream=False,
        recon_mode="geo_rotate",
        edit_clip_l=True, edit_clip_g=True, edit_pooled=True,
    ),
    "sd3": dict(
        family="sd35", ckpt="sd3-medium", dtype=torch.float16,
        steps=28, guidance=7.5, gen_res=1024,
        theta=1.5, injection=4,
        theta_mode="proportional", pad_frac=0.10,
        downstream_decay=1.0, eot_pad_decay=1.0,
        subj_anchor_mode="concept_only", eot_anchor_mode="concept_only",
        edit_downstream=True, edit_eot=True, edit_upstream=False,
        recon_mode="geo_rotate",
        edit_clip_l_seq=True, edit_clip_g_seq=True,
        edit_clip_l_pool=True, edit_clip_g_pool=True, edit_t5=True,
        t5_max=256, t5_theta_mode="proportional", t5_decay=1.0,
        t5_edit_downstream=True, t5_edit_eos=True, t5_edit_upstream=False,
    ),
    "flux_schnell": dict(
        family="flux", ckpt="FLUX.1-schnell", dtype=torch.bfloat16,
        steps=4, guidance=0.0, gen_res=1024,
        theta=1.0, injection=0,
        subj_anchor_mode="varied", eot_anchor_mode="concept_only",
        recon_mode="geo_rotate",
        edit_t5=True, edit_clip_l_pool=False,
        t5_max=256, t5_theta_mode="proportional", t5_decay=1.0,
        t5_edit_downstream=True, t5_edit_eos=True, t5_edit_upstream=False,
    ),
    # theta and injection were not frozen for Flux-dev; pass them explicitly.
    "flux_dev": dict(
        family="flux", ckpt="FLUX.1-dev", dtype=torch.bfloat16,
        steps=28, guidance=3.5, gen_res=1024,
        theta=None, injection=None,
        subj_anchor_mode="varied", eot_anchor_mode="concept_only",
        recon_mode="geo_rotate",
        edit_t5=True, edit_clip_l_pool=True,
        t5_max=512, t5_theta_mode="proportional", t5_decay=1.0,
        t5_edit_downstream=True, t5_edit_eos=True, t5_edit_upstream=False,
    ),
}

# ---------------------------------------------------------------------------
# HEART-A (attribute control)
# ---------------------------------------------------------------------------


ATTRIBUTE_CONFIGS = {
    "sd15": dict(
        family="sd15", ckpt="sd-v1-5", dtype=torch.float32,
        steps=30, guidance=7.5, size=512,
        theta_max=None, theta_scale=0.9,       # derived from the probe per attribute
        theta_mode="proportional", edit_start_step=7,
        edit=dict(eot=True, downstream=True, pad=True),
    ),
    "sdxl": dict(
        family="sdxl", ckpt="sdxl-base-1.0", dtype=torch.float16,
        steps=30, guidance=7.5, size=1024,
        theta_max=1.5, theta_scale=0.5, theta_scale_g=0.5,
        theta_mode="proportional", edit_start_step=5,
        edit=dict(clip_l=True, clip_g=True, pooled=True,
                  eot_l=False, eot_g=True, ds_l=False, ds_g=False, pad=False),
        # Pooled CLIP-G angle, in radians, scaled with the slider like the
        # other sites. 1.5 matches the sequence sites and is what the SDXL
        # settings were tuned at; the pooled vector is the strongest site, and
        # at CLIP-G's own auto angle (about 0.15-0.24 rad) edits come out faint.
        # pool_arm="auto" switches back to the auto angle.
        theta_pool_scale=1.0,
        theta_pool_abs=1.5,
    ),
    "sd3": dict(
        family="sd35", ckpt="sd3-medium", dtype=torch.float16,
        steps=28, guidance=7.5, size=1024, t5_max_length=256,
        theta_max=1.5, theta_scale=0.5,
        theta_mode="proportional", edit_start_step=5,
        # Pooled vectors are left alone on SD3: they feed AdaLN, carry little
        # attribute signal, and a large rotation there wrecks the image.
        edit=dict(clip_l_seq=True, clip_g_seq=True, t5=True,
                  clip_l_pool=False, clip_g_pool=False,
                  eot_l_seq=False, eot_g_seq=True,
                  ds_l_seq=False, ds_g_seq=False, pad=False,
                  t5_mode="subject_only",
                  t5_upstream=True, t5_downstream=True, t5_eos=True),
    ),
    "flux_schnell": dict(
        family="flux", ckpt="FLUX.1-schnell", dtype=torch.bfloat16,
        steps=4, guidance=0.0, size=1024, t5_max_length=256,
        theta_max=0.5, theta_scale=0.5,
        theta_mode="proportional", edit_start_step=0,
        no_ethnicity=True,
        edit=dict(t5=True, clip_l_pool=False, t5_mode="all_tokens"),
    ),
}

# Per-(backbone, attribute) exceptions.
ATTRIBUTE_OVERRIDES = {
    # Curly hair on SD3 needs downstream editing, attenuated so scene words are
    # not rotated as hard as the subject.
    ("sd3", "curly_hair"): dict(edit=dict(ds_l_seq=True, ds_g_seq=True),
                                downstream_decay=4.0),
    # Without the ethnicity cross, smile on SD3 stops drifting skin tone.
    ("sd3", "smile"): dict(no_ethnicity=True),
}

# SDXL pooled-angle variants: "full" is the default above, "auto" follows
# CLIP-G's own theta.
POOL_ARMS = {"auto": None, "full": 1.5}

# Benchmark attribute name -> prompt pool in attribute_pools.py
ATTRIBUTES = {
    "age":        "age_rich",
    "chubby":     "chubby_rich",
    "muscular":   "muscular_rich",
    "smile":      "smile_rich",
    "curly_hair": "curly_hair_rich",
    "long_hair":  "long_hair_rich",
    "surprised":  "surprised_rich",
    "makeup":     "makeup_rich",
    "car_age":    "car_age_rich",
    "bed_size":   "bed_size_rich",
}

# Nouns the subject-token search should match, per concept.
SEARCH_NOUNS = {
    "person": ["person", "man", "woman"],
    "car":    ["car", "sedan", "truck"],
    "bed":    ["bed"],
}