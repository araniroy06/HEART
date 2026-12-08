"""
HEART-S as a small Python API.

    from heart.subject import SubjectEditor

    ed = SubjectEditor("sdxl", "/path/to/sdxl-base-1.0")
    original, edited = ed.edit("a photo of a cat in a park", "cat", "dog", seed=42)

Uses the per-backbone settings in configs.SUBJECT_CONFIGS. Any of them can be
overridden with keyword arguments, e.g. SubjectEditor("sd15", path, theta=1.2).
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs import SUBJECT_CONFIGS  # noqa: E402
from heart_s import (  # noqa: E402
    AblationHook,
    SDXLSequenceHook,
    T5SubjectHook,
    compute_separations,
    compute_t5_separations,
    extract_anchors_clip_sequence,
    extract_anchors_pooled,
    extract_anchors_t5,
    find_concept_positions,
    find_eot_position,
    generate_image_flux_step_gated,
    generate_image_sd15,
    generate_image_sd15_step_gated,
    generate_image_sd35_step_gated,
    generate_image_sdxl_step_gated,
    get_prompt_embeds_sd15,
)

try:  # per-position separations from full-prompt encodings, if available
    from clip_separations import compute_clip_separations
except ImportError:
    compute_clip_separations = None


def load_pipe(family, path, dtype, device, progress=True):
    t0 = time.perf_counter()
    if not os.path.isdir(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    kw = dict(torch_dtype=dtype, local_files_only=True)
    if family == "sd15":
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline.from_pretrained(path, safety_checker=None, **kw)
    elif family == "sdxl":
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(path, **kw)
    elif family == "sd35":
        from diffusers import StableDiffusion3Pipeline
        pipe = StableDiffusion3Pipeline.from_pretrained(path, **kw)
    elif family == "flux":
        from diffusers import FluxPipeline
        pipe = FluxPipeline.from_pretrained(path, **kw)
    else:
        raise ValueError(family)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=not progress)
    for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        enc = getattr(pipe, name, None)
        if enc is not None:
            enc.eval()
    if not str(device).startswith("cuda"):
        print(f"[warn] running on {device}; generation will be very slow without a GPU")
    print(f"[load] {family} on {device} in {time.perf_counter() - t0:.0f}s")
    return pipe


def describe_device(pipe):
    """Where the denoiser actually sits, and the GPU's name and free memory."""
    net = getattr(pipe, "unet", None) or getattr(pipe, "transformer")
    p = next(net.parameters())
    msg = f"denoiser on {p.device}, dtype {p.dtype}"
    if p.device.type == "cuda":
        free, total = torch.cuda.mem_get_info(p.device)
        msg += (f", GPU {torch.cuda.get_device_name(p.device)}, "
                f"{free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    return msg


def _pool_text_embeds(out):
    if getattr(out, "text_embeds", None) is not None:
        return out.text_embeds.squeeze(0).float()
    h = out[0]
    return h.squeeze(0).float() if h.ndim == 2 else h.squeeze(0)[0].float()


def _pool_pooler_output(out):
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output.squeeze(0).float()
    return _pool_text_embeds(out)


class SubjectEditor:
    def __init__(self, backbone, model_path, device="cuda:0", n_anchor_prompts=50,
                 progress=True, **overrides):
        if backbone not in SUBJECT_CONFIGS:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {list(SUBJECT_CONFIGS)}")
        self.backbone = backbone
        self.cfg = {**SUBJECT_CONFIGS[backbone], **overrides}
        if self.cfg["theta"] is None or self.cfg["injection"] is None:
            raise ValueError(f"{backbone} has no default theta/injection; pass theta=... and injection=...")
        self.device = device
        self.n_anchor_prompts = n_anchor_prompts
        self.pipe = load_pipe(self.cfg["family"], model_path, self.cfg["dtype"], device, progress)
        self._anchors = {}

    # -- anchors -------------------------------------------------------------

    def _anchor(self, site, concept, prompt, src):
        key = (site, concept, prompt)
        if key in self._anchors:
            return self._anchors[key]
        p, c, dev, n = self.pipe, self.cfg, self.device, self.n_anchor_prompts
        sm, em = c["subj_anchor_mode"], c["eot_anchor_mode"]
        if site == "sd15_seq":
            a = extract_anchors_clip_sequence(p.tokenizer, p.text_encoder, concept, dev,
                                              prompt, src, n, sm, em, hidden_layer=0)
        elif site == "clip_l_seq":
            a = extract_anchors_clip_sequence(p.tokenizer, p.text_encoder, concept, dev,
                                              prompt, src, n, sm, em, hidden_layer=-2)
        elif site == "clip_g_seq":
            a = extract_anchors_clip_sequence(p.tokenizer_2, p.text_encoder_2, concept, dev,
                                              prompt, src, n, sm, em, hidden_layer=-2)
        elif site == "clip_g_pool":
            a = extract_anchors_pooled(p.tokenizer_2, p.text_encoder_2, concept, dev,
                                       prompt, src, n, em, pooled_extractor=_pool_text_embeds)
        elif site == "clip_l_pool":
            a = extract_anchors_pooled(p.tokenizer, p.text_encoder, concept, dev,
                                       prompt, src, n, em, pooled_extractor=_pool_pooler_output)
        elif site == "t5":
            tok = p.tokenizer_3 if c["family"] == "sd35" else p.tokenizer_2
            enc = p.text_encoder_3 if c["family"] == "sd35" else p.text_encoder_2
            a = extract_anchors_t5(tok, enc, concept, dev, prompt, src, n, sm, c["t5_max"])
        else:
            raise ValueError(site)
        self._anchors[key] = a
        return a

    def _pair(self, site, src, tgt, prompt):
        return self._anchor(site, src, prompt, src), self._anchor(site, tgt, prompt, src)

    def _clip_sep(self, pair, tokenizer, encoder, hidden_layer, prompt, src, tgt):
        s, t = pair
        if compute_clip_separations is not None:
            compute_clip_separations(tokenizer, encoder, s, t, prompt, src, tgt, self.device,
                                     hidden_layer=hidden_layer, max_length=77)
            return
        sp = find_concept_positions(tokenizer, prompt, src)
        ep = find_eot_position(tokenizer, prompt)
        if sp and ep > 0:
            compute_separations(s, t, sp[0], ep)

    def _context(self, src, tgt, prompt):
        c, pipe, ctx = self.cfg, self.pipe, {}
        fam = c["family"]
        needs_sep = (c.get("theta_mode", "flat") != "flat"
                     or c.get("edit_downstream") or c.get("edit_upstream"))
        if fam == "sd15":
            ctx["seq"] = self._pair("sd15_seq", src, tgt, prompt)
            if needs_sep:
                self._clip_sep(ctx["seq"], pipe.tokenizer, pipe.text_encoder, 0, prompt, src, tgt)
        elif fam == "sdxl":
            ctx["l"] = self._pair("clip_l_seq", src, tgt, prompt)
            ctx["g"] = self._pair("clip_g_seq", src, tgt, prompt)
            ctx["pool"] = self._pair("clip_g_pool", src, tgt, prompt)
            if needs_sep:
                self._clip_sep(ctx["l"], pipe.tokenizer, pipe.text_encoder, -2, prompt, src, tgt)
                self._clip_sep(ctx["g"], pipe.tokenizer_2, pipe.text_encoder_2, -2, prompt, src, tgt)
        elif fam == "sd35":
            ctx["l_seq"] = self._pair("clip_l_seq", src, tgt, prompt)
            ctx["g_seq"] = self._pair("clip_g_seq", src, tgt, prompt)
            ctx["l_pool"] = self._pair("clip_l_pool", src, tgt, prompt)
            ctx["g_pool"] = self._pair("clip_g_pool", src, tgt, prompt)
            ctx["t5"] = self._pair("t5", src, tgt, prompt)
            if needs_sep:
                self._clip_sep(ctx["l_seq"], pipe.tokenizer, pipe.text_encoder, -2, prompt, src, tgt)
                self._clip_sep(ctx["g_seq"], pipe.tokenizer_2, pipe.text_encoder_2, -2, prompt, src, tgt)
            compute_t5_separations(ctx["t5"][0], ctx["t5"][1], prompt, src, tgt,
                                   pipe.tokenizer_3, pipe.text_encoder_3, self.device, c["t5_max"])
        else:  # flux
            ctx["t5"] = self._pair("t5", src, tgt, prompt)
            if c.get("edit_clip_l_pool"):
                ctx["l_pool"] = self._pair("clip_l_pool", src, tgt, prompt)
            compute_t5_separations(ctx["t5"][0], ctx["t5"][1], prompt, src, tgt,
                                   pipe.tokenizer_2, pipe.text_encoder_2, self.device, c["t5_max"])
        return ctx

    # -- generation ----------------------------------------------------------

    def generate_original(self, prompt, seed=42):
        """Unedited image from the plain pipeline."""
        c = self.cfg
        kw = dict(num_inference_steps=c["steps"], guidance_scale=c["guidance"],
                  generator=torch.Generator(self.device).manual_seed(seed))
        if c["family"] != "sd15":
            kw.update(height=c["gen_res"], width=c["gen_res"])
        if c["family"] in ("sd35", "flux"):
            kw["max_sequence_length"] = c["t5_max"]
        return self.pipe(prompt, **kw).images[0]

    def _clip_hook_kwargs(self):
        c = self.cfg
        return dict(edit_eot=c["edit_eot"], pad_edit_frac=c["pad_frac"],
                    edit_downstream=c["edit_downstream"], edit_upstream=c["edit_upstream"],
                    recon_mode=c["recon_mode"], theta_mode=c["theta_mode"],
                    downstream_decay=c["downstream_decay"], eot_pad_decay=c["eot_pad_decay"])

    def _t5_hook(self, ctx, src, prompt, theta):
        c = self.cfg
        tok = self.pipe.tokenizer_3 if c["family"] == "sd35" else self.pipe.tokenizer_2
        return T5SubjectHook(tok, ctx["t5"][0], ctx["t5"][1], src, prompt, "swap", theta, self.device,
                             recon_mode=c["recon_mode"], max_length=c["t5_max"],
                             edit_upstream=c["t5_edit_upstream"],
                             edit_downstream=c["t5_edit_downstream"], edit_eos=c["t5_edit_eos"],
                             theta_mode=c["t5_theta_mode"], t5_decay=c["t5_decay"])

    @torch.no_grad()
    def generate_edited(self, prompt, src, tgt, seed=42, theta=None, injection=None):
        """HEART-S edit of `prompt`, replacing `src` with `tgt`."""
        c, pipe, dev = self.cfg, self.pipe, self.device
        theta = c["theta"] if theta is None else theta
        injection = c["injection"] if injection is None else injection
        if src not in prompt:
            raise ValueError(f"{src!r} does not appear in the prompt")
        t0 = time.perf_counter()
        ctx = self._context(src, tgt, prompt)
        print(f"[HEART-S] anchors {src}->{tgt}: {time.perf_counter() - t0:.1f}s")
        fam = c["family"]

        if fam == "sd15":
            hook = AblationHook(pipe=pipe, prompt=prompt,
                                src_anchors=ctx["seq"][0], tgt_anchors=ctx["seq"][1],
                                src_concept_ids=pipe.tokenizer.encode(src, add_special_tokens=False),
                                edit_type="swap", theta=theta, device=dev, **self._clip_hook_kwargs())
            if injection == 0:
                with hook:
                    return generate_image_sd15(pipe, prompt, seed, c["steps"], c["guidance"], dev)
            emb_u = get_prompt_embeds_sd15(pipe, prompt, dev)
            with hook:
                emb_e = get_prompt_embeds_sd15(pipe, prompt, dev)
            return generate_image_sd15_step_gated(
                pipe, seed=seed, embeds_unedited=emb_u, embeds_edited=emb_e,
                edit_start_step=injection, n_steps=c["steps"], guidance=c["guidance"], device=dev)

        if fam in ("sdxl", "sd35"):
            common = self._clip_hook_kwargs()
            l_key, g_key = ("l", "g") if fam == "sdxl" else ("l_seq", "g_seq")
            tag = "" if fam == "sdxl" else "sd3-"
            hl = SDXLSequenceHook(prompt, pipe.tokenizer, ctx[l_key][0], ctx[l_key][1],
                                  pipe.tokenizer.encode(src, add_special_tokens=False),
                                  "swap", theta, dev, eos_id=pipe.tokenizer.eos_token_id,
                                  pad_id=pipe.tokenizer.pad_token_id or 0, name=tag + "clip-l", **common)
            hg = SDXLSequenceHook(prompt, pipe.tokenizer_2, ctx[g_key][0], ctx[g_key][1],
                                  pipe.tokenizer_2.encode(src, add_special_tokens=False),
                                  "swap", theta, dev, eos_id=pipe.tokenizer_2.eos_token_id,
                                  pad_id=pipe.tokenizer_2.pad_token_id or 0, name=tag + "clip-g", **common)
            if fam == "sdxl":
                return generate_image_sdxl_step_gated(
                    pipe, prompt=prompt, hook_l=hl, hook_g=hg,
                    src_pooled=ctx["pool"][0], tgt_pooled=ctx["pool"][1],
                    theta=theta, edit_type="swap", recon_mode=c["recon_mode"],
                    edit_pooled=c["edit_pooled"], edit_start_step=injection,
                    seed=seed, n_steps=c["steps"], guidance=c["guidance"],
                    device=dev, img_size=c["gen_res"],
                    d_clip_l=getattr(pipe.text_encoder.config, "hidden_size", 768))
            ht = self._t5_hook(ctx, src, prompt, theta)
            return generate_image_sd35_step_gated(
                pipe, prompt=prompt, t5_hook=ht, cl_seq_hook=hl, cg_seq_hook=hg,
                src_cl=ctx["l_pool"][0], tgt_cl=ctx["l_pool"][1],
                src_cg=ctx["g_pool"][0], tgt_cg=ctx["g_pool"][1],
                theta=theta, edit_type="swap", recon_mode=c["recon_mode"],
                edit_clip_l_pool=c["edit_clip_l_pool"], edit_clip_g_pool=c["edit_clip_g_pool"],
                edit_t5=c["edit_t5"], edit_start_step=injection,
                seed=seed, n_steps=c["steps"], guidance=c["guidance"],
                device=dev, img_size=c["gen_res"], max_sequence_length=c["t5_max"],
                d_clip_l_seq=getattr(pipe.text_encoder.config, "hidden_size", 768),
                d_clip_g_seq=getattr(pipe.text_encoder_2.config, "hidden_size", 1280),
                d_clip_l_pool=getattr(pipe.text_encoder.config, "projection_dim", 768))

        # flux
        ht = self._t5_hook(ctx, src, prompt, theta)
        src_cl = tgt_cl = None
        if c.get("edit_clip_l_pool"):
            src_cl, tgt_cl = ctx["l_pool"]
        return generate_image_flux_step_gated(
            pipe, prompt=prompt, t5_hook=ht, src_cl=src_cl, tgt_cl=tgt_cl,
            theta=theta, edit_type="swap", recon_mode=c["recon_mode"],
            edit_clip_l_pool=c.get("edit_clip_l_pool", False), edit_t5=c["edit_t5"],
            edit_start_step=injection, seed=seed, n_steps=c["steps"], device=dev,
            img_size=c["gen_res"], guidance=c["guidance"], max_sequence_length=c["t5_max"])

    def edit(self, prompt, src, tgt, seed=42, **kw):
        """Return (original, edited) for one prompt and seed."""
        return self.generate_original(prompt, seed), self.generate_edited(prompt, src, tgt, seed, **kw)
