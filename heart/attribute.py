"""
HEART-A as a small Python API.

    from heart.attribute import AttributeEditor

    ed = AttributeEditor("sdxl", "/path/to/sdxl-base-1.0")
    ed.set_attribute("age")                       # probes the encoders once
    img = ed.generate("image of a person, photorealistic", seed=0, scale=1.0)

`scale` multiplies the backbone's tuned theta_max: 0 is the unedited image,
1 is the operating point used in the paper. Settings come from
configs.ATTRIBUTE_CONFIGS and can be overridden with keyword arguments.
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heart_a as H  # noqa: E402
from configs import (ATTRIBUTE_CONFIGS, ATTRIBUTE_OVERRIDES, ATTRIBUTES,  # noqa: E402
                     POOL_ARMS, SEARCH_NOUNS)
from subject import load_pipe  # noqa: E402


def _search_ids(tokenizer, concept):
    """Token ids for the concept, widened over the nouns the pools vary."""
    ids = list(tokenizer.encode(concept, add_special_tokens=False))
    for n in SEARCH_NOUNS.get(concept, [concept]):
        for tid in tokenizer.encode(n, add_special_tokens=False):
            if tid not in ids:
                ids.append(tid)
    return ids


class AttributeEditor:
    def __init__(self, backbone, model_path, device="cuda:0", pool_arm=None,
                 cache_dir=None, progress=True, **overrides):
        if backbone not in ATTRIBUTE_CONFIGS:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {list(ATTRIBUTE_CONFIGS)}")
        self.backbone = backbone
        self.device = device
        self.cache_dir = cache_dir
        self._overrides = dict(overrides)
        if pool_arm is not None:
            if backbone != "sdxl":
                print(f"[HEART-A/{backbone}] pool_arm ignored: only SDXL edits a pooled vector. "
                      f"Use theta_scale (sd15) or theta_max to change the strength.")
            else:
                self._overrides["theta_pool_abs"] = POOL_ARMS[pool_arm]
        base = ATTRIBUTE_CONFIGS[backbone]
        self.family = base["family"]
        self.pipe = load_pipe(self.family, model_path, base["dtype"], device, progress)
        self.state = None
        self.attribute = None
        self.theta = None

    def _cfg(self, attr):
        c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in ATTRIBUTE_CONFIGS[self.backbone].items()}
        for k, v in ATTRIBUTE_OVERRIDES.get((self.backbone, attr), {}).items():
            if k == "edit":
                c["edit"].update(v)
            else:
                c[k] = v
        c.update(self._overrides)
        return c

    # -- probing -------------------------------------------------------------

    def set_attribute(self, attr):
        """Probe the attribute direction in each edited encoder. Run once per attribute."""
        if attr not in ATTRIBUTES:
            raise ValueError(f"unknown attribute {attr!r}; choose from {list(ATTRIBUTES)}")
        if attr == self.attribute and self.state is not None:
            return  # already probed in this session
        self.c = self._cfg(attr)
        self.attribute = attr
        self._target_states = {}
        key = ATTRIBUTES[attr]
        concept = H.ATTRIBUTE_REGISTRY[key].get("concept", "person")
        self.state = self._load_cached(attr)
        if self.state is None:
            self.state = self._probe_pool(key, concept, label=attr)
            self._save_cached(attr, self.state)
        self.theta = self._theta_for(self.state)

    def _probe_pool(self, registry_key, concept, label):
        """Probe every edited encoder on the prompt pool of one registry entry."""
        pipe, dev, c = self.pipe, self.device, self.c
        t0 = time.perf_counter()
        pos_p, neg_p, _, _ = H.build_pool_from_attribute(
            registry_key, concept, use_ethnicity=not c.get("no_ethnicity", False))
        print(f"[HEART-A/{self.backbone}] probing {label}: {len(pos_p)} prompt pairs")

        st = {"concept": concept}
        fam = self.family
        if fam == "sd15":
            st["probe"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer, pipe.text_encoder, dev, is_pooled=False, hidden_states_layer=0),
                pos_p, neg_p, _search_ids(pipe.tokenizer, concept))
            st["ids"] = pipe.tokenizer.encode(concept, add_special_tokens=False)
        elif fam == "sdxl":
            il, ig = _search_ids(pipe.tokenizer, concept), _search_ids(pipe.tokenizer_2, concept)
            st["probe_l"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer, pipe.text_encoder, dev, is_pooled=False, hidden_states_layer=-2),
                pos_p, neg_p, il)
            st["probe_g"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, dev, is_pooled=False, hidden_states_layer=-2),
                pos_p, neg_p, ig)
            st["probe_pooled"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, dev, is_pooled=True, use_pooler_output=False),
                pos_p, neg_p, ig)
            st["ids_l"] = pipe.tokenizer.encode(concept, add_special_tokens=False)
            st["ids_g"] = pipe.tokenizer_2.encode(concept, add_special_tokens=False)
        elif fam == "sd35":
            il, ig = _search_ids(pipe.tokenizer, concept), _search_ids(pipe.tokenizer_2, concept)
            it = _search_ids(pipe.tokenizer_3, concept)
            st["probe_l_seq"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer, pipe.text_encoder, dev, is_pooled=False, hidden_states_layer=-2),
                pos_p, neg_p, il)
            st["probe_g_seq"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, dev, is_pooled=False, hidden_states_layer=-2),
                pos_p, neg_p, ig)
            st["probe_t5"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer_3, pipe.text_encoder_3, dev, is_pooled=False, hidden_states_layer=0),
                pos_p, neg_p, it, max_length=c["t5_max_length"])
            st["ids_l"] = pipe.tokenizer.encode(concept, add_special_tokens=False)
            st["ids_g"] = pipe.tokenizer_2.encode(concept, add_special_tokens=False)
            st["ids_t5"] = it
        else:  # flux
            it = _search_ids(pipe.tokenizer_2, concept)
            st["probe_t5"] = H.probe_encoder(
                H.EncoderProbe(pipe.tokenizer_2, pipe.text_encoder_2, dev, is_pooled=False, hidden_states_layer=0),
                pos_p, neg_p, it, max_length=c["t5_max_length"])
            st["ids_t5"] = it
        print(f"[HEART-A/{self.backbone}] probing took {time.perf_counter() - t0:.0f}s")
        return st

    def _theta_for(self, st):
        """theta_max for a probe state (and CLIP-G's own theta on SDXL)."""
        c = self.c
        if c.get("theta_max") is not None:
            theta = float(c["theta_max"])
        else:
            p = st.get("probe") or st.get("probe_l")
            theta = H.auto_theta_max(p["subject"]["h_pos_mean"], p["subject"]["kent"]["mu"], c["theta_scale"])
        if "probe_g" in st:
            st["theta_max_g"] = H.auto_theta_max(st["probe_g"]["subject"]["h_pos_mean"],
                                                 st["probe_g"]["subject"]["kent"]["mu"],
                                                 c.get("theta_scale_g", 0.5))
        print(f"[HEART-A/{self.backbone}] theta_max = {theta:.4f} rad")
        return theta

    def _state_for_target(self, target):
        """
        Probe state for the word being edited.

        Words from the attribute's own pool (person / man / woman for age) use the
        main probe. Any other word gets the same descriptor pairs rebuilt around
        it ("young boy" vs "old boy") and its own probe, so the edit direction is
        measured where that word actually sits on the sphere.
        """
        if target in SEARCH_NOUNS.get(self.state["concept"], [self.state["concept"]]):
            return self.state, self.theta
        if target in self._target_states:
            return self._target_states[target]
        tag = f"{self.attribute}@{target}"
        st = self._load_cached(tag)
        if st is None:
            key = ATTRIBUTES[self.attribute]
            entry = H.ATTRIBUTE_REGISTRY[key]
            pairs = []
            for noun, pos, neg in (entry["base_prompts"] or []):
                pair = (pos[: -len(noun)].strip(), neg[: -len(noun)].strip())
                if pos.endswith(noun) and neg.endswith(noun) and pair not in pairs:
                    pairs.append(pair)
            if not pairs:
                pairs = [(entry["pos_adjective"], entry["neg_adjective"])]
            H.ATTRIBUTE_REGISTRY[tag] = {
                "pos_adjective": entry["pos_adjective"], "neg_adjective": entry["neg_adjective"],
                "base_prompts": [(target, f"{p} {target}", f"{n} {target}") for p, n in pairs],
                "person": entry.get("person", True), "concept": target,
            }
            st = self._probe_pool(tag, target, label=f"{self.attribute} around '{target}'")
            self._save_cached(tag, st)
        self._target_states[target] = (st, self._theta_for(st))
        return self._target_states[target]

    # -- probe cache ---------------------------------------------------------

    def _cache_path(self, tag):
        if self.cache_dir is None:
            return None
        eth = "noeth" if self.c.get("no_ethnicity") else "eth"
        return os.path.join(self.cache_dir, f"{self.backbone}_{tag.replace('@', '_at_')}_{eth}.pt")

    def _load_cached(self, tag):
        path = self._cache_path(tag)
        if not path or not os.path.exists(path):
            return None
        print(f"[HEART-A/{self.backbone}] loaded cached probe for {tag} from {path}")
        return torch.load(path, weights_only=False)

    def _save_cached(self, tag, st):
        path = self._cache_path(tag)
        if path:
            os.makedirs(self.cache_dir, exist_ok=True)
            torch.save(st, path)

    # -- generation ----------------------------------------------------------

    def _plain(self, prompt, seed):
        c = self.c
        kw = dict(num_inference_steps=c["steps"], guidance_scale=c["guidance"],
                  height=c["size"], width=c["size"],
                  generator=torch.Generator(self.device).manual_seed(seed))
        if self.family in ("sd35", "flux"):
            kw["max_sequence_length"] = c["t5_max_length"]
        if self.family in ("sd15", "sdxl"):
            kw["negative_prompt"] = None
        return self.pipe(prompt, **kw).images[0]

    @torch.no_grad()
    def generate(self, prompt, seed=0, scale=1.0, target=None):
        """Image at `scale` x theta_max. scale = 0 returns the unedited image.

        `target` is the word in the prompt that gets edited (e.g. "woman"). Left
        as None, the first of the attribute's nouns found in the prompt is used.
        """
        if self.state is None:
            raise RuntimeError("call set_attribute() first")
        s, theta_max = self._with_target(prompt, target)
        H_, pipe, dev, c, e = H, self.pipe, self.device, self.c, self.c["edit"]
        theta = theta_max * float(scale)
        if abs(theta) < 1e-6:
            return self._plain(prompt, seed)
        fam, start = self.family, c["edit_start_step"]

        if fam == "sd15":
            ed = H_.SD15Editor(
                s["probe"], theta, s["ids"],
                edit_eot=e.get("eot", False), edit_downstream=e.get("downstream", False),
                edit_pad=e.get("pad", False), recon_mode="geodesic", device=dev,
                edit_start_step=start, edit_end_step=None,
                pad_id=pipe.tokenizer.pad_token_id, eos_id=pipe.tokenizer.eos_token_id,
                theta_mode=c["theta_mode"], downstream_decay=c.get("downstream_decay", 1.0),
                eot_pad_decay=c.get("eot_pad_decay", 1.0),
                per_prompt_theta=False, theta_scale=c["theta_scale"])
            return H_.generate_sd15(pipe, prompt, ed, dev, seed, c["steps"], c["guidance"], c["size"], start)

        if fam == "sdxl":
            frac = theta / float(c["theta_max"])
            ed = H_.SDXLEditor(
                s["probe_l"], s["probe_g"], s["probe_pooled"],
                theta=theta, theta_g=frac * s["theta_max_g"],
                concept_ids_l=s["ids_l"], concept_ids_g=s["ids_g"],
                edit_clip_l=e["clip_l"], edit_clip_g=e["clip_g"], edit_pooled=e["pooled"],
                edit_eot=False, edit_downstream=False, edit_pad=e.get("pad", False),
                edit_eot_l=e["eot_l"], edit_eot_g=e["eot_g"], edit_ds_l=e["ds_l"], edit_ds_g=e["ds_g"],
                recon_mode="geodesic", device=dev, edit_start_step=start, edit_end_step=None,
                pad_id_l=pipe.tokenizer.pad_token_id, eos_id_l=pipe.tokenizer.eos_token_id,
                pad_id_g=pipe.tokenizer_2.pad_token_id or 0, eos_id_g=pipe.tokenizer_2.eos_token_id,
                theta_mode=c["theta_mode"], downstream_decay=c.get("downstream_decay", 1.0),
                eot_pad_decay=c.get("eot_pad_decay", 1.0), per_prompt_theta=False,
                theta_scale=c["theta_scale"], theta_pool_scale=c.get("theta_pool_scale", 1.0),
                theta_pool_abs=c.get("theta_pool_abs"))
            if c.get("theta_pool_abs") is not None:
                ed.theta_pool_frac = frac  # the absolute pooled angle still follows the slider
            return H_.generate_sdxl(pipe, prompt, ed, dev, seed, c["steps"], c["guidance"], c["size"], start)

        if fam == "sd35":
            def seq_editor(probe, ids, tok, eot, ds, name, pad_default):
                return H_.ClipSeqEditor(
                    probe, theta, ids, "geodesic", dev, edit_eot=eot, edit_downstream=ds,
                    edit_pad=e.get("pad", False), theta_mode=c["theta_mode"],
                    downstream_decay=c.get("downstream_decay", 1.0),
                    eot_pad_decay=c.get("eot_pad_decay", 1.0),
                    pad_id=tok.pad_token_id or pad_default, eos_id=tok.eos_token_id or 49407, name=name)
            cl = seq_editor(s["probe_l_seq"], s["ids_l"], pipe.tokenizer, e["eot_l_seq"], e["ds_l_seq"],
                            "sd3-clip-l", 49407) if e["clip_l_seq"] else None
            cg = seq_editor(s["probe_g_seq"], s["ids_g"], pipe.tokenizer_2, e["eot_g_seq"], e["ds_g_seq"],
                            "sd3-clip-g", 0) if e["clip_g_seq"] else None
            t5 = H_.T5Editor(
                s["probe_t5"], theta, s["ids_t5"], "geodesic", dev, start, edit_end_step=None,
                pad_id=pipe.tokenizer_3.pad_token_id or 0, eos_id=pipe.tokenizer_3.eos_token_id or 1,
                t5_edit_mode=e["t5_mode"], edit_upstream=e["t5_upstream"],
                edit_downstream=e["t5_downstream"], edit_eos=e["t5_eos"])
            return H_.generate_sd35(
                pipe, prompt, None, None, t5, dev, seed, c["steps"], c["guidance"], c["size"],
                e["clip_l_pool"], e["clip_g_pool"], e["t5"], start,
                edit_end_step=None, max_sequence_length=c["t5_max_length"],
                cl_seq_editor=cl, cg_seq_editor=cg,
                edit_clip_l_seq=e["clip_l_seq"], edit_clip_g_seq=e["clip_g_seq"])

        t5 = H_.T5Editor(
            s["probe_t5"], theta, s["ids_t5"], "geodesic", dev, start, edit_end_step=None,
            pad_id=pipe.tokenizer_2.pad_token_id or 0, eos_id=pipe.tokenizer_2.eos_token_id or 1,
            t5_edit_mode=e["t5_mode"])
        return H_.generate_flux(
            pipe, prompt, None, t5, dev, seed, c["steps"], c["guidance"], c["size"],
            e["clip_l_pool"], e["t5"], start, edit_end_step=None,
            max_sequence_length=c["t5_max_length"])

    def _with_target(self, prompt, target=None):
        """
        Probe state and theta_max for this prompt, with the editors' token ids
        set to the word being edited. That word has to be in the prompt.
        """
        words = prompt.lower().replace(",", " ").replace(".", " ").split()
        if target is None:
            candidates = SEARCH_NOUNS.get(self.state["concept"], [self.state["concept"]])
            target = next((n for n in candidates if n in words), None)
            if target is None:
                raise ValueError(f"no {' / '.join(candidates)} in the prompt {prompt!r}; "
                                 f"add one or pass target=... with the word to edit")
        target = target.lower()
        if target not in words:
            raise ValueError(f"{target!r} is not a word in the prompt {prompt!r}")

        st, theta_max = self._state_for_target(target)
        pipe, s = self.pipe, dict(st)
        enc = lambda tok: tok.encode(target, add_special_tokens=False)
        if self.family == "sd15":
            s["ids"] = enc(pipe.tokenizer)
        elif self.family in ("sdxl", "sd35"):
            s["ids_l"], s["ids_g"] = enc(pipe.tokenizer), enc(pipe.tokenizer_2)
        if "ids_t5" in s:
            tok = pipe.tokenizer_3 if self.family == "sd35" else pipe.tokenizer_2
            s["ids_t5"] = enc(tok)
        return s, theta_max

    def slider(self, prompt, seed=0, scales=(0.0, 0.25, 0.5, 0.75, 1.0), target=None):
        """One image per scale."""
        out = []
        for s in scales:
            t0 = time.perf_counter()
            out.append(self.generate(prompt, seed, s, target))
            print(f"[HEART-A/{self.backbone}] {self.attribute} scale {s}: {time.perf_counter() - t0:.1f}s")
        return out
