"""Cross-attention maps of noun tokens for the ``xattn`` spatial mask (SDXL UNet).

    store = XAttnStore(pipe)          # wraps the UNet's cross-attention processors
    store.install()                   # + records prompts via pipe.encode_prompt
    set_extras_provider(store.extras) # SpatialHiGS(mask_type=xattn) reads it each step
    ...
    store.remove()

How it works
  * Only the cross-attention layers (``attn2``) are wrapped. The wrapper computes
    softmax(QK^T / sqrt(d)) for the *conditional* half of the CFG batch on the side and
    then calls the original processor, so the UNet output is unchanged.
  * Maps from the 64x64 and 32x32 layers are averaged over heads and layers at 64x64
    (Prompt-to-Prompt / S-CFG style), reset at every UNet forward.
  * Noun tokens: CLIP BPE tokens are grouped into words (``</w>`` ends a word), the words
    are POS-tagged with NLTK, and the token positions of nouns (NN*) are kept.
    Each noun map is divided by its max, then the noun maps are averaged.
    No noun found -> all word tokens.
  * Each noun map is min-max normalised; only *localised* nouns (coverage <= 50% of the
    image) are kept, because scene/style nouns ("forest", "photo") light up the background
    and cancel the object nouns (see ``noun_map``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

RES = 64  # aggregation resolution (latent is 128 for SDXL @1024)


def _ensure_nltk():
    import nltk

    for res in ("averaged_perceptron_tagger_eng", "averaged_perceptron_tagger"):
        try:
            nltk.data.find(f"taggers/{res}")
            return
        except LookupError:
            pass
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)


def noun_token_indices(tokenizer, prompt: str, max_len: int = 77):
    """Nouns in ``prompt``: (flat token positions, words, [(word, its token positions)]).
    Positions count the <|startoftext|> token as 0."""
    import nltk

    _ensure_nltk()
    toks = tokenizer.tokenize(prompt)[: max_len - 2]
    words, spans, cur, start = [], [], "", 0
    for i, t in enumerate(toks):
        end = t.endswith("</w>")
        cur += t[:-4] if end else t
        if end or i == len(toks) - 1:
            words.append(cur)
            spans.append(list(range(start + 1, i + 2)))  # +1 for the start token
            cur, start = "", i + 1
    tags = nltk.pos_tag(words) if words else []
    nouns = [j for j, (_, tag) in enumerate(tags) if tag.startswith("NN")]
    is_word = [j for j, w in enumerate(words) if any(ch.isalnum() for ch in w)]
    pick = nouns or is_word
    idx = [p for j in pick for p in spans[j]]
    return idx, [words[j] for j in pick], [(words[j], spans[j]) for j in pick]


class _Proc:
    def __init__(self, orig, store):
        self.orig = orig
        self.store = store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kw):
        if encoder_hidden_states is not None and self.store.recording:
            with torch.no_grad():
                B = hidden_states.shape[0]
                h = hidden_states[B // 2:] if self.store.cfg_batch else hidden_states
                e = encoder_hidden_states[B // 2:] if self.store.cfg_batch else encoder_hidden_states
                q = attn.to_q(h)
                k = attn.to_k(e)
                b, n, _ = q.shape
                d = q.shape[-1] // attn.heads
                q = q.view(b, n, attn.heads, d).transpose(1, 2)
                k = k.view(b, -1, attn.heads, d).transpose(1, 2)
                p = (q.float() @ k.float().transpose(-1, -2) * attn.scale).softmax(-1).mean(1)  # [b,n,77]
                self.store.add(p)
        return self.orig(attn, hidden_states, encoder_hidden_states, attention_mask, **kw)


class XAttnStore:
    def __init__(self, pipe, res: int = RES, max_coverage: float = 0.5):
        self.pipe = pipe
        self.res = res
        self.max_coverage = max_coverage
        self.kept_words: list[list[str]] = []
        self.recording = True
        self.cfg_batch = True
        self._sum = None
        self._n = 0
        self.prompts: list[str] = []
        self.noun_idx: list[list[int]] = []
        self.noun_words: list[list[str]] = []
        self.noun_spans: list[list[tuple[str, list[int]]]] = []
        self._orig_procs = None
        self._orig_encode = None
        self._hook = None
        self.last_map = None

    # ---- install / remove ---------------------------------------------- #
    def install(self):
        unet = self.pipe.unet
        self._orig_procs = dict(unet.attn_processors)
        new = {k: (_Proc(v, self) if ".attn2." in k else v) for k, v in self._orig_procs.items()}
        unet.set_attn_processor(new)
        self._hook = unet.register_forward_pre_hook(lambda *_: self._clear())
        self._orig_encode = self.pipe.encode_prompt
        store = self

        def encode_prompt(*a, **kw):
            p = kw.get("prompt", a[0] if a else None)
            store.set_prompts([p] if isinstance(p, str) else list(p))
            store.cfg_batch = kw.get("do_classifier_free_guidance", True)
            return store._orig_encode(*a, **kw)

        self.pipe.encode_prompt = encode_prompt
        return self

    def remove(self):
        if self._orig_procs is not None:
            self.pipe.unet.set_attn_processor(self._orig_procs)
        if self._hook is not None:
            self._hook.remove()
        if self._orig_encode is not None:
            self.pipe.encode_prompt = self._orig_encode
        self._orig_procs = self._hook = self._orig_encode = None

    # ---- data ------------------------------------------------------------ #
    def set_prompts(self, prompts):
        self.prompts = prompts
        res = [noun_token_indices(self.pipe.tokenizer, p) for p in prompts]
        self.noun_idx = [r[0] for r in res]
        self.noun_words = [r[1] for r in res]
        self.noun_spans = [r[2] for r in res]

    def _clear(self):
        self._sum, self._n = None, 0

    def add(self, p: torch.Tensor):
        b, n, T = p.shape
        s = int(round(n ** 0.5))
        if s * s != n:
            return
        m = p.transpose(1, 2).reshape(b, T, s, s)
        if s != self.res:
            m = F.interpolate(m, size=(self.res, self.res), mode="bilinear", align_corners=False)
        self._sum = m if self._sum is None else self._sum + m
        self._n += 1

    def noun_map(self) -> torch.Tensor | None:
        """[B,1,res,res] object map for the current UNet call.

        One map per noun word (mean over its BPE tokens), min-max normalised to [0, 1].
        Scene / style nouns ("forest", "photo", "painting") light up the *background* and
        cancel the object nouns when averaged (first smoke test: mask range only
        [0.95, 1.05]), so we keep only *localised* nouns: coverage = mean of the normalised
        map <= ``max_coverage``. If none qualifies, the most localised noun is used.
        """
        if self._sum is None:
            return None
        a = self._sum / self._n  # [B,77,res,res]
        out, self.kept_words = [], []
        for b in range(a.shape[0]):
            spans = self.noun_spans[b] if b < len(self.noun_spans) and self.noun_spans[b] else [("?", [1])]
            m = torch.stack([a[b, idx].float().mean(0) for _, idx in spans])  # [n_words,res,res]
            lo = m.flatten(1).amin(1).view(-1, 1, 1)
            hi = m.flatten(1).amax(1).view(-1, 1, 1)
            m = (m - lo) / (hi - lo).clamp_min(1e-12)
            cov = m.flatten(1).mean(1)
            keep = cov <= self.max_coverage
            if not bool(keep.any()):
                keep = cov == cov.min()
            out.append(m[keep].mean(0, keepdim=True))
            self.kept_words.append([w for (w, _), k in zip(spans, keep.tolist()) if k])
        self.last_map = torch.stack(out, 0)
        return self.last_map

    def extras(self) -> dict:
        return {"xattn": self.noun_map()}
