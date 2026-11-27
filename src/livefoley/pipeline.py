# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""High-level LiveFoley pipeline: load the packed weights, turn a video (+ caption) into
48 kHz stereo audio offline, or stream it patch by patch."""
from __future__ import annotations

import contextlib
import os
import time
import warnings
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn as nn

from .config import ReleaseConfig
from .model.livefoley import LiveFoleyModel
from .synchformer.model import SynchformerVisual
from .vae.decoder import VAEDecoder
from .vae.streaming import StreamingVAEDecoder
from . import video as V

WEIGHTS_FILE = "livefoley.safetensors"
PREFIXES = ("model.", "vae.", "synchformer.", "t5.")


@contextlib.contextmanager
def _skip_init():
    """Build modules without random initialisation (every weight is loaded afterwards)."""
    patched = []
    for cls, name in ((nn.Linear, "reset_parameters"), (nn.LayerNorm, "reset_parameters"),
                      (nn.Embedding, "reset_parameters"), (nn.MultiheadAttention, "_reset_parameters"),
                      (nn.modules.conv._ConvNd, "reset_parameters")):
        patched.append((cls, name, getattr(cls, name)))
        setattr(cls, name, lambda self, *a, **k: None)
    try:
        yield
    finally:
        for cls, name, fn in patched:
            setattr(cls, name, fn)


def _split_state(state: dict, prefix: str) -> dict:
    n = len(prefix)
    return {k[n:]: v for k, v in state.items() if k.startswith(prefix)}


def _load_strict(module: nn.Module, state: dict, what: str):
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{what}: weights do not match the config "
                           f"(missing {missing[:5]}, unexpected {unexpected[:5]})")


def set_numerics():
    """The numeric setting the paper's evaluation ran with: TF32 allowed for fp32 matmuls
    (it affects the fp32 VAE decoder). NOTE: this is process-global PyTorch state, set by
    from_pretrained(). cuDNN autotuning is left as is (off by default; the latency tools
    turn it on explicitly)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


class LiveFoleyPipeline:
    def __init__(self, cfg: ReleaseConfig, model, vae, synchformer, t5, device):
        self.cfg = cfg
        self.model = model
        self.vae = vae
        self.synchformer = synchformer
        self.t5 = t5
        self.device = torch.device(device)
        self.sample_rate = cfg.vae.sample_rate
        self._compiled = None
        self.triton = True          # False when the user opted out of Triton

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, weights_dir: str, device: str = "cuda", load_synchformer: bool = True,
                        load_text: bool = True, k_inf: float = 0.15, fold_weight_norm: bool = True,
                        allow_no_triton: Optional[bool] = None):
        """Load the packed weights. Sets TF32 for fp32 matmuls globally (see set_numerics).
        Only CUDA devices are supported.

        Triton is required: a self-check (selfcheck.py, cached after the first PASS) must pass,
        otherwise selfcheck.TritonCheckError is raised with the fix. allow_no_triton=True (or
        env LIVEFOLEY_NO_TRITON=1) runs without it: kernels and torch.compile off, ~5x slower."""
        from safetensors.torch import load_file

        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"LiveFoley needs a CUDA GPU (device={device}, cuda available="
                               f"{torch.cuda.is_available()}); CPU inference is not supported")
        weights_dir = str(weights_dir)
        for f in ("config.json", WEIGHTS_FILE):
            if not os.path.isfile(os.path.join(weights_dir, f)):
                raise FileNotFoundError(f"{os.path.join(weights_dir, f)} not found. Download the weights with: "
                                        "hf download Dalision/livefoley --local-dir weights/livefoley")
        from .selfcheck import require_triton
        dev_index = device.index if device.index is not None else torch.cuda.current_device()
        triton_ok = require_triton(dev_index, allow_no_triton)
        set_numerics()
        cfg = ReleaseConfig.from_json(os.path.join(weights_dir, "config.json"))
        state = load_file(os.path.join(weights_dir, WEIGHTS_FILE))

        with _skip_init(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LiveFoleyModel(cfg.model)
            vae = VAEDecoder(cfg.vae)
            sync = SynchformerVisual(cfg.synchformer) if load_synchformer else None
        # LiveFoley runs in bf16 (the fp32 RoPE tables are rounded to bf16 as well)
        model = model.to(torch.bfloat16)
        _load_strict(model, _split_state(state, "model."), "LiveFoley model")
        model = model.to(device).eval()
        model.set_k_inf(k_inf)
        # the VAE decoder and the Synchformer keep fp32 weights
        _load_strict(vae, _split_state(state, "vae."), "VAE decoder")
        vae = vae.to(device).eval()
        if fold_weight_norm:
            vae.fold_weight_norm()
        if sync is not None:
            _load_strict(sync, _split_state(state, "synchformer."), "Synchformer")
            sync = sync.to(device).eval()
        t5 = None
        if load_text and cfg.model.text_cond.enabled:
            from .text import T5CaptionEncoder
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t5 = T5CaptionEncoder(cfg.text_encoder, os.path.join(weights_dir, "tokenizer"),
                                      max_length=cfg.model.text_cond.max_tokens)
            t5.model.to(torch.bfloat16)
            t5_state = _split_state(state, "t5.")
            t5_state.setdefault("encoder.embed_tokens.weight", t5_state["shared.weight"])
            _load_strict(t5.model, t5_state, "T5 encoder")
            t5 = t5.to(device)
        # Frozen modules. The generator keeps requires_grad=True on purpose: it runs under
        # inference_mode anyway, and nn.MultiheadAttention (video reducer) picks a different
        # kernel path when its weights do not require grad, which would change the output
        # bits relative to the evaluation setup.
        for m in (vae, sync, t5):
            if m is not None:
                m.requires_grad_(False)
        del state
        pipe = cls(cfg, model, vae, sync, t5, device)
        pipe.triton = triton_ok
        return pipe

    # ------------------------------------------------------------------ helpers
    def encode_caption(self, caption: Optional[str]) -> Optional[torch.Tensor]:
        if caption is None or not str(caption).strip():
            return None
        if self.t5 is None:
            raise RuntimeError("the text encoder was not loaded")
        return self.t5.encode_caption(caption)

    def video_to_grid_rows(self, video: str, work_dir: str, max_seconds: float = V.MAX_SECONDS, chunk: int = 0):
        """-> (grid rows (n, 8, 768) fp16 cpu, n tokens, input duration). See video.py."""
        if self.synchformer is None:
            raise RuntimeError("the Synchformer was not loaded")
        return V.video_to_grid_rows(video, self.synchformer, self.device, work_dir, max_seconds, chunk)

    def enable_compile(self, streaming: bool = False):
        """torch.compile the local DiT with CUDA graphs (what the paper's evaluation used);
        with streaming=True also the LM decoding step and the local encoder (the low-latency
        configuration of the benchmark).

        Needs Triton; without it this prints one line and keeps eager mode. Side effects
        (documented, process-global): torch._dynamo.config.suppress_errors is set so that a
        compile failure falls back to eager, and streaming=True permanently replaces the LM
        step / local encoder / caption K/V builder of this pipeline's model with compiled
        versions (offline generate() then uses them too: same model, slightly different
        floating-point results than eager). Calling it again is a no-op."""
        if not self.triton:
            print("[livefoley] running without Triton: torch.compile skipped")
            return self
        if self._compiled is not None:
            if streaming and self._compiled != "streaming":
                _compile_streaming(self.model)
                self._compiled = "streaming"
            return self
        try:
            from torch.utils._triton import has_triton
            ok = has_triton()
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            print("[livefoley] torch.compile needs a working Triton install; continuing without compilation")
            return self
        try:
            import torch._dynamo
            torch._dynamo.config.suppress_errors = True
            m = self.model
            m.feat_decoder.estimator = torch.compile(m.feat_decoder.estimator, mode="reduce-overhead",
                                                     fullgraph=False)
            self._compiled = "dit"
            if streaming:
                _compile_streaming(m)
                self._compiled = "streaming"
        except Exception as e:  # noqa: BLE001
            print(f"[livefoley] torch.compile unavailable ({type(e).__name__}: {e}); running eager")
        return self

    # ------------------------------------------------------------------ offline
    @torch.inference_mode()
    def generate_from_grid_rows(self, grid_rows: torch.Tensor, n_frames: int, hop: str = "016",
                                text_feats: Optional[torch.Tensor] = None, cfg: float = 6.0,
                                steps: int = 20, seed: Optional[int] = 0):
        """0.08 s grid rows (n_rows, 8, 768) -> (wav (2, N) fp32 cpu, latents (1, T, 4, 64)).
        N = 3840 * T with T = number of 80 ms tokens."""
        m = self.model
        n_frames = min(int(n_frames), self.cfg.model.max_tokens)
        rows = V.select_rows(grid_rows, n_frames, hop)
        rows = rows.unsqueeze(0).to(self.device).float()
        m.set_hop(hop)
        if seed is not None:
            torch.manual_seed(int(seed))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok = m.reduce_sync_windows(rows, hop)
            n_frames = min(n_frames, tok.shape[1])      # hop 032: n % 4 == 2 drops the last 0.16 s
            patches = m.generate(tok[:, :n_frames], n_steps=n_frames, inference_timesteps=steps,
                                 cfg_value=float(cfg), text_feats=text_feats)
            z = patches.reshape(1, -1, patches.shape[-1])
            with torch.autocast("cuda", enabled=False):
                wav = self.vae.decode_latents(z.float())[0].float().cpu()
        return wav, patches

    def generate(self, video: str, caption: Optional[str] = None, hop: str = "016", cfg: float = 6.0,
                 steps: int = 20, seed: Optional[int] = 0, work_dir: Optional[str] = None,
                 max_seconds: float = V.MAX_SECONDS, frontend_chunk: int = 0):
        """Video file (+ optional caption) -> dict(wav (2, N) fp32 cpu, sample_rate, seconds).
        At most the first 9.92 s of the video are used (longer inputs: warning)."""
        import tempfile
        ctx = tempfile.TemporaryDirectory() if work_dir is None else contextlib.nullcontext(work_dir)
        with ctx as wd:
            rows, n_frames, _ = self.video_to_grid_rows(video, wd, max_seconds, frontend_chunk)
            tf = self.encode_caption(caption)
            wav, _ = self.generate_from_grid_rows(rows, n_frames, hop, tf, cfg, steps, seed)
        return {"wav": wav, "sample_rate": self.sample_rate, "seconds": wav.shape[-1] / self.sample_rate}

    # ------------------------------------------------------------------ streaming
    def start_stream(self, hop: str = "016", caption: Optional[str] = None, max_seconds: float = V.MAX_SECONDS,
                     cfg: float = 6.0, steps: int = 20, context_patches: int = 8,
                     seed: Optional[int] = 0) -> "StreamingSession":
        """Start a real-time session (see StreamingSession). max_seconds <= 9.92: a stream
        produces at most 124 chunks (9.92 s); start a new session to continue.
        context_patches: left context (in 80 ms patches) of the sliding-window VAE decode,
        a quality / latency knob (8 = lowest latency, 32 = closer to the offline decode)."""
        return StreamingSession(self, hop, self.encode_caption(caption), max_seconds, cfg, steps,
                                context_patches, seed)


def _compile_streaming(m: LiveFoleyModel):
    """Compile the per-step LM forward and the local encoder with CUDA graphs. Text K/V
    are padded to max_tokens (masked) so a single static shape serves every caption."""
    import torch.nn.functional as F

    p = next(m.parameters())
    m.base_lm.setup_cache(2, m.config.max_length, p.device, p.dtype)
    m._cache_ready = True
    lm_eager = m.base_lm.forward_step
    lm_comp = torch.compile(lm_eager, mode="reduce-overhead", fullgraph=True, dynamic=False)
    m.base_lm.forward_step = lambda x, pos, text_kv=None, text_mask=None: lm_comp(
        x, pos, text_kv=text_kv, text_mask=text_mask)
    m.feat_encoder.forward = torch.compile(m.feat_encoder.forward, mode="reduce-overhead",
                                           fullgraph=True, dynamic=False)
    P = int(m.config.text_cond.max_tokens)
    btc = m.build_text_cond

    def btc_padded(text_feats, text_len, dtype):
        kv, mask = btc(text_feats, text_len, dtype)
        L = mask.shape[1]
        if L < P:
            kv = [(F.pad(k, (0, 0, 0, P - L)), F.pad(v, (0, 0, 0, P - L))) for k, v in kv]
            mask = F.pad(mask, (0, P - L), value=False)
        return kv, mask
    m.build_text_cond = btc_padded


class StreamingSession:
    """Real-time generation from incoming 25 fps frames (at most 9.92 s per session).

        sess = pipe.start_stream(hop="008")
        for frame in camera:                      # uint8 (3, 224, 224), one every 40 ms
            sess.push_frames(frame[None])         # stores the frame, encodes completed windows
            for chunk in sess.pop_chunks():       # (2, 3840) fp32 = 80 ms of 48 kHz audio
                play(chunk)
        sess.close()

    push_frames() is eager: frames are stored immediately (the first frame and the last 16
    are kept) and every 2 / 4 / 8 frames (hop 008 / 016 / 032) one 16-frame Synchformer
    window completes and is reduced to 1 / 2 / 4 video tokens. pop_chunks() then generates,
    decodes and yields one chunk per available token, each as soon as it is ready (patch i
    only needs video tokens 0..i). Frames that arrive after the session has produced its
    T = max_seconds * 12.5 chunks are ignored (check `done`).

    Streaming output differs from offline inference.py output even with the same seed: the
    Synchformer runs on one window at a time (other GEMM kernels than the offline 124-window
    batch) and the sliding-window VAE decode (context_patches) is an approximation of the
    whole-clip decode."""

    def __init__(self, pipe: LiveFoleyPipeline, hop, text_feats, max_seconds, cfg, steps,
                 context_patches, seed):
        m = pipe.model
        if pipe.synchformer is None:
            raise RuntimeError("streaming needs the Synchformer (load_synchformer=True)")
        self.pipe, self.hop = pipe, hop
        self.hop_frames = V.HOP_FRAMES[hop]
        self.tokens_per_window = self.hop_frames // 2
        self.T = V.tokens_for_seconds(V.check_max_seconds(max_seconds))
        self.T -= self.T % self.tokens_per_window
        if self.T < self.tokens_per_window:
            raise ValueError(f"max_seconds={max_seconds} is shorter than one hop")
        m.set_hop(hop)
        if seed is not None:
            torch.manual_seed(int(seed))
        p = next(m.parameters())
        self.tokens = torch.zeros(1, self.T, m.config.sync_config.feature_dim, device=p.device, dtype=p.dtype)
        self.n_tokens = 0
        self.n_windows = 0
        self.n_frames = 0
        self._first = None                    # first frame (pads the stream-head windows)
        self._recent = []                     # last 16 frames
        self.vae = StreamingVAEDecoder(pipe.vae, m.patch_size, context_patches)
        self._ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        self._gen = m.generate_streaming(self.tokens, n_steps=self.T, inference_timesteps=steps,
                                         cfg_value=float(cfg), text_feats=text_feats)
        self.n_patches = 0
        self._closed = False

    @torch.inference_mode()
    def _encode_window(self):
        """The window ending at the newest frame -> append its tokens."""
        n = self.n_frames
        if n < 16:
            win = [self._first] * (16 - n) + self._recent
        else:
            win = self._recent[-16:]
        x = torch.stack(win, dim=1).unsqueeze(0).unsqueeze(0).to(self.pipe.device, non_blocking=True)
        x = V.normalize_frames_u8(x, torch.float32)                     # (1, 1, 3, 16, 224, 224)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = self.pipe.synchformer(x)
        if not torch.isfinite(f).all():
            with torch.autocast("cuda", enabled=False):
                f = self.pipe.synchformer(x)
        row = f.float().to(torch.float16).float().reshape(1, 8, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok = self.pipe.model.sync_bridge.forward_window(row, self.n_windows)
        k = min(self.tokens_per_window, self.T - self.n_tokens)
        self.tokens[:, self.n_tokens:self.n_tokens + k] = tok[:, :k].to(self.tokens.dtype)
        self.n_tokens += k
        self.n_windows += 1

    def push_frames(self, frames_u8: torch.Tensor) -> int:
        """Store frames (F, 3, 224, 224) uint8 and encode every window they complete.
        Returns the number of audio chunks that are now ready to be popped."""
        if self._closed:
            raise RuntimeError("session is closed")
        for fr in frames_u8:
            if self.n_tokens >= self.T:
                break
            if self._first is None:
                self._first = fr
            self._recent.append(fr)
            if len(self._recent) > 16:
                self._recent.pop(0)
            self.n_frames += 1
            if self.n_frames % self.hop_frames == 0:
                self._encode_window()
        return self.n_tokens - self.n_patches

    def pop_chunks(self):
        """Generate and yield (2, 3840) fp32 cpu chunks for every token pushed so far."""
        while self.n_patches < self.n_tokens:
            with torch.inference_mode(), self._ctx:
                patch = next(self._gen)
                chunk = self.vae.push(patch)[0].cpu()
            self.n_patches += 1
            yield chunk

    def step(self, frames_u8: torch.Tensor) -> list:
        """push_frames + all ready chunks as a list."""
        self.push_frames(frames_u8)
        return list(self.pop_chunks())

    def close(self):
        if not self._closed:
            self._gen.close()
            self._closed = True

    @property
    def done(self) -> bool:
        return self.n_patches >= self.T
