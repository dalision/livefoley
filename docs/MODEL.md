# Model

Audio is represented by a fully causal 48 kHz stereo VAE (50 Hz, 64-d latents). An autoregressive transformer LM (28 layers, 2048-d) runs at 12.5 Hz. Each step it reads the embedding of the previous 80 ms latent patch together with the current video token, and a per-layer text cross-attention block attends to a frozen flan-t5-base caption encoding (or a learned null token). A small history-only local diffusion transformer then denoises the next patch of 4 latents with 20 Euler steps from the window [clean patch i-2 | clean patch i-1 | noisy patch i], conditioned per patch on the LM state and the video token. It never reads anything after patch i. At inference, noise with k_inf = 0.15 is added to the LM's audio history (as in the paper).

Video tokens come from a frozen Synchformer visual tower applied to 0.64 s windows (16 frames) of 25 fps frames that slide with a hop of 0.08 s, 0.16 s or 0.32 s. A small reducer turns each window into exactly one token per 80 ms, and one model serves all three hops. A larger hop gives the reducer fresher context per window and slightly better synchronisation (DeSync) at the cost of latency.

* Classifier-free guidance contrasts (caption, video) with (null caption, null video) at a default scale of 6.
* A caption sharpens the sound category (better KL, IS, IB in the README results table). It can be replaced mid-stream with `set_text()` without touching the audio history.
* The model is streaming by construction. The causal LM, history-only local DiT and causal VAE mean patch i only depends on video up to its own window. First audio is produced ~0.16 s after the first frame at hop 0.08 s on one A800 (see [STREAMING.md](STREAMING.md#latency)).
* Training windows are at most 9.92 s, so a clip or a stream is limited to 9.92 s (124 tokens of 80 ms).
* The packed checkpoint (`livefoley.safetensors`, 5.0 GiB / 5.4 GB) contains the generator (bf16), VAE decoder (fp32), Synchformer tower (fp32) and flan-t5-base encoder (bf16). The `config.json` file rebuilds all four networks.

See the [paper](https://arxiv.org/abs/2611.05988) for training details. Training code is not part of this repository.
