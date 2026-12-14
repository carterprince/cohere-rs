# cohere-rs

Fast inference for [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) GGUF models
(the `cohere_v2` files produced by [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)) in Rust, on
[candle](https://github.com/huggingface/candle) plus hand-written CUDA kernels. Includes a push-to-talk dictation
daemon for Linux desktops.

Tested with Nano (Q8_0, Q5_K_M, Q4_K_M, BF16). Output matches transcribe.cpp token for token on Q8_0 and Q4_K_M.

## Speed

RTX 3090, 137 short dictation clips (median per clip, including mel):

| | Q8_0 | Q4_K_M |
|---|---|---|
| transcribe.cpp (CUDA) | ~19.8 ms | ~19 ms |
| cohere-rs | 10.3 ms | 10.3 ms |

How:

- Encoder projections run as f16 tensor-core GEMMs (cuBLAS) with f32 accumulation; norms, RoPE, attention,
  the GLU/depthwise conv/BatchNorm block and SwiGLU are fused CUDA kernels.
- Each decoder step is captured once per utterance as a CUDA graph (quantized MMVQ matmuls, fused attention and
  norms, on-device argmax) and replayed; the host only checks for end-of-sequence every few steps.
- The log-mel front end runs on the CPU with a sparse filterbank.

## Build

NVIDIA (the fast path): needs the CUDA toolkit (`nvcc` at `/usr/local/cuda/bin/nvcc`, or set `NVCC`). The kernels
are compiled for the installed GPU (override with `CUDA_COMPUTE_CAP=86` etc.).

```bash
cargo build --release
```

Other GPUs (AMD, Intel): the `vk` feature runs the model on its own Vulkan compute shaders (same CLI and daemon).
Projections are int8 dot-product kernels on Q8_0 weights (other quant types are requantized to Q8_0 at load), and
decoder steps replay a pre-recorded command buffer. Needs `glslc` (Fedora: `glslc`). On a Radeon 660M (Ryzen 5
6650U), Nano Q8_0 takes 48 ms for a 0-3 s clip and 238 ms for 10 s+, about 1.4-1.8x faster than transcribe.cpp's
Vulkan backend.

```bash
cargo build --release --no-default-features --features vk
```

## Transcribe files

```bash
cohere-rs -m model-Q8_0.gguf [--style verbatim|clean] [-l en|auto] clip.wav ...
```

Input is 16 kHz mono WAV. Prints one JSON line per file with the text and timings.

Long audio is handled exactly like the reference processor (Transformers `cohere_asr_v2`): audio over 30 s is cut
into chunks of at most 35 s, each split at the start of the quietest 0.1 s window in the chunk's last 5 s; every chunk
is transcribed on its own and the texts are joined with a space (no separator for Chinese and Japanese). The
parameters come from the GGUF. `cohere-rs splits -m MODEL.gguf WAV...` prints the chunk ranges. On 92 test files
(up to 10 min) the ranges match the reference to the sample.

## Dictation daemon

```bash
cohere-rs daemon -m model-Q8_0.gguf
```

Hold **F14** to record from the default PipeWire source and release to transcribe; the text is pasted into the
focused window (clipboard and primary selection are set, Shift+Insert is sent, then both are restored).
**Escape** while recording cancels. Text the model marks as yelled with square brackets (`it's [popping off]!`) is pasted in caps without the brackets (`it's POPPING OFF!`); a stray bracket is dropped. The saved history keeps the raw text. Presses shorter than 0.25 s are ignored. Recordings are cleaned up before
transcription: the first 50 ms are dropped (some laptop microphones start with a loud burst when they wake) and DC
offset is removed. The last 100 dictations are kept in `~/.local/share/cohere-rs/history/` as 16 kHz WAV files,
each with a `.txt` of its transcript, e.g. to label later as training data.

Requirements: read access to `/dev/input` (the `input` group), `pw-record`, `xclip` (or `wl-clipboard`), and
`ydotool` with `ydotoold` running. The clipboard goes through XWayland with `xclip` when there is an X display:
on GNOME, `wl-copy`/`wl-paste` have to take keyboard focus for a moment, which flickers the focused window. Most keyboards have no F14, so remap a key to it, e.g. Right Shift with a udev hwdb rule:

```
evdev:input:b0003*
 KEYBOARD_KEY_700e5=f14
```

## License

Apache-2.0
