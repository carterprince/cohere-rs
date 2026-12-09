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

Other GPUs (AMD, Intel): the `vulkan` feature runs the model through
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)'s Vulkan backend instead (same CLI and daemon).
Needs cmake, a C++ compiler, `glslc` and the Vulkan headers (Fedora: `cmake gcc-c++ glslc vulkan-loader-devel
vulkan-headers spirv-headers-devel`). On a Radeon 680M-class integrated GPU, Nano Q8_0 takes ~100 ms per clip.

```bash
cargo build --release --no-default-features --features vulkan
```

## Transcribe files

```bash
cohere-rs -m model-Q8_0.gguf [--style verbatim|clean] [-l en|auto] clip.wav ...
```

Input is 16 kHz mono WAV. Prints one JSON line per file with the text and timings.

## Dictation daemon

```bash
cohere-rs daemon -m model-Q8_0.gguf
```

Hold **F14** to record from the default PipeWire source and release to transcribe; the text is pasted into the
focused window (clipboard and primary selection are set, Shift+Insert is sent, then both are restored).
**Escape** while recording cancels. Presses shorter than 0.25 s are ignored.

Requirements: read access to `/dev/input` (the `input` group), `pw-record`, `wl-clipboard`, and `ydotool` with
`ydotoold` running. Most keyboards have no F14, so remap a key to it, e.g. Right Shift with a udev hwdb rule:

```
evdev:input:b0003*
 KEYBOARD_KEY_700e5=f14
```

## License

Apache-2.0
