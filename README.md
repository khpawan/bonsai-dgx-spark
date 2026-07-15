# Running PrismML Bonsai 27B with CUDA on NVIDIA DGX Spark (GB10)

> **TL;DR:** PrismML's pre-built binaries don't include CUDA for ARM64. Here's how to build from source and get ~28 tok/s (3.7x faster than CPU-only) on the DGX Spark's Blackwell GPU.

## The Problem

PrismML's [Bonsai Demo](https://github.com/PrismML-Eng/Bonsai-demo) ships pre-built `llama-server` binaries, but the CUDA builds are x64-only. On the DGX Spark (ARM64 Grace + Blackwell GPU), setup falls back to CPU — giving you ~7.5 tok/s for Ternary-Bonsai-27B. Not great.

## The Fix: Build from PrismML's llama.cpp Fork

Bonsai's custom ternary/binary quantization kernels live in PrismML's fork of llama.cpp. Standard upstream llama.cpp won't work. You need to build from their `prism` branch with CUDA targeting `sm_121` (Blackwell compute capability 12.1).

### Prerequisites

The DGX Spark ships with CUDA 13.0 and `build-essential`. Verify:

```bash
/usr/local/cuda/bin/nvcc --version
# Should show: Build cuda_13.0.r13.0/compiler.*

# If nvcc isn't on PATH:
export PATH=/usr/local/cuda/bin:$PATH
```

### Clone & Build

```bash
# Clone the PrismML fork (prism branch has the custom kernels)
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git prismml-llama-cpp
cd prismml-llama-cpp

# Configure with CUDA for Blackwell
mkdir build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_F16=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc

# Build (takes ~10-15 min on the Grace CPU's 20 cores)
cmake --build . --config Release -j$(nproc)
```

You should see in the cmake output:
```
-- Replacing 121 in CMAKE_CUDA_ARCHITECTURES with 121a
-- Using CMAKE_CUDA_ARCHITECTURES=121a CMAKE_CUDA_ARCHITECTURES_NATIVE=121a-real
-- Including CUDA backend
```

### Download the Model

If you haven't already run the Bonsai Demo setup:

```bash
# Option 1: Use the demo's downloader
cd /path/to/Bonsai-demo
BONSAI_MODEL=27B BONSAI_FAMILY=ternary ./scripts/download_models.sh

# Option 2: Direct from HuggingFace
huggingface-cli download prism-ml/Ternary-Bonsai-27B-gguf \
  --include "*Q2_0*" "*mmproj*" \
  --local-dir ./models
```

### Run with GPU Offload

```bash
./build/bin/llama-server \
  -m /path/to/Ternary-Bonsai-27B-Q2_0.gguf \
  --mmproj /path/to/Ternary-Bonsai-27B-mmproj-Q8_0.gguf \
  --host 0.0.0.0 --port 8090 \
  -c 8192 \
  -ngl 99 \
  --threads 10
```

Key flags:
- `-ngl 99` — offload all layers to GPU (critical!)
- `--mmproj` — enables vision (Bonsai 27B is a VLM)

### Verify GPU is Active

Check the server log for:
```
CUDA0 : NVIDIA GB10 (124610 MiB, 107369 MiB free)
BLACKWELL_NATIVE_FP4 = 1
```

## Benchmark Results

| Metric | CPU-only | CUDA GPU |
|--------|----------|----------|
| **Throughput** | ~7.5 tok/s | **~28 tok/s** |
| **500 token generation** | ~67s | **18s** |
| **Model memory** | ~10 GB | ~10 GB |
| **Quality** | Identical | Identical |

**3.7x speedup** with GPU acceleration.

### Test Output (Confidential Computing prompt)

> **Prompt:** "Explain confidential computing in 3 sentences. Be precise and technical."

> **Bonsai 27B (Ternary, CUDA):** "Confidential computing utilizes hardware-enforced Trusted Execution Environments (TEEs), such as Intel SGX or AMD SEV, to create isolated execution domains where code and data are encrypted at rest, in use, and in transit. This architecture ensures that only the designated workload can access its own confidential information, preventing unauthorized access or modification by the host OS, hypervisor, or cloud infrastructure providers. The result is strong data privacy and integrity guarantees across untrusted environments, including multi-tenant cloud deployments."

Technically accurate response from a **6 GB model**. Correctly identifies SGX/SEV, mentions data-in-use encryption, and understands the threat model (untrusted host/hypervisor).

## System Info

- **Hardware:** NVIDIA DGX Spark (Grace Blackwell GB10)
  - ARM64 Grace CPU (20 cores)
  - Blackwell GPU (sm_121, compute capability 12.1)
  - 128 GB unified memory
- **Software:** Ubuntu, CUDA 13.0, cmake 3.x, gcc 13.3
- **Model:** Ternary-Bonsai-27B-Q2_0.gguf (~6 GB)

## Notes

- The DGX Spark uses unified memory — `nvidia-smi` shows `[N/A]` but CUDA works fine via `nvcc`
- Bonsai 27B supports vision, tool calling, and thinking mode
- Thinking mode works but uses extra tokens for reasoning chains. Disable with `"chat_template_kwargs": {"enable_thinking": false}` for direct answers
- The model can coexist with other services (vLLM, Ollama) if you have enough memory headroom

## Credits

- [PrismML](https://prismml.com) for Bonsai and the custom llama.cpp fork
- Build instructions adapted from [Grok's](https://x.com/gaborcselle/status/1921274044846174703) suggestions with corrections for the actual GB10 environment
