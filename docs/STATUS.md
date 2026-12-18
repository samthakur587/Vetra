# MEngine Status

## Current Phase
- **Phase 1: Reference + Converter** — **COMPLETE (7 / 7 tasks done: `MENG-12`–`MENG-18`)**.
- **Phase 2: Quantized CPU Engine (INT4 + SIMD + ThreadPool + Zero-Alloc Decode)** — **COMPLETE (5 / 5 tasks done: `MENG-19`–`MENG-23`)**.
- **Next**: **Phase 3 — Android Studio Chatbot App, JNI Bridge, Kotlin AAR & On-Device `arm64-v8a` Validation**.

## Recorded Assumptions & Environment
- Workspace root `/home/cdac/MEngine` is the repository root.
- Host machine: Linux `x86_64`, AMD Ryzen 7 5825U (16 logical threads, 8 physical/big cores, AVX2 + FMA + F16C).
- Android NDK installed at `/home/cdac/Android/Sdk/ndk/30.0.16248370` (Clang 21.0.0) for `arm64-v8a` cross-compilation (`android-29`, 16 KB page alignment).
- Local cached HF snapshot `Qwen/Qwen2.5-0.5B-Instruct` (`~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*`) used for conversion, golden parity, and perplexity/throughput benchmarks.
- Python venv `/home/cdac/hindsight/.venv/bin/python` (`torch`, `transformers`, `safetensors`, `numpy`, `pytest`) used for converter, quantizer, and HF parity harness.
- Host sandbox blocks `ptrace` for LeakSanitizer; ASan/UBSan builds and tests run cleanly with `ASAN_OPTIONS=detect_leaks=0`.

---

## Completed Tasks — Phase 1 (`MENG-12`–`MENG-18`)

### MENG-12: Core CMake build system, C ABI header & C++17 utilities
- `CMakeLists.txt` enforcing C++17, `-Wall -Wextra -Werror`, `-fno-exceptions -fno-rtti`, `LLM_ENABLE_ASAN`, and Android `arm64-v8a` with `-Wl,-z,max-page-size=16384`.
- Frozen public C API header `include/llm/llm.h` (`llm_create`, `llm_generate`, `llm_cancel`, `llm_get_stats`, `llm_destroy`).
- Zero-dependency utilities in `src/util/` (`status.h`, `logging.h/.cpp`, `timers.h`, `json.h/.cpp`).

### MENG-13: Generic `ArchSpec`, Qwen2 spec, `mmap` `.llmpk` loader & `Decoder`
- Pure-data `ArchSpec` (`src/model/arch_spec.h`), registry & JSON deserializer (`src/model/arch_registry.cpp`), Qwen2 family defaults (`src/model/archs/qwen2.cpp`).
- Zero-copy POSIX `mmap` `.llmpk` v1/v2 reader (`src/model/weights_loader.cpp`) enforcing magic, bounds, and 64-byte tensor alignment.
- Single generic decoder (`src/model/decoder.cpp`) with zero `model_type` conditionals.

### MENG-14: Scalar FP32 reference ops & runtime primitives
- Readable scalar FP32 reference ops (`src/ops/scalar_ops.cpp`): FP16/BF16 conversion, embeddings, RMSNorm, LayerNorm, Linear (`FP32`/`FP16`/`BF16`/`INT8`/`INT4_G32`), RoPE (NEOX & Interleaved + scaling), GQA Attention (causal, sliding window, softcap), activations (SiLU/GELU/ReLU), residual add, softcap.
- 64-byte aligned bump `Arena` (`src/runtime/arena.cpp`), preallocated `KvCache` (`src/runtime/kv_cache.cpp`), and `Sampler` (`src/runtime/sampler.cpp`).

### MENG-15: Byte-level BPE tokenizer, Unicode NFC, chat template & streaming detokenizer
- Compact Unicode 15.x tables (`tools/gen_unicode_tables.py` -> `src/tokenizer/unicode_tables.inc`), UAX #15 NFC normalizer, O(N) added-token trie, Qwen2/Llama3/GPT-2 pre-tokenization, UTF-8-safe `StreamingDetokenizer`, and metadata-driven `ChatTemplate`.
- **Verified**: `549/549` (and `520/520` in golden pytest) exact token ID matches vs HF `AutoTokenizer`; `4/4` exact matches vs HF `apply_chat_template`.

### MENG-16: Session lifecycle, public C API implementation & `llm_cli` runner
- `src/runtime/session.h/.cpp`, `src/c_api.cpp`, `src/cli/main.cpp` supporting `--backend`, `--threads`, `--kv-dtype`, `--info`, `--prompt`, `--messages-json`, `--dump-logits`, `--dump-layers`, `--stats`.

### MENG-17: HF-to-`.llmpk` converter & Qwen2 family mapping
- `tools/llmpk_format.py`, `tools/families/base.py`, `tools/families/qwen2.py`, `tools/convert.py`.
- Converted `Qwen2.5-0.5B-Instruct` -> `qwen2.5-0.5b-fp16.llmpk` (`290` tensors, `946.09 MiB`).

### MENG-18: Phase 1 Gate — GoogleTest ASan/UBSan Suite & HF Golden Parity Harness
- Added GoogleTest unit tests: `tests/test_json.cpp`, `tests/test_ops.cpp`, `tests/test_llmpk.cpp`, `tests/test_tokenizer.cpp`, `tests/test_decoder.cpp`.
- Added `tools/compare_logits.py` and `tests/test_qwen2_golden.py`.
- **Verified evidence**:
  - Debug+ASan/UBSan (`build-asan`): **19/19 Phase 1 tests PASSED** (`ASAN_OPTIONS=detect_leaks=0`).
  - **FP32 logits vs HF FP32**: `max_logit_err = 9.09e-05` (`<= 1e-3` gate), `cos_sim = 0.99999988`, `top1_match = True`.
  - **FP16 `.llmpk` vs HF (fp16-cast)**: `max_logit_err = 1.06e-04`, `cos_sim = 0.99999988`, `top1_match = True`.
  - **64-token greedy parity vs HF (5 diverse prompts, `repetition_penalty=1.0`)**: **5/5 prompts 100% token-for-token identical** (7, 64, 53, 64, 55 tokens).

---

## Completed Tasks — Phase 2 (`MENG-19`–`MENG-23`)

### MENG-19: Quantized Weight Formats (`Q4Block4x32`, `Q8Block1x32`) & Offline Repacking (`.llmpk` v2)
- `src/ops/quant_types.h`: `Q4Block4x32` (72 B: 4 output rows × 32 input elements, fp16 scales + split low/high nibbles) and `Q8Block1x32` (34 B: 1×32, fp16 scale + int8) plus `Q8ActBlock32` (36 B dynamic activation block).
- `tools/quantize.py`: Vectorized **MSE-optimal** group-scale search (closed-form iterative scale refinement per 32-element group, zero runtime cost) + `.llmpk` v1→v2 converter supporting `--profile {q4_0, q4_m, q4_hq, q8_0}`.
- `tools/convert.py`: Direct conversion to `--dtype {fp16,fp32,bf16,int8,int4_g32}` with `--emb-dtype`.
- **Verified artifacts (`Qwen2.5-0.5B-Instruct`)**:
  - `qwen2.5-0.5b-fp16.llmpk` (v1): `946.09 MiB`
  - `qwen2.5-0.5b-int4.llmpk` (v2, `q4_0`): `333.82 MiB` (**2.83× smaller**)
  - `qwen2.5-0.5b-q4hq.llmpk` (v2, `q4_hq`): `454.57 MiB` (**2.08× smaller**, `<= 3%` PPL delta)

### MENG-20: Per-Op Kernel Correctness Suite (`CpuKernelsTest`) & Baselines
- `tests/test_kernels.cpp`: Validates INT4 decode matvec, INT4 tiled prefill GEMM, INT8 linear, fused RMSNorm, fused SwiGLU, fused RoPE+KV write, GQA attention across FP32/FP16/INT8 KV caches and `head_dim=64` & `head_dim=128`, and deterministic ThreadPool partitioning against scalar FP32 reference.
- **Verified**: **24/24 unit tests PASSED under Debug+ASan/UBSan** (`0.54s`) and **25/25 tests PASSED in Release** (`0.07s`).

### MENG-21: ARM64 NEON / `dotprod` / `i8mm` & x86_64 AVX2/FMA/F16C Quantized Kernels
- `src/util/cpu_features.h/.cpp`: Runtime ISA detection (`getauxval` on Linux/Android ARM64 for `HWCAP_ASIMDDP`/`HWCAP2_I8MM`, `sysctlbyname` on Apple Silicon, `__builtin_cpu_supports` on x86_64) + big-core CPU frequency topology discovery via `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`.
- `src/backends/cpu/neon_i8mm.cpp`: Dedicated ARM64 `vdotq_s32` (`q4_matvec_aarch64_dotprod`, `q8_matvec_aarch64_dotprod`) and `vmmlaq_s32` (`q4_gemm_aarch64_i8mm`) compiled with `-march=armv8.2-a+dotprod+i8mm` on `aarch64`.
- `src/backends/cpu/cpu_kernels.cpp`: Dynamic Q8 activation quantization (`quantize_activations_q8`), AVX2+FMA+F16C INT4/INT8/FP16 decode matvec & 4×4 tiled prefill GEMM, NEON/dotprod/i8mm runtime dispatch on `aarch64`, and scalar fallback.
- **Verified Android `arm64-v8a` cross-compile**: Built `build-android-arm64/` using Android NDK `30.0.16248370` (Clang 21.0.0, `android-29`) with **0 warnings** (`-Wall -Wextra -Werror -fno-exceptions -fno-rtti`); verified `llvm-readelf -l` shows `LOAD` alignment `0x4000` (16 KB page aligned).

### MENG-22: Fused Kernels, FP16/INT8 KV Cache, Perplexity & 10-Prompt Quality Gate
- Fused `rmsnorm_cpu`, fused `rope_and_kv_write_cpu` (direct write to FP32/FP16/INT8 KV cache), fused `gated_activation_cpu`, specialized decode/prefill `gqa_attention_cpu`, and activation-quantization reuse across Q/K/V and gate/up in `Decoder::forward_cpu`.
- `KvCache` upgraded (`src/runtime/kv_cache.h/.cpp`) to support `FP16` (50% memory, default on `LLM_BACKEND_CPU`: `24.00 MiB` at `max_ctx=2048`) and `INT8` (25% memory: `12.38 MiB` at `max_ctx=2048`).
- **Perplexity (`tests/data/ppl_sample.txt`, 255 tokens, `Qwen2.5-0.5B-Instruct`)**:
  - HF PyTorch FP16 (64-tok cross-check): `ppl = 51.214` vs MEngine FP16 CPU: `ppl = 51.219` (`+0.008%` exact match).
  - Full 255-token PPL comparison:
    - `FP16` (946.09 MiB, FP16 KV): `ppl = 42.328` (baseline)
    - `Q8_0` (504.45 MiB, FP16 KV): `ppl = 42.214` (`-0.27%`)
    - **`Q4_HQ`** (454.57 MiB, FP16 KV): **`ppl = 43.425` (`+2.59%`, PASS `<= 3%` gate!)**
    - `Q4_M+` (394.97 MiB, FP16 KV): `ppl = 45.234` (`+6.87%`)
    - `Q4_0` MSE-opt (333.82 MiB, FP16 KV): `ppl = 49.817` (`+17.69%`, down from `+31.8%` with naive min-max scales — expected for a tiny 0.5B model; larger 1.5B–7B models see much smaller Q4_0 PPL delta).
- **10-prompt greedy sanity check**: All 10 diverse prompts produced fluent, coherent answers on both `qwen2.5-0.5b-int4.llmpk` (`q4_0`) and `qwen2.5-0.5b-q4hq.llmpk` (`q4_hq`), with `q4_hq` improving factual recall on knowledge questions.

### MENG-23: Big-Core Pinned ThreadPool, Zero-Allocation Decode Audit & `llm_bench` CLI
- `src/backends/cpu/threadpool.h/.cpp`: Persistent big-core pinned threadpool with spin-then-park wakeup and deterministic static chunking.
- Zero-allocation decode path: preallocated `Sampler` work buffers, pre-reserved `Session` history & `StreamingDetokenizer` scratch buffers (`push_into`/`flush_into`), precomputed RoPE `inv_freq` tables, fixed bump `Arena`.
- **Zero-allocation audit (`tests/test_zero_alloc.cpp`)**: Global counting `operator new` verified **0 heap allocations** during both greedy (`temp=0`) and stochastic (`temp=0.8, top_k=40, top_p=0.9, rep_penalty=1.1`) decode loops (`ZeroAllocTest.DecodeLoopPerformsZeroHeapAllocations` PASSED).
- `bench/bench_main.cpp` (`llm_bench`): Reports cold load time, CPU ISA features, KV/Arena MiB, TTFT, prefill/decode tok/s, RSS, `--sustained-sec`, and `--eval-ppl`.

---

## Measured Phase 1 vs Phase 2 Benchmark Table (`Qwen2.5-0.5B-Instruct`, Host x86_64 Ryzen 7 5825U)

| Config | Model Size | KV Cache | Cold Load | TTFT (128 tok) | Prefill tok/s | Decode tok/s | RSS | Speedup (Decode) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 `FP16 cpu_ref` (1T, 32p/16g) | 946.09 MiB | FP32 (48.0 MiB) | 337.8 ms | 25,480 ms (32p) | 1.26 | 1.16 | 1056.7 MiB | 1.0× |
| Phase 2 `FP16 cpu` (8T) | 946.09 MiB | FP16 (24.0 MiB) | 165.4 ms | 1,298.7 ms | 98.64 | 19.93 | 1036.1 MiB | 17.2× |
| Phase 2 `INT4 q4_0` (1T) | 333.82 MiB | FP16 (24.0 MiB) | 165.6 ms | 2,591.2 ms | 49.40 | 18.61 | 424.3 MiB | 16.0× |
| Phase 2 `INT4 q4_0` (4T) | 333.82 MiB | FP16 (24.0 MiB) | 160.8 ms | 1,285.8 ms | 99.55 | 33.33 | 424.4 MiB | 28.7× |
| **Phase 2 `INT4 q4_0` (8T)** | **333.82 MiB** | **FP16 (24.0 MiB)** | **164.5 ms** | **794.6 ms** | **161.13** | **45.36** | **424.5 MiB** | **39.1×** |
| Phase 2 `INT4 q4_0` (8T, INT8 KV) | 333.82 MiB | INT8 (12.4 MiB) | 158.2 ms | 829.5 ms | 154.31 | 44.85 | 412.9 MiB | 38.7× |
| **Phase 2 `Q4_HQ` (8T, +2.59% PPL)** | **454.57 MiB** | **FP16 (24.0 MiB)** | **168.6 ms** | **1,599.7 ms** | **80.02** | **35.90** | **545.2 MiB** | **30.9×** |

- **Sustained decode stability (`INT4 q4_0`, 8T, 15s)**: `687` tokens generated at **`45.75 tok/s` average** (`45.62` at 5s, `46.07` at 10s), **0.00 MiB RSS drift** (flat `424.45 MiB`).

---

## Known Issues & Notes
- **On-device ARM64 runtime benchmarks pending Phase 3**: `build-android-arm64/` cross-compiles cleanly with `dotprod` + `i8mm` + 16 KB ELF alignment, and awaits execution on a physical Android `arm64-v8a` device (or Android Studio emulator) to measure real Snapdragon/Dimensity/Exynos tok/s and 10-minute thermal behavior.
- **Sub-1B pure `q4_0` sensitivity**: On tiny 0.5B models like `Qwen2.5-0.5B-Instruct`, pure `q4_0` has higher perplexity sensitivity (`+17.7%` even with MSE scales); use `--profile q4_hq` (`+2.59%` PPL, `454.6 MiB`, `35.9 tok/s`) when quality parity is prioritized, or `--profile q4_0` (`333.8 MiB`, `45.4 tok/s`) when minimum RAM/maximum speed is prioritized.

## Next Steps (Phase 3 — Android Studio Chatbot & Mobile Integration)
1. **Completed (`bindings/android/`)**: Built standalone reusable Android Library module (`com.mengine:mengine-android:0.1.0`), verified zero-warning C++/Kotlin build with Gradle 9.6.0 / AGP 9.5.0 / NDK `30.0.16248370`, produced **`mengine-release.aar` (`189 KB` compressed, stripped `libllm_jni.so` = `424 KB`, `0x4000` 16 KB ELF LOAD alignment)**, and published to `mavenLocal()` (`~/.m2/repository/com/mengine/mengine-android/0.1.0/`).
2. Build Android Studio chatbot app (Material 3 / Jetpack Compose chat UI, model picker/loader, streaming tokens, TTFT & tok/s HUD, Stop button, thermal/memory stats) consuming `com.mengine:mengine-android:0.1.0`.
3. Push `qwen2.5-0.5b-int4.llmpk` (334 MiB) or `qwen2.5-0.5b-q4hq.llmpk` (455 MiB) to Android device/emulator and run live on-device chat + `llm_bench` benchmarks.
