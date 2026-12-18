# MEngine — Project Documentation

> **Last updated:** November 20, 2026  
> **Current stage:** Phase 1 — Reference Engine & Converter (`6/7` Phase 1 tasks complete)  
> **Notion Hub:** [Mobile LLM Inference Engine](https://app.notion.com/p/41e7439e92e6806b91def100ab30156f?pvs=204)

---

## 1. What I Am Building

**MEngine (**`llm_engine`**)** is a from-scratch, clean-room **on-device LLM inference engine written in C++17**, engineered specifically for smartphones (**Android** `arm64-v8a` **first**, **iOS Apple Silicon next**).

It is **not** a general-purpose ML framework (no graph IR, no ONNX importer, no training ops, no vendored code from `llama.cpp`, `ggml`, `MNN`, `ncnn`, `ExecuTorch`, or `ONNX Runtime`). Every architectural decision is made for phones:

### Mobile-First Design Principles

1. **Memory is the budget:** Weights are memory-mapped (`mmap`) directly from disk, one preallocated bump `Arena` holds forward scratch buffers, `KvCache` is preallocated at session creation, and the decode loop performs **zero heap allocations**.
2. **Batch size = 1 specialization:** Token decode is memory-bandwidth/latency-bound matvec; prompt prefill is compute-bound GEMM. Both paths are optimized independently.
3. **Sustained throughput beats peak:** Mobile thermal throttling is treated as a first-class constraint. Thread count, big-core affinity, and backend selection are runtime-configurable.
4. **Startup is a feature:** Zero-copy `mmap`, offline-packed weights, and persisted GPU pipeline caches (`VkPipelineCache`) keep cold load times minimal.
5. **Small, clean native binary:** Strict C++17 with `-Wall -Wextra -Werror`, `-fno-exceptions`, `-fno-rtti`, minimal dependencies, plain C ABI (`include/llm/llm.h`), `arm64-v8a` only on Android, and 16 KB ELF page alignment (`-Wl,-z,max-page-size=16384`).

### Multi-Family Architecture (`ArchSpec`)

The reference model is **Qwen2.5-0.5B-Instruct**, but the engine is built to run **multiple decoder-only families** (Qwen3, Llama 3.x, Mistral, Gemma, Phi, SmolLM, etc.) with **one generic decoder** (`src/model/decoder.cpp`) driven purely by a data structure (`ArchSpec` in `src/model/arch_spec.h`):

- **Normalization:** `RMSNorm` or `LayerNorm`, configurable epsilon, Gemma-style `1 + w` weight offset, pre-norm vs sandwich norms.
- **Attention:** `n_heads`, `n_kv_heads` (GQA/MQA/MHA), explicit `head_dim`, QKV/O biases, QK-norm, per-layer sliding window, attention logit softcap, custom scale.
- **RoPE:** `Neox` (half-rotate) vs `Interleaved`, partial rotary factor, scaling (`None`, `Linear`, `NTK`, `YaRN`, `Llama3`), per-layer theta (`Global` vs `Local`).
- **FFN:** `SwiGLU`, `GeGLU`, or plain `MLP`; `SiLU`, `GELU`, `GELU_Tanh`, or `ReLU`; configurable intermediate size and bias.
- **Embeddings:** Tied vs untied `lm_head`, embedding scale, final logit softcap.
- **Per-layer pattern:** Uniform global or alternating local/global layers.

Adding a new model family requires **only** a family defaults file in `src/model/archs/<family>.cpp`, a converter mapping in `tools/families/<family>.py`, registry wiring, and golden parity tests — **zero changes to core runtime, ops, or backends**.

### Self-Contained `.llmpk` Weight Format

Models are converted offline from Hugging Face `safetensors` into a single little-endian `.llmpk` binary:

- **64-byte header:** magic (`LLMPK\0\0\0`), `format_version`, `weight_layout_version` (so v1 FP16 and v2 NEON-packed INT4 coexist), section offsets.
- **Embedded JSON metadata:** resolved `ArchSpec`, quantization config, full tokenizer data (vocab, merges, added tokens, normalizer/pre-tokenizer settings), and structured chat template (zero Jinja at runtime).
- **Canonical tensor table + 64-byte aligned tensor payloads:** the runtime never sees Hugging Face tensor names and needs no `config.json` or Python.

---

## 2. What Is Done Now

**6 of 7 Phase 1 tasks are complete, compiled cleanly, and verified end-to-end.**

### Completed Tasks & Implemented Modules

| Notion Task | Scope | Key Files Implemented |
| :--- | :--- | :--- |
| **MENG-12** (Done) | Build system, frozen public C ABI & zero-dep C++17 utilities | `CMakeLists.txt`, `AGENTS.md`, `include/llm/llm.h`, `src/util/{status.h,logging.h,logging.cpp,timers.h,json.h,json.cpp}` |
| **MENG-13** (Done) | Pure-data `ArchSpec`, registry, Qwen2 defaults, `mmap` `.llmpk` loader & generic `Decoder` | `src/model/{arch_spec.h,arch_registry.h,arch_registry.cpp,weights_loader.h,weights_loader.cpp,decoder.h,decoder.cpp}`, `src/model/archs/qwen2.cpp` |
| **MENG-14** (Done) | Scalar FP32 reference ops & preallocated runtime primitives | `src/ops/{ops.h,scalar_ops.cpp}`, `src/runtime/{arena.h,arena.cpp,kv_cache.h,kv_cache.cpp,sampler.h,sampler.cpp}` |
| **MENG-15** (Done) | Unicode 15.x NFC normalizer, byte-level BPE tokenizer, streaming UTF-8 detokenizer & structured chat template | `tools/gen_unicode_tables.py`, `src/tokenizer/{unicode_tables.inc,unicode_nfc.h,unicode_nfc.cpp,tokenizer.h,bpe_tokenizer.h,bpe_tokenizer.cpp,chat_template.h,chat_template.cpp}` |
| **MENG-16** (Done) | `Session` lifecycle, plain C ABI implementation & `llm_cli` runner | `src/runtime/{session.h,session.cpp}`, `src/c_api.cpp`, `src/cli/main.cpp` |
| **MENG-17** (Done) | HF-to-`.llmpk` v1 converter & Qwen2 family mapping | `tools/llmpk_format.py`, `tools/families/{__init__.py,base.py,qwen2.py}`, `tools/convert.py` |

### Verified Evidence So Far

- **Strict compilation:** Both Release (`-O2`) and Debug+ASan/UBSan builds pass with **0 warnings / 0 errors** under `-Wall -Wextra -Werror -fno-exceptions -fno-rtti`.
- **Model conversion &** `mmap` **load:** Converted `Qwen2.5-0.5B-Instruct` -> `qwen2.5-0.5b-fp16.llmpk` (**290 tensors**, **946.09 MiB**, FP16 linear/embedding weights + FP32 norms/biases, 64-byte aligned) and validated zero-copy `mmap` loading under ASan/UBSan.
- **Tokenizer exactness:** **549 / 549 exact token ID matches** (0 mismatches) against Hugging Face `AutoTokenizer` across English, contractions, numbers, punctuation, whitespace/Unicode spaces, emoji/ZWJ, CJK, NFD/NFC accents, Hangul decomposition, Cyrillic/Arabic/Devanagari/Thai/Greek/Hebrew, code snippets, and special/added tokens.
- **Chat template exactness:** **4 / 4 exact matches** against Hugging Face `apply_chat_template` (single-turn, custom system prompt, multi-turn, multilingual).
- **Streaming UTF-8 safety:** Verified `StreamingDetokenizer` never emits partial or invalid UTF-8 across multi-byte emoji and CJK token boundaries.
- **End-to-end inference (public C API):**
  - Prompt: `"What is the capital of France? Answer in one short sentence."`
  - Streamed output: `"The capital of France is Paris."` (stopped cleanly on EOS)
  - Host scalar FP32 baseline (`x86_64`, 1 thread): `prompt_tokens=42`, `generated_tokens=7`, `ttft_ms=23598.39`, `prefill_tok_s=1.78`, `decode_tok_s=1.37`, `rss_mb=1057.20`.
- **Debug hooks ready:** Verified `--dump-logits` (`607,744` bytes = `151,936 × 4`) and `--dump-layers` (`3,584` bytes/layer = `896 × 4`) for layer-by-layer Hugging Face parity diffing.

### Quickstart (Working Right Now)

```bash
# 1. Build Release and ASan/UBSan host binaries
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLM_BUILD_TESTS=OFF
cmake --build build

# 2. Convert a Hugging Face Qwen2/2.5 snapshot to .llmpk
python tools/convert.py --input <hf_snapshot_dir> --output qwen2.5-0.5b-fp16.llmpk --dtype fp16

# 3. Validate the converted .llmpk file
./build/llm_cli --model qwen2.5-0.5b-fp16.llmpk --info

# 4. Run streaming chat inference via the public C API
./build/llm_cli --model qwen2.5-0.5b-fp16.llmpk \
  --prompt "What is the capital of France? Answer in one short sentence." \
  --max-tokens 32 --stats
```

---

## 3. What I Will Do Next (Future Roadmap)

Work follows the Notion Master Task Board at a cadence of **3 tasks per day**, strictly completing and verifying each phase before advancing.

### Immediate Next — Close Phase 1 (Reference + Converter)

- **MENG-18 — Phase 1 GoogleTest Suite (ASan/UBSan) & HF Golden Parity Harness**
  - Add C++ unit tests (`tests/test_json.cpp`, `tests/test_ops.cpp`, `tests/test_llmpk.cpp`, `tests/test_tokenizer.cpp`, `tests/test_decoder.cpp`) running via `ctest` under ASan/UBSan.
  - Implement `tools/compare_logits.py` and `tests/test_qwen2_golden.py` to compare per-layer hidden states and final logits vs Hugging Face Transformers.
  - **Exit gate:** Final logits max abs error `<= 1e-3` (FP32) vs HF; identical 64-token greedy generation on 5 prompts; all unit tests green; evidence recorded in `docs/STATUS.md`.

### Phase 2 — CPU INT4 Quantization & ARM NEON Kernels (`MENG-19` to `MENG-23`)

- **MENG-19:** Symmetric INT4 quantizer (group size 32, FP16 scales) + offline NEON-interleaved weight repacking (`.llmpk` layout v2), plus converter flag for INT4/INT8 embeddings & `lm_head`.
- **MENG-20:** Per-op correctness test harness comparing every upcoming kernel against `scalar_ops.cpp` on random and real weights + baseline latency benchmarks (*test-before-optimize rule*).
- **MENG-21:** ARM64 NEON kernels — INT4 matvec for decode (`vdotq_s32` + dynamic INT8 activation quantization) and INT4 GEMM for prefill (`i8mm` `vmmlaq_s32` with runtime CPU detection and `dotprod` fallback).
- **MENG-22:** Fused CPU kernels — RMSNorm, RoPE + FP16/INT8 KV cache write, SwiGLU, and GQA attention (decode & prefill).
- **MENG-23:** Big-core pinned spin-then-park threadpool (deterministic partitioning, no oversubscription), zero-allocation decode audit via counting allocator in GoogleTest, and `bench/` CLI (TTFT, prefill/decode tok/s).
- **Exit gate:** INT4 perplexity within `<= 3%` of FP16 reference; sensible greedy output on 10 prompts; **0 heap allocations** in decode; before/after numbers logged in `docs/STATUS.md`.

### Phase 2.5 — Multi-Family Abstraction Proof (`MENG-1`, `MENG-2`)

- **MENG-1:** Add a second model family (**Llama 3.2 1B** or **SmolLM2**) with **zero changes** to `src/ops/`, `src/backends/`, or `src/runtime/` — touching only `src/model/archs/`, `tools/families/`, `tests/`, and `arch_registry.cpp`. Validates tiling across different shapes (e.g. `head_dim` 64 vs 128).
- **MENG-2:** Automated per-family CI golden test suite (token IDs, logits, 64-token greedy vs HF) and family onboarding guide.
- **Exit gate:** Both Qwen2.5 and the second family pass golden parity tests; diff confirms zero core runtime leakage.

### Phase 3 — Android Integration & v0.1 Pilot (`MENG-3`, `MENG-4`, `MENG-5`)

- **MENG-3:** Android NDK `arm64-v8a` build verified 16 KB page-aligned (`readelf -l`), thin JNI bridge (`bindings/android/`), idiomatic Kotlin `LlmEngine` exposing `Flow<String>` streaming + cancellation, packaged as a Gradle AAR.
- **MENG-4:** Android Demo App (`apps/android-demo/`) with runtime model download to app `filesDir` (never bundled in APK), `mmap` loading, streaming chat UI, live latency/RSS stats overlay, and `PowerManager` thermal headroom logging.
- **MENG-5:** Repeatable ADB helper scripts (`scripts/`) for device push, `simpleperf`/Perfetto profiling, 5-minute sustained thermal benchmark, and 50-cycle load/unload leak test.
- **Exit gate:** Verified on a physical `arm64` Android phone; mid-generation cancellation works; 0 leaks across 50 load/unload cycles.

### Phase 4 — Vulkan Mobile GPU Backend (`MENG-6`, `MENG-7`, `MENG-8`)

- **MENG-6:** Thin GPU backend interface (`allocate`, `upload`, `dispatch`, `sync`) + build-time GLSL-to-SPIR-V shader compilation embedded into the binary.
- **MENG-7:** Disk-persisted `VkPipelineCache`, runtime subgroup-size queries, optional cooperative-matrix path, and per-vendor tuning table (**Adreno**, **Mali**, **Xclipse**).
- **MENG-8:** Vulkan prefill GEMM shader first, then decode matvec shader, runtime backend switch, and benchmark comparing CPU-only vs GPU-prefill/CPU-decode hybrid vs GPU-only.
- **Exit gate:** Logits match CPU reference within tolerance; benchmark table recorded across `>= 2` GPU vendors.

### Phase 5 — Metal / iOS & NPU Delegates (`MENG-9`) + Release Hardening (`MENG-10`, `MENG-11`)

- **MENG-9:** Metal compute backend mirroring the thin backend interface, Swift wrapper + `xcframework`, plus feasibility spike for Core ML / ANE and Qualcomm QNN delegates.
- **MENG-10 & MENG-11:** Developer quickstart, `docs/STATUS.md` complete evidence archive, binary size audit (`< 2 MB` stripped `.so`), malformed `.llmpk` / JSON parser fuzzing under ASan/UBSan, and v0.1 release readiness.
