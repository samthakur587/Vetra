# MEngine — Mobile-First Multi-Family LLM Inference Engine

## Core Principles
- C++17 core, `-Wall -Wextra -Werror`, `-fno-exceptions -fno-rtti`.
- Plain C API at the public boundary (`include/llm/llm.h`). All errors are return codes.
- Minimal dependencies (no Boost, no protobuf; GoogleTest for tests only).
- Generic config-driven decoder driven by `ArchSpec` (`src/model/arch_spec.h`).
- Never hardcode family-specific logic outside `src/model/archs/<family>.cpp` and `tools/families/<family>.py`.
- Model hyperparameters, tokenizer data, and structured chat template come exclusively from `.llmpk` metadata.
- Every optimized kernel requires a scalar reference path and a passing per-op correctness test before optimization.
- Host builds (Linux/macOS) must pass unit tests under ASan/UBSan. Android builds target `arm64-v8a` with 16 KB page alignment (`-Wl,-z,max-page-size=16384`).

## Build & Test (Host)
```bash
cmake -B build -G Ninja -DLLM_ENABLE_ASAN=ON -DLLM_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Status Tracking
Update `docs/STATUS.md` after every phase with completed work, assumptions, measured numbers, known issues, and next steps.
