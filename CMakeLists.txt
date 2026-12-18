cmake_minimum_required(VERSION 3.22)
project(llm_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LLM_BUILD_TESTS "Build GoogleTest unit tests" ON)
option(LLM_BUILD_CLI "Build CLI runner for testing and debugging" ON)
option(LLM_BUILD_BENCH "Build Phase 2 benchmark & perplexity CLI" ON)
option(LLM_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(LLM_ENABLE_VULKAN "Enable Vulkan Compute GPU backend" ${ANDROID})
option(LLM_ENABLE_METAL "Enable Metal backend (Phase 5)" OFF)
set(LLM_VULKAN_INCLUDE_DIR "" CACHE PATH "Optional path containing vulkan/vulkan.h")

# Enforce arm64-v8a only on Android and 16 KB page alignment.
if(ANDROID)
    if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
        message(FATAL_ERROR "Android builds must target arm64-v8a only (got '${ANDROID_ABI}')")
    endif()
    add_link_options("-Wl,-z,max-page-size=16384")
endif()

find_package(Threads REQUIRED)

set(LLM_CORE_SOURCES
    src/util/logging.cpp
    src/util/json.cpp
    src/util/cpu_features.cpp
    src/ops/scalar_ops.cpp
    src/backends/cpu/threadpool.cpp
    src/backends/cpu/cpu_kernels.cpp
    src/model/arch_registry.cpp
    src/model/archs/qwen2.cpp
    src/model/archs/qwen3.cpp
    src/model/weights_loader.cpp
    src/model/decoder.cpp
    src/tokenizer/unicode_nfc.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/chat_template.cpp
    src/runtime/arena.cpp
    src/runtime/kv_cache.cpp
    src/runtime/sampler.cpp
    src/runtime/session.cpp
    src/c_api.cpp
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" OR ANDROID_ABI STREQUAL "arm64-v8a")
    list(APPEND LLM_CORE_SOURCES src/backends/cpu/neon_i8mm.cpp)
    set_source_files_properties(
        src/backends/cpu/neon_i8mm.cpp
        PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+i8mm"
    )
endif()

if(LLM_ENABLE_VULKAN)
    list(APPEND LLM_CORE_SOURCES
        src/backends/vulkan/vk_loader.cpp
        src/backends/vulkan/vk_backend.cpp
    )
endif()

add_library(llm_engine_core STATIC ${LLM_CORE_SOURCES})

target_include_directories(llm_engine_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(LLM_ENABLE_VULKAN)
    target_compile_definitions(llm_engine_core PUBLIC LLM_HAS_VULKAN=1)
    if(LLM_VULKAN_INCLUDE_DIR)
        target_include_directories(llm_engine_core PRIVATE ${LLM_VULKAN_INCLUDE_DIR})
    endif()
    target_link_libraries(llm_engine_core PUBLIC ${CMAKE_DL_LIBS})
endif()

target_compile_options(llm_engine_core PRIVATE
    -Wall
    -Wextra
    -Werror
    -fno-exceptions
    -fno-rtti
    $<$<NOT:$<CONFIG:Debug>>:-O3>
    $<$<NOT:$<CONFIG:Debug>>:-fno-math-errno>
    $<$<NOT:$<CONFIG:Debug>>:-fno-trapping-math>
)

# Enable AVX2/FMA/F16C on x86_64 host builds for fast INT4/FP16 CPU kernels.
if((CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$") AND NOT ANDROID)
    set_source_files_properties(
        src/backends/cpu/cpu_kernels.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
    )
endif()

target_link_libraries(llm_engine_core PUBLIC Threads::Threads)
if(ANDROID)
    target_link_libraries(llm_engine_core PUBLIC log)
endif()

if(LLM_ENABLE_ASAN AND NOT ANDROID)
    target_compile_options(llm_engine_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(llm_engine_core PUBLIC -fsanitize=address,undefined)
endif()

# Export internal headers for tests, CLI, and benchmarks within this repo
add_library(llm_engine_internal INTERFACE)
target_include_directories(llm_engine_internal INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(llm_engine_internal INTERFACE llm_engine_core)

if(LLM_BUILD_CLI)
    add_executable(llm_cli src/cli/main.cpp)
    target_link_libraries(llm_cli PRIVATE llm_engine_internal)
    target_compile_options(llm_cli PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
endif()

if(LLM_BUILD_BENCH)
    add_executable(llm_bench bench/bench_main.cpp)
    target_link_libraries(llm_bench PRIVATE llm_engine_internal)
    target_compile_options(llm_bench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
endif()

if(LLM_BUILD_TESTS AND NOT ANDROID)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    # Note: GoogleTest itself uses exceptions/RTTI internally in test harnesses;
    # our engine library (`llm_engine_core`) is compiled strictly with -fno-exceptions -fno-rtti.
    add_executable(llm_unit_tests
        tests/test_json.cpp
        tests/test_ops.cpp
        tests/test_llmpk.cpp
        tests/test_tokenizer.cpp
        tests/test_decoder.cpp
        tests/test_kernels.cpp
    )
    target_link_libraries(llm_unit_tests PRIVATE llm_engine_internal GTest::gtest_main)
    target_compile_options(llm_unit_tests PRIVATE -Wall -Wextra -Werror)

    include(GoogleTest)
    gtest_discover_tests(llm_unit_tests)

    # Separate executable with global counting operator new to verify 0 heap allocs in decode.
    # Built without ASan interceptor collision when ASan is OFF, or still runnable in non-ASan builds.
    if(NOT LLM_ENABLE_ASAN)
        add_executable(llm_zero_alloc_test tests/test_zero_alloc.cpp)
        target_link_libraries(llm_zero_alloc_test PRIVATE llm_engine_internal GTest::gtest_main)
        target_compile_options(llm_zero_alloc_test PRIVATE -Wall -Wextra -Werror)
        gtest_discover_tests(llm_zero_alloc_test)
    endif()
endif()
