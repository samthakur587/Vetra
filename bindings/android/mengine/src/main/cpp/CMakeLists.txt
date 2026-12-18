cmake_minimum_required(VERSION 3.22.1)
project(llm_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve MEngine repository root relative to bindings/android/mengine/src/main/cpp/
get_filename_component(MENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../.." ABSOLUTE)

set(LLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLM_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(LLM_BUILD_BENCH OFF CACHE BOOL "" FORCE)

add_subdirectory("${MENGINE_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/mengine_core")

add_library(llm_jni SHARED llm_jni.cpp)

target_link_libraries(llm_jni PRIVATE
    llm_engine_core
    log
)

target_compile_options(llm_jni PRIVATE
    -Wall
    -Wextra
    -Werror
    -fno-exceptions
    -fno-rtti
)

# Enforce 16 KB ELF LOAD alignment (Android 15+ Google Play requirement)
target_link_options(llm_jni PRIVATE "-Wl,-z,max-page-size=16384")
