#include "util/logging.h"

#include <atomic>
#include <cstdio>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

namespace llm {

namespace {
std::atomic<int> g_log_level{static_cast<int>(LogLevel::Info)};

#if !defined(__ANDROID__)
const char* level_str(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
        case LogLevel::Silent: return "SILENT";
    }
    return "INFO";
}
#else
android_LogPriority to_android_prio(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return ANDROID_LOG_DEBUG;
        case LogLevel::Info:  return ANDROID_LOG_INFO;
        case LogLevel::Warn:  return ANDROID_LOG_WARN;
        case LogLevel::Error: return ANDROID_LOG_ERROR;
        case LogLevel::Silent: return ANDROID_LOG_SILENT;
    }
    return ANDROID_LOG_INFO;
}
#endif
}  // namespace

void set_log_level(LogLevel level) {
    g_log_level.store(static_cast<int>(level), std::memory_order_relaxed);
}

LogLevel get_log_level() {
    return static_cast<LogLevel>(g_log_level.load(std::memory_order_relaxed));
}

void log_msg(LogLevel level, const char* fmt, ...) {
    if (static_cast<int>(level) < g_log_level.load(std::memory_order_relaxed)) {
        return;
    }
    va_list args;
    va_start(args, fmt);
#if defined(__ANDROID__)
    __android_log_vprint(to_android_prio(level), "MEngine", fmt, args);
#else
    std::fprintf(stderr, "[llm][%s] ", level_str(level));
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
#endif
    va_end(args);
}

}  // namespace llm
