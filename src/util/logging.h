#pragma once

#include <cstdarg>

namespace llm {

enum class LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
    Silent = 4,
};

void set_log_level(LogLevel level);
LogLevel get_log_level();
void log_msg(LogLevel level, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

}  // namespace llm

#define LLM_LOG_DEBUG(...) ::llm::log_msg(::llm::LogLevel::Debug, __VA_ARGS__)
#define LLM_LOG_INFO(...)  ::llm::log_msg(::llm::LogLevel::Info, __VA_ARGS__)
#define LLM_LOG_WARN(...)  ::llm::log_msg(::llm::LogLevel::Warn, __VA_ARGS__)
#define LLM_LOG_ERROR(...) ::llm::log_msg(::llm::LogLevel::Error, __VA_ARGS__)
