#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "util/json.h"
#include "util/status.h"

namespace llm {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct RoleFormat {
    std::string prefix;
    std::string suffix;
};

// Structured chat template driven purely by .llmpk metadata (zero Jinja at runtime).
class ChatTemplate {
public:
    Status init_from_json(const JsonValue& json);

    // Format a list of chat messages into a prompt string matching HF apply_chat_template.
    Status format(const std::vector<ChatMessage>& messages,
                  bool add_generation_prompt,
                  std::string* out) const;

    // Parse messages_json (`[{"role": "user", "content": "..."}]`) and format directly.
    Status format_json(std::string_view messages_json,
                       bool add_generation_prompt,
                       std::string* out) const;

private:
    std::string bos_prefix_;
    std::string default_system_prompt_;
    bool always_add_system_ = false;
    bool prepend_bos_ = false;
    std::string generation_prompt_;
    std::unordered_map<std::string, RoleFormat> roles_;
};

}  // namespace llm
