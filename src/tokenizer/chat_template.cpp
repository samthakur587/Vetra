#include "tokenizer/chat_template.h"

namespace llm {

Status ChatTemplate::init_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        return Status::Error(LLM_ERR_FORMAT, "chat_template must be a JSON object");
    }

    bos_prefix_.clear();
    default_system_prompt_.clear();
    always_add_system_ = false;
    prepend_bos_ = false;
    generation_prompt_.clear();
    roles_.clear();

    if (const JsonValue* v = json.find("bos_prefix"); v && v->is_string()) {
        bos_prefix_ = v->as_string();
    }
    if (const JsonValue* v = json.find("default_system_prompt"); v && v->is_string()) {
        default_system_prompt_ = v->as_string();
    }
    if (const JsonValue* v = json.find("always_add_system"); v && v->is_bool()) {
        always_add_system_ = v->as_bool();
    }
    if (const JsonValue* v = json.find("prepend_bos"); v && v->is_bool()) {
        prepend_bos_ = v->as_bool();
    }
    if (const JsonValue* v = json.find("generation_prompt"); v && v->is_string()) {
        generation_prompt_ = v->as_string();
    }

    const JsonValue* roles_v = json.find("roles");
    if (!roles_v || !roles_v->is_object()) {
        return Status::Error(LLM_ERR_FORMAT, "chat_template missing 'roles' object");
    }
    for (const auto& kv : roles_v->as_object()) {
        if (!kv.second.is_object()) continue;
        RoleFormat rf;
        if (const JsonValue* p = kv.second.find("prefix"); p && p->is_string()) {
            rf.prefix = p->as_string();
        }
        if (const JsonValue* s = kv.second.find("suffix"); s && s->is_string()) {
            rf.suffix = s->as_string();
        }
        roles_[kv.first] = std::move(rf);
    }

    return Status::Ok();
}

Status ChatTemplate::format(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt,
                            std::string* out) const {
    if (!out) return Status::Error(LLM_ERR_INVALID_ARG, "null output string");
    out->clear();

    if (prepend_bos_ && !bos_prefix_.empty()) {
        out->append(bos_prefix_);
    }

    bool has_leading_system = (!messages.empty() && messages[0].role == "system");
    size_t start_idx = 0;

    if (has_leading_system) {
        auto it = roles_.find("system");
        if (it == roles_.end()) {
            return Status::Error(LLM_ERR_FORMAT, "chat_template has no 'system' role");
        }
        out->append(it->second.prefix);
        out->append(messages[0].content);
        out->append(it->second.suffix);
        start_idx = 1;
    } else if (always_add_system_ && !default_system_prompt_.empty()) {
        auto it = roles_.find("system");
        if (it != roles_.end()) {
            out->append(it->second.prefix);
            out->append(default_system_prompt_);
            out->append(it->second.suffix);
        }
    }

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& msg = messages[i];
        auto it = roles_.find(msg.role);
        if (it == roles_.end()) {
            return Status::Error(LLM_ERR_INVALID_ARG,
                                 "unsupported chat message role: " + msg.role);
        }
        out->append(it->second.prefix);
        out->append(msg.content);
        out->append(it->second.suffix);
    }

    if (add_generation_prompt) {
        out->append(generation_prompt_);
    }

    return Status::Ok();
}

Status ChatTemplate::format_json(std::string_view messages_json,
                                 bool add_generation_prompt,
                                 std::string* out) const {
    JsonValue root;
    Status st = parse_json(messages_json, &root);
    if (!st.ok()) return st;
    if (!root.is_array()) {
        return Status::Error(LLM_ERR_INVALID_ARG, "messages_json must be a JSON array");
    }

    std::vector<ChatMessage> msgs;
    msgs.reserve(root.as_array().size());
    for (const auto& elem : root.as_array()) {
        if (!elem.is_object()) {
            return Status::Error(LLM_ERR_INVALID_ARG, "each message must be a JSON object");
        }
        const JsonValue* role_v = elem.find("role");
        const JsonValue* content_v = elem.find("content");
        if (!role_v || !role_v->is_string() || !content_v || !content_v->is_string()) {
            return Status::Error(LLM_ERR_INVALID_ARG,
                                 "each message must have string 'role' and 'content'");
        }
        msgs.push_back(ChatMessage{role_v->as_string(), content_v->as_string()});
    }

    return format(msgs, add_generation_prompt, out);
}

}  // namespace llm
