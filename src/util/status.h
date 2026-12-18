#pragma once

#include <string>
#include "llm/llm.h"

namespace llm {

struct Status {
    llm_status code = LLM_OK;
    std::string message;

    bool ok() const { return code == LLM_OK; }
    static Status Ok() { return {LLM_OK, {}}; }
    static Status Error(llm_status c, std::string msg) { return {c, std::move(msg)}; }
};

}  // namespace llm
