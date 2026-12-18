#pragma once

#include <string_view>

#include "model/arch_spec.h"
#include "util/json.h"
#include "util/status.h"

namespace llm {

using ArchDefaultFn = void (*)(ArchSpec* spec);

// Family spec functions live in src/model/archs/<family>.cpp.
void fill_qwen2_arch_defaults(ArchSpec* spec);
void fill_qwen3_arch_defaults(ArchSpec* spec);

// Look up default ArchSpec for a registered model_type.
Status get_arch_defaults(std::string_view model_type, ArchSpec* out);

// Load resolved ArchSpec from .llmpk JSON metadata (seeded by registered family defaults).
Status arch_spec_from_json(const JsonValue& json, ArchSpec* out);

// Validate ArchSpec structural invariants.
Status validate_arch_spec(const ArchSpec& spec);

}  // namespace llm
