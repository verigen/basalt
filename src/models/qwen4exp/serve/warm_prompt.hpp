// src/models/qwen4exp/serve/warm_prompt.hpp - the token ids of the start's internal prompts.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The ids repeat after this many tokens.  A chunk's n-gram rows are asked for in parts that are in flight together, and
/// each part reads the rows of a period again: a short period keeps those reads few.
inline constexpr int64_t kWarmPromptPeriod = 64;

/// `n` ordinary token ids that repeat every kWarmPromptPeriod.  A token's n-gram rows are hashed from it and the two
/// before it, so they land all over the table however narrow the band of ids is: only repeated runs of tokens repeat
/// rows, and a prompt without them waits on one drive read for nearly every row.
inline std::vector<int32_t> warm_prompt_ids(int64_t n) {
    std::vector<int32_t> ids((size_t) (n > 0 ? n : 0));
    uint32_t x = 12345u;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i >= (size_t) kWarmPromptPeriod) {
            ids[i] = ids[i - (size_t) kWarmPromptPeriod];
            continue;
        }
        x = x * 1664525u + 1013904223u;
        ids[i] = (int32_t) (1000 + (x >> 8) % 4000);
    }
    return ids;
}

}  // namespace basalt::models::qwen4exp::serve
