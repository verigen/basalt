// tests/models/qwen4exp/warm_prompt_test.cpp - the start's internal prompts ask for few distinct n-gram rows.
#include "models/qwen4exp/serve/warm_prompt.hpp"

#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using basalt::models::qwen4exp::serve::kWarmPromptPeriod;
using basalt::models::qwen4exp::serve::warm_prompt_ids;

namespace {
size_t distinct_rows(const std::vector<int32_t>& ids) {
    using namespace basalt::kernels;
    const int n = (int) ids.size();
    std::vector<int32_t> prev((size_t) n * 2, -1);   // oldest first; negative: no predecessor
    for (int i = 0; i < n; ++i) {
        if (i >= 2) prev[(size_t) i * 2] = ids[(size_t) i - 2];
        if (i >= 1) prev[(size_t) i * 2 + 1] = ids[(size_t) i - 1];
    }
    std::vector<uint32_t> rows((size_t) n * PLE_N_HEADS);
    ngram_rows(ids.data(), prev.data(), n, ple_artifact_consts(), rows.data());
    std::sort(rows.begin(), rows.end());
    return (size_t) (std::unique(rows.begin(), rows.end()) - rows.begin());
}
}  // namespace

int main() {
    int failures = 0;
    const auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };
    check("no tokens", warm_prompt_ids(0).empty() && warm_prompt_ids(-1).empty());
    for (const int64_t n : {int64_t{1}, kWarmPromptPeriod, int64_t{8449}, int64_t{16385}}) {
        const std::vector<int32_t> ids = warm_prompt_ids(n);
        check("length", (int64_t) ids.size() == n);
        check("ordinary ids", std::all_of(ids.begin(), ids.end(), [](int32_t t) { return t >= 1000 && t < 5000; }));
        const size_t rows = distinct_rows(ids);
        std::printf("     %lld tokens: %zu distinct rows\n", (long long) n, rows);
        // one period's rows, and those of the first two tokens, whose history is shorter
        check("rows bounded by one period", rows <= (size_t) (kWarmPromptPeriod + 2) * basalt::kernels::PLE_N_HEADS);
    }
    std::vector<int32_t> ids = warm_prompt_ids(kWarmPromptPeriod);
    std::sort(ids.begin(), ids.end());
    const auto distinct = std::unique(ids.begin(), ids.end()) - ids.begin();
    check("a period is varied text", distinct > kWarmPromptPeriod * 3 / 4);
    return failures == 0 ? 0 : 1;
}
