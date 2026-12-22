// Included inside the Nemotron benchmark's anonymous namespace.
// Use fixed IDs for both the prompt and every Decode step so EOS cannot
// change the work. A prelude changes only the resident experts by way of
// NemoModel::reset(), which clears sequence state and retains expert slots.
int run_infrarig_case(strata::core::NemoModel& m, const char* path, bool timed) {
    FILE* input = std::fopen(path, "rb");
    if (!input) return 4;
    int a, b, c;
    if (std::fscanf(input, "%d %d %d", &a, &b, &c) != 3 || a < 0 || b < 2 || c < 1 ||
        a > 512 || b > 64 || c > 64) {
        std::fclose(input);
        return 4;
    }
    std::vector<int32_t> prelude(a), prompt(b), continuation(c);
    for (auto* ids : {&prelude, &prompt, &continuation}) {
        for (auto& id : *ids) {
            int token;
            if (std::fscanf(input, "%d", &token) != 1 ||
                token < 0 || token >= m.geometry().n_vocab) {
                std::fclose(input);
                return 4;
            }
            id = token;
        }
    }
    std::fclose(input);
    std::vector<float> logits((size_t) m.geometry().n_vocab);
    std::string error;
    if (!prelude.empty() && !m.forward(prelude.data(), (int64_t) prelude.size(), logits.data(), error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 3;
    }
    m.reset();
    if (!m.forward(prompt.data(), (int64_t) prompt.size(), logits.data(), error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 3;
    }
    const auto before = m.stats();
    double decode_ms = 0;
    for (auto token : continuation) {
        const auto next = std::max_element(logits.begin(), logits.end());
        std::printf("INFRARIG_LOGIT %td %a\n", next - logits.begin(), (double) logits[token]);
        const auto start = Clock::now();
        if (!m.forward(&token, 1, logits.data(), error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 3;
        }
        if (timed) decode_ms += ms_since(start);
    }
    const auto after = m.stats();
    std::printf("INFRARIG_WORK %d %lld %llu %llu %llu %llu %llu %llu\n", c,
                (long long) after.slots_per_layer,
                (unsigned long long) (after.expert_hits - before.expert_hits),
                (unsigned long long) (after.expert_misses - before.expert_misses),
                (unsigned long long) (after.expert_skips - before.expert_skips),
                (unsigned long long) (after.prefetch_issued - before.prefetch_issued),
                (unsigned long long) (after.prefetch_used - before.prefetch_used),
                (unsigned long long) (after.prefetch_wasted - before.prefetch_wasted));
    if (timed) std::printf("INFRARIG_DECODE_MS %.9f\n", decode_ms);
    return 0;
}
