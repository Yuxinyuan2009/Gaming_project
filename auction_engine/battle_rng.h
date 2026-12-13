#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <random>

// Python's integer seeding and draw conventions, using the standard MT19937
// engine. Matching the reference stream keeps existing batch seeds reproducible.
class BattleRandom {
    class IntegerSeed {
        static constexpr auto initial_state() {
            std::array<std::uint32_t, 624> words{};
            words[0] = 19650218;
            for (std::uint32_t i = 1; i < words.size(); ++i) {
                const auto prev = words[i - 1];
                words[i] = 1812433253U * (prev ^ (prev >> 30)) + i;
            }
            return words;
        }

        std::uint64_t seed;

    public:
        using result_type = std::uint32_t;

        explicit IntegerSeed(std::uint64_t value) : seed(value) {}

        template <class Iterator>
        void generate(Iterator first, Iterator last) {
            static constexpr auto initial = initial_state();
            auto words = initial;
            const std::uint32_t key[] = {std::uint32_t(seed), std::uint32_t(seed >> 32)};
            const unsigned key_mask = key[1] != 0;
            unsigned index = 1;
            for (unsigned j = 0; j < words.size(); ++j) {
                const auto previous = words[index - 1];
                const auto word = j & key_mask;
                words[index] = (words[index] ^ ((previous ^ (previous >> 30)) * 1664525U))
                    + key[word] + word;
                if (++index == words.size()) {
                    words[0] = words.back();
                    index = 1;
                }
            }
            for (unsigned j = 1; j < words.size(); ++j) {
                const auto previous = words[index - 1];
                words[index] = (words[index] ^ ((previous ^ (previous >> 30)) * 1566083941U)) - index;
                if (++index == words.size()) {
                    words[0] = words.back();
                    index = 1;
                }
            }
            words[0] = 0x80000000U;
            std::copy_n(words.begin(), last - first, first);
        }
    };

    std::mt19937 engine;
    std::function<int(unsigned)> external_below;
    std::function<double()> external_random;

    explicit BattleRandom(IntegerSeed &&sequence) : engine(sequence) {}

public:
    explicit BattleRandom(std::uint64_t seed) : BattleRandom(IntegerSeed(seed)) {}

    std::uint64_t peek64() const {
        auto copy = engine;
        const std::uint64_t lo = copy();
        return lo | (std::uint64_t(copy()) << 32);
    }

    BattleRandom(std::function<int(unsigned)> below, std::function<double()> random)
        : external_below(std::move(below)), external_random(std::move(random)) {}

    double random() {
        if (external_random) return external_random();
        const auto high = std::uint32_t(engine()) >> 5;
        const auto low = std::uint32_t(engine()) >> 6;
        return (high * 67108864.0 + low) * (1.0 / 9007199254740992.0);
    }

    int below(unsigned limit) {
        if (external_below) return external_below(limit);
        const unsigned shift = 32 - std::bit_width(limit);
        unsigned value;
        do {
            value = std::uint32_t(engine()) >> shift;
        } while (value >= limit);
        return static_cast<int>(value);
    }

    int weighted(const double *cdf, int count) {
        return static_cast<int>(std::upper_bound(cdf, cdf + count - 1, random() * cdf[count - 1]) - cdf);
    }

    double uniform(double low, double high) {
        return low + (high - low) * random();
    }
};
