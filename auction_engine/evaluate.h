#pragma once
#include "auction.h"

#include <cmath>
#include <numeric>
#include <utility>

namespace auction {

struct LinearPolicy {
    std::array<std::int64_t, 5> factors;
    std::int64_t threshold;
    bool include_self;
    std::int64_t recovery_threshold;  // Negative means recovery is disabled.

    std::int64_t bid(int round, std::int64_t high, std::int64_t minimum,
                     std::int64_t limit, bool &giving_up) const {
        if (round == 1) return 888888;
        giving_up = giving_up
            ? recovery_threshold < 0 || high < recovery_threshold
            : high <= threshold;
        const auto price = giving_up ? 1 : (high * factors[round - 2] + 5000) / 10000;
        return std::clamp(price, minimum, limit);
    }
};

// Preserve the arithmetic and rounding used by the Python checkpoints.
class FloatSum {
    double sum = 0, error = 0;

public:
    void add(double term) {
        const double next = sum + term;
        error += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }

    double get() const { return sum + error; }
};

struct RivalBids {
    std::array<std::int64_t, 3> amounts{};
    int size = 0;

    RivalBids(const Bids &bids, int seat) {
        for (int i = 0; i < seats; ++i) {
            if (i != seat && bids[i]) amounts[size++] = bids[i];
        }
        std::sort(amounts.begin(), amounts.begin() + size);
    }

    double median() const {
        return size % 2 ? amounts[size / 2] : (amounts[size / 2 - 1] + amounts[size / 2]) / 2.0;
    }

    std::int64_t high() const { return size ? amounts[size - 1] : 0; }
};

struct LearnedPolicy {
    double mean_value, mean_count, value_per_cell, intercept;
    std::array<double, 16> mean, scale, weights;
    std::array<double, 15> bid_weights;

    std::int64_t baseline(const Game &game, int seat, const ValuationFacts &facts) const {
        const int count = game.known_count(seat), area = game.known_area();
        const double unseen = count >= 0 ? std::max(0, count - facts.count) * mean_value
            : area >= 0 ? std::max(0., area - facts.prior_area) * value_per_cell
            : std::max(0., mean_count - facts.count) * mean_value;
        return static_cast<std::int64_t>(facts.prior_value + unseen);
    }

    int tool(const Game &game, int seat, const ValuationFacts &facts, std::int64_t estimate) const {
        const double budget = std::min(12000., estimate * 0.035);
        const double coverage_base = std::max(mean_count, double(facts.count));
        const int qualities = std::accumulate(facts.quality_counts.begin(), facts.quality_counts.end(), 0);
        int best = -1;
        double best_score = 0;
        for (int slot = 0; slot < game.tool_count(seat); ++slot) {
            if (!game.valid(seat, slot + 1)) continue;
            const auto &entry = game.tool_at(seat, slot);
            if (entry.target != all_items || entry.fee > budget) continue;
            double signal;
            int covered;
            switch (entry.fields) {
                case full: signal = 1.; covered = facts.identities; break;
                case quality: signal = 0.65; covered = qualities; break;
                case shape: signal = 0.30; covered = facts.outlines; break;
                default: continue;
            }
            const double remaining = std::max(0., 1 - covered / coverage_base);
            const double score = entry.count * signal * remaining / std::max(1, entry.fee);
            if (score > best_score) {
                best = slot;
                best_score = score;
            }
        }
        return best;
    }

    std::int64_t estimate(int round, const ValuationFacts &facts, std::int64_t base) const {
        std::array<double, 16> input{double(base), double(facts.known_value), double(facts.count),
                                     double(facts.known_prices), double(facts.known_cells)};
        for (int j = 0; j < 6; ++j) input[5 + j] = facts.quality_counts[j];
        if (round > 1) input[9 + round] = 1;
        FloatSum total;
        for (int j = 0; j < int(input.size()); ++j)
            total.add((input[j] - mean[j]) / scale[j] * weights[j]);
        const double correction = total.get() + intercept;
        return std::max(facts.known_value, static_cast<std::int64_t>(base + correction));
    }

    std::int64_t adjust(const Game &game, int seat, const ValuationFacts &facts,
                        const RivalBids &opponents, std::int64_t estimated, std::int64_t original) const {
        if (!original) return 0;
        const int round = game.turn();
        const auto minimum = game.minimum(seat);
        const double unit = std::max<std::int64_t>(1, estimated);
        double ratio = bid_weights[round - 1];
        FloatSum base;
        base.add(bid_weights[6] * std::min(2., opponents.high() / unit));
        base.add(bid_weights[7] * std::min(2., facts.known_value / unit));
        base.add(bid_weights[8] * std::min(2., minimum / unit));
        ratio += base.get();
        if (opponents.size) {
            const RivalBids earlier(round > 2 ? game.bids_in_round(round - 2) : Bids{}, seat);
            const double mid = opponents.median();
            FloatSum aggregate;
            const std::array<double, 3> signals{mid, double(opponents.high() - opponents.amounts[0]),
                                                 earlier.size ? mid - earlier.median() : 0.};
            for (int j = 0; j < 3; ++j)
                aggregate.add(bid_weights[9 + j] * std::clamp(signals[j] / unit, -2., 2.));
            ratio += aggregate.get();

            std::pair<double, std::int64_t> leader{}, runner_up{};
            for (int j = 0; j < seats; ++j) {
                if (j == seat || !game.last_bids()[j]) continue;
                std::array<std::int64_t, 3> recent{};
                int count = 0;
                for (int r = std::max(1, round - 3); r < round; ++r) {
                    if (auto amount = game.bids_in_round(r)[j]) recent[count++] = amount;
                }
                const std::pair<double, std::int64_t> rival{
                    std::accumulate(recent.begin(), recent.end(), std::int64_t{0}) / double(count),
                    count > 1 ? recent[count - 1] - recent[count - 2] : 0};
                if (rival > leader) {
                    runner_up = leader;
                    leader = rival;
                } else if (rival > runner_up) {
                    runner_up = rival;
                }
            }
            FloatSum trajectory;
            const std::array<double, 3> trend{leader.first, double(leader.second), runner_up.first};
            for (int j = 0; j < 3; ++j)
                trajectory.add(bid_weights[12 + j] * std::clamp(trend[j] / unit, -2., 2.));
            ratio += trajectory.get();
        }
        if (ratio == 0) return original;
        const auto amount = static_cast<std::int64_t>(std::nearbyint(original * std::exp(std::clamp(ratio, -.15, .15))));
        return std::clamp(amount, minimum, game.bid_limit());
    }

    std::int64_t bid(Game &game, int seat, const ValuationFacts &facts, std::int64_t base) const {
        const int round = game.turn();
        const auto estimated = estimate(round, facts, base);
        const auto ceiling = std::min(game.bid_limit(), static_cast<std::int64_t>(estimated * (round < 5 ? .84 : .90)));
        const auto minimum = game.minimum(seat);
        if (ceiling < minimum) return 0;
        const RivalBids opponents(game.last_bids(), seat);
        if (round == 6) {
            const auto increment = static_cast<std::int64_t>((ceiling - minimum) * game.jitter(.15, .35));
            return adjust(game, seat, facts, opponents, estimated, std::min(ceiling, minimum + std::max<std::int64_t>(1, increment)));
        }
        constexpr std::array fractions{.58, .63, .69, .75, .82};
        auto amount = static_cast<std::int64_t>(estimated * (fractions[round - 1] + game.jitter(-.035, .035)));
        if (opponents.size)
            amount = std::max(amount, static_cast<std::int64_t>(opponents.median() * game.jitter(1.01, 1.06)));
        return adjust(game, seat, facts, opponents, estimated, std::clamp(amount, minimum, ceiling));
    }
};

} // namespace auction
