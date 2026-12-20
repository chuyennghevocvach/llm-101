// Lesson 004. Compute head 1 at 'a' before the third letter arrives.
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    using Pair = std::array<double, 2>;
    const Pair query{1, 1};
    // Only 'c' and 'a' have supplied keys and values so far.
    const std::array<Pair, 2> keys{{{1, 1}, {1, -1}}};
    const std::array<Pair, 2> values{{{2, 0}, {0, 2}}};
    const std::size_t position = 1;
    std::array<double, 2> weights{};
    double total = 0;
    for (std::size_t past = 0; past <= position; ++past) {
        const auto& key = keys[past];
        const double score = query[0] * key[0] + query[1] * key[1];
        weights[past] = std::exp(score / std::sqrt(2.0));
        total += weights[past];
    }

    Pair output{};
    for (std::size_t past = 0; past <= position; ++past) {
        const double weight = weights[past] / total;
        output[0] += weight * values[past][0];
        output[1] += weight * values[past][1];
    }
    std::cout << std::fixed << std::setprecision(5)
              << "ca   a  [" << output[0] << ", " << output[1] << "]\n";
}
