// Chapter 004. Compute head 1 at 'a' while the input is still "ca".
// Compare the printed pair with the first two numbers for "cat" in trace.txt.
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>

int main() {
    using Pair = std::array<double, 2>;
    // The receiver is 'a'. Source 0 is 'c' and source 1 is 'a' itself.
    // A key determines the match. Its value supplies the numbers to mix.
    const Pair query{1, 1};
    const std::array<Pair, 2> keys{{{1, 1}, {1, -1}}};
    const std::array<Pair, 2> values{{{2, 0}, {0, 2}}};
    const std::size_t position = 1;
    // Scale by the square root of the number of components in one key.
    // Adding a third letter would leave this divisor at sqrt(2).
    const double scale = std::sqrt(static_cast<double>(query.size()));
    std::array<double, 2> terms{};
    double total = 0;
    // Include the current position with <=. There is no 't' in this
    // prefix, so it contributes nothing to either sum. In attention.py
    // the full word is available and the mask gives 't' zero weight.
    for (std::size_t past = 0; past <= position; ++past) {
        const auto& key = keys[past];
        // The two dot products are 1*1 + 1*1 = 2 and 1*1 + 1*(-1) = 0.
        // These small fixed scores are safe to exponentiate directly.
        const double score = query[0] * key[0] + query[1] * key[1];
        terms[past] = std::exp(score / scale);
        total += terms[past];
    }

    // Now we know the denominator, about 4.11325 + 1. The first pass
    // through this loop adds 0.80443 * [2, 0] to the zero-filled pair.
    // The second adds 0.19557 * [0, 2], giving [1.60886, 0.39114].
    Pair output{};
    for (std::size_t past = 0; past <= position; ++past) {
        const double weight = terms[past] / total;
        output[0] += weight * values[past][0];
        output[1] += weight * values[past][1];
    }
    std::cout << std::fixed << std::setprecision(5)
              << "ca   a  [" << output[0] << ", " << output[1] << "]\n";
}
