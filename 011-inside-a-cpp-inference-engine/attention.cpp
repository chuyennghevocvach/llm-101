// Lesson 011: a two-position attention head, with keys and values kept between calls.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using Vec = std::array<double, 2>;

class AttentionHead {
    std::array<Vec, 2> keys{};
    std::array<Vec, 2> values{};
    std::size_t used = 0;

public:
    // The caller supplies the query, key and value after position encoding.
    Vec step(Vec query, Vec key, Vec value) {
        if (used == keys.size()) {
            throw std::out_of_range("KV cache full");
        }

        // On the second call, the robot stays in row 0 and the period goes in row 1.
        keys[used] = key;
        values[used] = value;
        ++used;

        // Compare the current query with each key, including its own.
        // For [1, 1], both [1, 0] and [0, 1] score 1 / sqrt(2).
        std::array<double, 2> scores{};
        for (std::size_t i = 0; i < used; ++i) {
            const double dot = query[0] * keys[i][0] + query[1] * keys[i][1];
            scores[i] = dot / std::sqrt(2.0);
        }

        // Subtracting the largest score keeps the exponentials at or below 1.
        // Equal scores become exp(0) and exp(0), so their sum is 2.
        const double largest = *std::max_element(scores.begin(), scores.begin() + used);
        double total = 0.0;
        for (std::size_t i = 0; i < used; ++i) {
            scores[i] = std::exp(scores[i] - largest);
            total += scores[i];
        }

        // With equal shares, 0.5 * [4, 0] + 0.5 * [0, 8] = [2, 4].
        Vec output{};
        for (std::size_t i = 0; i < used; ++i) {
            const double share = scores[i] / total;
            output[0] += share * values[i][0];
            output[1] += share * values[i][1];
        }
        return output;
    }
};

void check(const char* label, Vec actual, Vec expected) {
    std::cout << label << " = [" << actual[0] << ", " << actual[1] << "]\n";
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!(std::abs(actual[i] - expected[i]) < 1e-9)) {
            throw std::runtime_error("Unexpected attention result");
        }
    }
}

int main() {
    AttentionHead head;
    auto robot = head.step({1, 0}, {1, 0}, {4, 0});
    auto period = head.step({1, 1}, {0, 1}, {0, 8});
    check("Robot", robot, {4, 0});
    check("Period with robot", period, {2, 4});

    AttentionHead fresh;
    check("Period alone", fresh.step({1, 1}, {0, 1}, {0, 8}), {0, 8});

    // A head that always averages the rows would fail here.
    // Scaled scores log(3) and 0 give shares 3/4 and 1/4.
    AttentionHead unequal;
    unequal.step({1, 0}, {1, 0}, {4, 0});
    const Vec query{std::sqrt(2.0) * std::log(3.0), 0};
    check("Unequal scores", unequal.step(query, {0, 1}, {0, 8}), {3, 2});

    try {
        head.step({1, 1}, {1, 0}, {4, 0});
    } catch (const std::out_of_range&) {
        std::cout << "Full cache rejected a third position\n";
        return 0;
    }
    throw std::runtime_error("Expected a full cache");
}
