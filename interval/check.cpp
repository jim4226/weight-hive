// The harness includes the exact published top-three baseline from a temporary header.
#include "baseline.hpp"
#include <random>

namespace {
constexpr int Steps = 32;
constexpr int Tail = 24;
constexpr int Count = 4;
constexpr double Slack = 1e-10;
constexpr double Limit = 1e100;
using Times = std::array<std::int64_t, Count>;

struct Prepared {
    std::array<double, Steps * Tail + 1> table{};
    std::vector<Matrix> cols;
    explicit Prepared(const Data &d) : cols(d.bank.size()) {
        for (int b = 0; b <= Steps * Tail; ++b)
            table[b] = std::exp(-double(b) / Steps);
        for (std::size_t g = 0; g < d.bank.size(); ++g)
            for (int i = 0; i < K; ++i)
                for (int k = 0; k < K; ++k)
                    cols[g][k][i] = d.bank[g][i][k];
    }
};

template <bool tight>
inline bool ask(const Data &d, const Prepared &t, int g, const Scores &a, int j, int &inspected) {
    const double peak = a[j];
    double scale = d.scale[g], second = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < K; ++i) {
        scale = std::max(scale, std::abs(a[i]));
        if (i != j)
            second = std::max(second, a[i]);
    }
    if (scale > Limit)
        return true;
    const double guard = scale * Slack;
    if (peak - second > d.gap[g][j] + guard)
        return false;
    const auto &rival_limit = d.leader[g][j];
    int k = 0;
    for (; k < K; ++k)
        if (k != j && peak - a[k] <= rival_limit[k] + guard)
            break;
    if (k == K)
        return false;
    Scores mid, rad;
    for (int i = 0; i < K; ++i) {
        const double x = peak - a[i];
        double lo, hi;
        if (x >= Tail) {
            lo = 0;
            hi = t.table.back();
        } else {
            const int b = int(x * Steps);
            const double left = t.table[b];
            if constexpr (tight) {
                const double r = x - double(b) / Steps;
                const double cubic = left * (1 - r + 0.5 * r * r - r * r * r / 6);
                lo = std::max(cubic, t.table[b + 1]);
                hi = cubic + left * r * r * r * r / 24;
            } else {
                lo = x == 0 ? 1. : t.table[b + 1];
                hi = left;
            }
        }
        mid[i] = 0.5 * (lo + hi);
        rad[i] = 0.5 * (hi - lo);
    }
    const auto &w = t.cols[g];
    for (; k < K; ++k) {
        const double delta = peak - a[k];
        if (k == j || delta > rival_limit[k] + guard)
            continue;
        ++inspected;
        const double threshold = delta - guard;
        double bound = 0.;
        for (int i = 0; i < K; ++i) {
            const double b = w[k][i] - w[j][i] - threshold;
            bound += b * mid[i] + std::abs(b) * rad[i];
        }
        if (!(bound < 0))
            return true;
    }
    return false;
}

template <bool tight, bool audit>
void filtered(const Data &d, const Prepared &t, Byte *answers, Byte *counts) {
    for (std::size_t row = 0; row < d.raw.size(); ++row) {
        const int g = d.ids[row];
        Scores a;
        for (int i = 0; i < K; ++i)
            a[i] = d.raw[row][i] + d.bias[g][i];
        const int j = winner(a);
        int inspected = 0;
        const bool call = d.enabled[g] && ask<tight>(d, t, g, a, j, inspected);
        answers[row] = call ? Byte(128 + specialist(a, d.bank[g], a[j])) : Byte(j);
        if constexpr (audit)
            counts[row] = Byte(inspected);
    }
}

void timing() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1)
        throw std::runtime_error("binary mode");
#endif
    const auto shape = read_n<std::uint32_t>(2);
    const auto n = shape[0], m = shape[1];
    if (n == 0 || n > 100000 || m == 0 || m > 255)
        throw std::runtime_error("bad shape");
    const Data d{read_n<Scores>(n), read_n<Byte>(n),   read_n<Scores>(m),
                 read_n<Byte>(m),   read_n<Matrix>(m), read_n<Matrix>(m),
                 read_n<Matrix>(m), read_n<Scores>(m), read_n<double>(m)};
    const auto expected = read_n<Byte>(n * Count);
    const auto counts = read_n<Byte>(n * 2);
    if (std::cin.peek() != EOF || *std::max_element(d.ids.begin(), d.ids.end()) >= m ||
        *std::max_element(d.enabled.begin(), d.enabled.end()) > 1)
        throw std::runtime_error("bad input");
    check(d.raw);
    check(d.bias);
    check(d.bank);
    check(d.plain);
    check(d.leader);
    check(d.gap);
    check(d.scale);
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < K; ++k)
            if (!std::isfinite(d.raw[i][k] + d.bias[d.ids[i]][k]))
                throw std::runtime_error("invalid score");
    const Prepared t(d);
    std::vector<Byte> result(n), observed(n);
    for (int i = 0; i < 2; ++i) {
        if (i)
            filtered<true, true>(d, t, result.data(), observed.data());
        else
            filtered<false, true>(d, t, result.data(), observed.data());
        if (!std::equal(observed.begin(), observed.end(), counts.begin() + n * i))
            throw std::runtime_error("column read mismatch");
    }
    std::mt19937 rng(91041);
    std::array<int, Count> order{0, 1, 2, 3};
    for (int block = -2; block < PASSES; ++block) {
        std::shuffle(order.begin(), order.end(), rng);
        Times times{};
        for (int i : order) {
            const auto start = Clock::now();
            switch (i) {
            case 0:
                evaluate<Enabled>(d, result.data());
                break;
            case 1:
                top_three(d, result.data());
                break;
            case 2:
                filtered<false, false>(d, t, result.data(), nullptr);
                break;
            case 3:
                filtered<true, false>(d, t, result.data(), nullptr);
                break;
            }
            const auto end = Clock::now();
            if (!std::equal(result.begin(), result.end(), expected.begin() + i * n))
                throw std::runtime_error("decision or callback mismatch");
            times[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }
        if (block >= 0) {
            for (auto v : times)
                std::cout << v << ' ';
            std::cout << '\n';
        }
    }
}
} // namespace

int main() {
    try {
        timing();
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
