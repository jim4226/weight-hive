// Standalone, single-thread replay of the 28-score decision stage.
// Inputs are supplied by timing.py. No texts, judgments or per-row outputs
// are written. Every timed pass is checked against the reference off-clock.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int K = 28, MODES = 8, PASSES = 16;
enum Mode { Blind, Table, Enabled, Plain, Tight, Leader, Gap, Cascade };
using Byte = std::uint8_t;
using Scores = std::array<double, K>;
using Matrix = std::array<Scores, K>;
using Clock = std::chrono::steady_clock;
static_assert(sizeof(double) == 8 && sizeof(Matrix) == K*K*8);

template <class T>
std::vector<T> read_n(std::size_t n) {
    std::vector<T> a(n);
    if (!std::cin.read(reinterpret_cast<char*>(a.data()), n*sizeof(T)))
        throw std::runtime_error("short input");
    return a;
}

template <class T>
void check(const T& a) {
    for (const auto& item : a) check(item);
}
template <> void check(const double& v) {
    if (!std::isfinite(v)) throw std::runtime_error("nonfinite input");
}

struct Data {
    std::vector<Scores> raw;
    std::vector<Byte> ids;
    std::vector<Scores> bias;
    std::vector<Byte> enabled;
    std::vector<Matrix> bank, plain, leader;
    std::vector<Scores> gap;
    std::vector<double> scale;
};

inline int winner(const Scores& a) {
    return int(std::max_element(a.begin(), a.end()) - a.begin());
}

inline int specialist(const Scores& a, const Matrix& m, double peak) {
    Scores p, extra{};
    double sum = 0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp(a[i] - peak);
        sum += p[i];
    }
    for (int i = 0; i < K; ++i) {
        const double weight = p[i]/sum;
        for (int k = 0; k < K; ++k) extra[k] += weight*m[i][k];
    }
    for (int k = 0; k < K; ++k) extra[k] += a[k];
    return winner(extra);
}

template <Mode mode>
inline bool needs(const Data& d, int g, const Scores& a, int j) {
    constexpr bool use_gap = mode == Gap || mode == Cascade;
    double magnitude = d.scale[g];
    double second = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
        magnitude = std::max(magnitude, std::abs(a[k]));
        if constexpr (use_gap || mode == Tight) {
            if (j != k) second = std::max(second, a[k]);
        }
    }
    if (magnitude > std::numeric_limits<double>::max()/8) return true;
    const double guard = (64*(K+2)*std::numeric_limits<double>::epsilon())*magnitude;
    if constexpr (use_gap) {
        if (a[j] - second > d.gap[g][j] + guard) return false;
        if constexpr (mode == Gap) return true;
    }
    const auto& limit = (mode == Leader || mode == Cascade) ? d.leader[g][j] : d.plain[g][j];
    for (int k = 0; k < K; ++k) {
        if (j != k && a[j] - a[k] <= limit[k] + guard) {
            if constexpr (mode != Tight) return true;
            const double mass = 1/(1 + (K-1)*std::exp(second - a[j]));
            const auto& own = d.bank[g][j];
            for (int b = k; b < K; ++b) {
                if (b == j) continue;
                const double cap = limit[b] + mass*((own[b]-own[j])-limit[b]);
                if (a[j] - a[b] <= cap + guard) return true;
            }
            return false;
        }
    }
    return false;
}

template <Mode mode>
void evaluate(const Data& d, Byte* output) {
    for (std::size_t i = 0; i < d.raw.size(); ++i) {
        if constexpr (mode == Blind) {
            output[i] = Byte(winner(d.raw[i]));
            continue;
        }
        const int g = d.ids[i];
        Scores a;
        for (int k = 0; k < K; ++k) a[k] = d.raw[i][k] + d.bias[g][k];
        if (mode == Table || !d.enabled[g]) {
            output[i] = Byte(winner(a));
            continue;
        }
        double peak;
        if constexpr (mode == Enabled) {
            peak = *std::max_element(a.begin(), a.end());
        } else {
            const int j = winner(a);
            if (!needs<mode>(d, g, a, j)) {
                output[i] = Byte(j);
                continue;
            }
            peak = a[j];
        }
        output[i] = Byte(128 + specialist(a, d.bank[g], peak));
    }
}

void run() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1) throw std::runtime_error("binary mode");
#endif
    const auto shape = read_n<std::uint32_t>(2);
    const auto n = shape[0], m = shape[1];
    if (n == 0 || n > 100000 || m == 0 || m > 255) throw std::runtime_error("bad shape");
    const Data d{read_n<Scores>(n), read_n<Byte>(n), read_n<Scores>(m), read_n<Byte>(m),
                 read_n<Matrix>(m), read_n<Matrix>(m), read_n<Matrix>(m),
                 read_n<Scores>(m), read_n<double>(m)};
    const auto expected = read_n<Byte>(n*MODES);
    if (std::cin.peek() != EOF || *std::max_element(d.ids.begin(), d.ids.end()) >= m ||
        *std::max_element(d.enabled.begin(), d.enabled.end()) > 1)
        throw std::runtime_error("bad stream or reader");
    check(d.raw); check(d.bias); check(d.bank); check(d.plain); check(d.leader);
    check(d.gap); check(d.scale);

    std::vector<Byte> predictions(n);
    using Fn = void (*)(const Data&, Byte*);
    constexpr Fn methods[] = {evaluate<Blind>, evaluate<Table>, evaluate<Enabled>,
        evaluate<Plain>, evaluate<Tight>, evaluate<Leader>, evaluate<Gap>, evaluate<Cascade>};
    // A balanced Latin square. Each method precedes every other once per cycle.
    constexpr int order[] = {0, 1, 7, 2, 6, 3, 5, 4};
    long long ns[MODES][PASSES]{};
    for (int rep = -2; rep < PASSES; ++rep) {
        for (auto turn : order) {
            const int mode = (turn + rep + MODES) % MODES;
            const auto start = Clock::now();
            methods[mode](d, predictions.data());
            const auto stop = Clock::now();
            if (!std::equal(predictions.begin(), predictions.end(), expected.begin() + mode*n))
                throw std::runtime_error("prediction or call flag differs from Python reference");
            if (rep >= 0)
                ns[mode][rep] = std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
        }
    }
    for (const auto& row : ns) {
        for (long long t : row) std::cout << t << ' ';
        std::cout << '\n';
    }
}
}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
