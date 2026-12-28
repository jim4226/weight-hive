// Timing starts after shared logits and specialist input features are available.
// A release build checks every choice and callback bit after every measured pass.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using byte = std::uint8_t;
using clock_type = std::chrono::steady_clock;
constexpr int modes = 4;
constexpr int rounds = 16;

template <class T> std::vector<T> read_array(std::size_t n) {
    std::vector<T> buffer(n);
    if (n && !std::cin.read(reinterpret_cast<char *>(buffer.data()), n * sizeof(T)))
        throw std::runtime_error("Incomplete input");
    return buffer;
}

template <int K> using Vec = std::array<double, K>;
template <int K> int winner(const double *z) { return int(std::max_element(z, z + K) - z); }

template <int K> double gap(const double *z) {
    const int a = winner<K>(z);
    double next = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < K; ++i)
        if (i != a)
            next = std::max(next, z[i]);
    return z[a] - next;
}

template <int K> void normalize(const double *z, double *p) {
    const double best = z[winner<K>(z)];
    double den = 0;
    for (int j = 0; j < K; ++j)
        den += (p[j] = std::exp(z[j] - best));
    for (int j = 0; j < K; ++j)
        p[j] /= den;
}

template <int K> bool recheck(const double *scores, double width) {
    // In the direct experiment the specialist has all the probability mass.
    // Compare the winner's lower odds with the runner-up's upper odds.
    Vec<K> p{};
    normalize<K>(scores, p.data());
    const int i = winner<K>(scores);
    double runner = 0;
    for (int j = 0; j < K; ++j)
        if (j != i)
            runner = std::max(runner, p[j]);
    const double f = std::exp(-std::min(700., width));
    return p[i] * f / (1 - p[i] + p[i] * f) <= runner / (runner + (1 - runner) * f);
}

template <int K, int D, bool reader> struct Inputs {
    const int n, groups;
    std::vector<double> base, aux, offset, teacher, weights, bias, parameters;
    std::vector<byte> keys, restart;
    std::vector<std::int32_t> expected;
    Inputs(int length, int owners) : n(length), groups(owners) {
        base = read_array<double>(n * K);
        aux = read_array<double>(reader ? 0 : n * D);
        offset = read_array<double>(groups * K);
        teacher = read_array<double>(groups * D * K);
        weights = read_array<double>(groups * 2 * K * K);
        bias = read_array<double>(groups * K);
        parameters = read_array<double>(groups * 3);
        keys = read_array<byte>(n);
        restart = read_array<byte>(n);
        expected = read_array<std::int32_t>(n * modes);
        if (!restart.front())
            throw std::runtime_error("No first session");
        for (int i = 0; i < n; ++i) {
            if (keys[i] >= groups || restart[i] > 1 ||
                (i > 0 && keys[i] != keys[i - 1] && !restart[i]))
                throw std::runtime_error("Bad profile or session boundary");
        }
        if (std::cin.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Unexpected extra input");
    }

    inline void ask(int i, int key, const double *z, double *out) const {
        const double *bank = teacher.data() + key * D * K;
        std::copy_n(z, K, out);
        if constexpr (reader) {
            static_assert(D == K);
            Vec<K> p{};
            for (int j = 0; j < K; ++j)
                out[j] += offset[key * K + j];
            normalize<K>(out, p.data());
            for (int a = 0; a < K; ++a)
                for (int b = 0; b < K; ++b)
                    out[b] += p[a] * bank[a * K + b];
        } else {
            const double *x = aux.data() + i * D;
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < K; ++b)
                    out[b] += x[a] * bank[a * K + b];
        }
    }

    inline void prior(int key, const double *z, double *change) const {
        const double *w = weights.data() + key * 2 * K * K;
        std::copy_n(bias.data() + key * K, K, change);
        Vec<K> p{};
        normalize<K>(z, p.data());
        double mean = 0;
        for (int j = 0; j < K; ++j)
            mean += z[j] / K;
        for (int j = 0; j < 2 * K; ++j) {
            double f = (j < K) ? z[j] - mean : p[j - K];
            for (int k = 0; k < K; ++k)
                change[k] += f * w[j * K + k];
        }
    }

    // 0 always ask, 1 copy after one request, 2 adaptive copy, 3 simple margin.
    template <int mode> void predict(std::vector<std::int32_t> &output) const {
        Vec<K> average{}, s{}, delta{};
        int calls = 0;
        for (int i = 0; i < n; ++i) {
            const int key = keys[i];
            const double *z = base.data() + i * K;
            const double *pars = parameters.data() + key * 3;
            bool request = true;
            if constexpr (mode == 0) {
                ask(i, key, z, s.data());
            } else if constexpr (mode == 3) {
                request = gap<K>(z) <= pars[2];
                if (request)
                    ask(i, key, z, s.data());
                else
                    std::copy_n(z, K, s.data());
            } else {
                if (restart[i]) {
                    calls = 0;
                    average.fill(0);
                }
                prior(key, z, delta.data());
                if (calls) {
                    const double fraction = calls * pars[0] / (1 + (calls - 1) * pars[0]);
                    for (int j = 0; j < K; ++j)
                        s[j] = z[j] + delta[j] + fraction * average[j];
                    request = mode == 2 && recheck<K>(s.data(), pars[1]);
                }
                if (request) {
                    ask(i, key, z, s.data());
                    double mean = 0;
                    for (int j = 0; j < K; ++j)
                        mean += (s[j] - z[j]) / K;
                    ++calls;
                    for (int j = 0; j < K; ++j)
                        average[j] += (s[j] - z[j] - mean - delta[j] - average[j]) / calls;
                }
            }
            output[i] = winner<K>(s.data()) + K * int(request);
        }
    }

    void execute() const {
        std::vector<std::int32_t> result(n);
        using Fn = void (Inputs::*)(std::vector<std::int32_t> &) const;
        const Fn run[modes] = {&Inputs::template predict<0>, &Inputs::template predict<1>,
                               &Inputs::template predict<2>, &Inputs::template predict<3>};
        std::mt19937 rng(91029);
        std::array<int, modes> order{0, 1, 2, 3};
        for (int b = -2; b < rounds; ++b) {
            std::shuffle(order.begin(), order.end(), rng);
            std::array<std::int64_t, modes> times{};
            for (int m : order) {
                const auto start = clock_type::now();
                (this->*run[m])(result);
                const auto end = clock_type::now();
                times[m] =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                if (!std::equal(result.begin(), result.end(), expected.begin() + m * n)) {
                    throw std::runtime_error("Decision or callback mismatch in mode " +
                                             std::to_string(m));
                }
            }
            if (b >= 0) {
                for (auto v : times)
                    std::cout << v << " ";
                std::cout << "\n";
            }
        }
    }
};
} // namespace

int main() {
    try {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        const auto config = read_array<std::int32_t>(4);
        if (config == std::vector<std::int32_t>({32710, 67, 28, 28}))
            Inputs<28, 28, true>(32710, 67).execute();
        else if (config == std::vector<std::int32_t>({2658, 14, 14, 1024}))
            Inputs<14, 1024, false>(2658, 14).execute();
        else if (config == std::vector<std::int32_t>({512, 4, 4, 8}))
            Inputs<4, 8, false>(512, 4).execute();
        else
            throw std::runtime_error("Unknown input size");
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
