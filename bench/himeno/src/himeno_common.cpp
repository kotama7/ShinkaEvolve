#include "himeno.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace himeno {

namespace {
struct Dim {
    int imax;
    int jmax;
    int kmax;
};

const std::unordered_map<std::string, Dim> kPresetSizes = {
    {"xs", {32, 32, 64}},
    {"s", {64, 64, 128}},
    {"m", {128, 128, 256}},
    {"l", {256, 256, 512}},
};

}  // namespace

HimenoConfig config_for_size(const std::string& size_label, int iters_override) {
    HimenoConfig cfg;
    std::string key;
    key.reserve(size_label.size());
    std::transform(
        size_label.begin(), size_label.end(), std::back_inserter(key),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    auto it = kPresetSizes.find(key);
    if (it == kPresetSizes.end()) {
        throw std::invalid_argument("Unknown size preset: " + size_label);
    }

    cfg.imax = it->second.imax;
    cfg.jmax = it->second.jmax;
    cfg.kmax = it->second.kmax;
    if (iters_override > 0) {
        cfg.iters = iters_override;
    }
    return cfg;
}

size_t idx(int i, int j, int k, const HimenoConfig& cfg) {
    return static_cast<size_t>((i * cfg.jmax + j) * cfg.kmax + k);
}

HimenoFields make_fields(const HimenoConfig& cfg) {
    const size_t total = static_cast<size_t>(cfg.imax) *
                         static_cast<size_t>(cfg.jmax) *
                         static_cast<size_t>(cfg.kmax);
    HimenoFields fields;
    fields.a.assign(total * 6, 0.0);
    fields.b.assign(total * 3, 0.0);
    fields.c.assign(total * 3, 0.0);
    fields.p.assign(total, 0.0);
    fields.bnd.assign(total, 0.0);
    fields.wrk1.assign(total, 0.0);
    fields.wrk2.assign(total, 0.0);
    return fields;
}

void initialize_fields(HimenoFields& fields, const HimenoConfig& cfg) {
    for (int i = 0; i < cfg.imax; ++i) {
        for (int j = 0; j < cfg.jmax; ++j) {
            for (int k = 0; k < cfg.kmax; ++k) {
                const size_t linear = idx(i, j, k, cfg);
                const size_t a_base = linear * 6;
                const size_t bc_base = linear * 3;

                for (int d = 0; d < 6; ++d) {
                    fields.a[a_base + static_cast<size_t>(d)] = 1.0;
                }
                for (int d = 0; d < 3; ++d) {
                    fields.b[bc_base + static_cast<size_t>(d)] = 0.0;
                }

                fields.c[bc_base + 0] = 6.0;  // denominator for Laplace average
                fields.c[bc_base + 1] = 1.0;
                fields.c[bc_base + 2] = 1.0;

                // Deterministic non-uniform initialization to keep gosa/ checksum stable
                const double seed =
                    static_cast<double>(((i + 1) * (j + 2) * (k + 3)) % 17);
                fields.p[linear] = seed * 0.01;
                fields.bnd[linear] = 1.0;
                fields.wrk1[linear] = 0.0;
                fields.wrk2[linear] = 0.0;
            }
        }
    }
}

double calculate_checksum(const HimenoFields& fields, const HimenoConfig& cfg) {
    double sum = 0.0;
    for (int i = 1; i < cfg.imax - 1; ++i) {
        for (int j = 1; j < cfg.jmax - 1; ++j) {
            for (int k = 1; k < cfg.kmax - 1; ++k) {
                sum += fields.p[idx(i, j, k, cfg)];
            }
        }
    }
    return sum;
}

double calculate_mflops(const HimenoConfig& cfg, double seconds) {
    if (seconds <= 0.0) {
        return 0.0;
    }
    const double points =
        static_cast<double>(cfg.imax - 2) * static_cast<double>(cfg.jmax - 2) *
        static_cast<double>(cfg.kmax - 2);
    // Standard Himeno flop approximation (34 ops per lattice point)
    const double operations = points * 34.0 * static_cast<double>(cfg.iters);
    return (operations / seconds) * 1.0e-6;
}

bool almost_equal(double lhs, double rhs, double eps) {
    return std::abs(lhs - rhs) <= eps;
}

HimenoResult run_kernel(const HimenoConfig& cfg, JacobiStepFn step_fn) {
    HimenoResult result;
    if (cfg.imax < 3 || cfg.jmax < 3 || cfg.kmax < 3 || cfg.iters <= 0) {
        result.valid = false;
        return result;
    }

#ifdef _OPENMP
    if (cfg.threads > 0) {
        omp_set_num_threads(cfg.threads);
    }
#endif

    const int repeats = std::max(1, cfg.repeat);
    const int warmups = std::max(0, cfg.warmup_iters);
    HimenoFields fields = make_fields(cfg);

    struct RunLog {
        double seconds;
        double gosa;
        double checksum;
    };
    std::vector<RunLog> run_logs;
    run_logs.reserve(static_cast<size_t>(repeats));

    for (int r = 0; r < repeats; ++r) {
        initialize_fields(fields, cfg);

        for (int w = 0; w < warmups; ++w) {
            step_fn(cfg, fields);
            std::swap(fields.p, fields.wrk2);
        }

        const auto start = std::chrono::steady_clock::now();
        double gosa = 0.0;
        for (int it = 0; it < cfg.iters; ++it) {
            gosa = step_fn(cfg, fields);
            std::swap(fields.p, fields.wrk2);
        }
        const auto end = std::chrono::steady_clock::now();
        const double seconds =
            std::chrono::duration<double>(end - start).count();
        const double checksum = calculate_checksum(fields, cfg);
        run_logs.push_back({seconds, gosa, checksum});
    }

    if (run_logs.empty()) {
        result.valid = false;
        return result;
    }

    const size_t mid = run_logs.size() / 2;
    std::nth_element(
        run_logs.begin(), run_logs.begin() + static_cast<std::ptrdiff_t>(mid),
        run_logs.end(), [](const RunLog& a, const RunLog& b) {
            return a.seconds < b.seconds;
        });

    const RunLog picked = run_logs[mid];
    result.seconds = picked.seconds;
    result.gosa = picked.gosa;
    result.checksum = picked.checksum;
    result.mflops = calculate_mflops(cfg, picked.seconds);
    result.valid =
        std::isfinite(result.gosa) && std::isfinite(result.checksum) &&
        picked.seconds > 0.0;
    return result;
}

}  // namespace himeno
