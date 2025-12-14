#pragma once

#include <cstddef>
#include <string>

namespace himeno {

struct HimenoConfig {
    int imax = 32;
    int jmax = 32;
    int kmax = 64;
    int iters = 50;
    int threads = 1;
    int warmup_iters = 2;
    int repeat = 3;
    double eps = 1e-8;
};

struct HimenoResult {
    double seconds = 0.0;
    double mflops = 0.0;
    double gosa = 0.0;
    double checksum = 0.0;
    bool valid = false;
};

enum class HimenoMode { Reference, Optimized, Both };

HimenoConfig config_for_size(const std::string& size_label, int iters_override);

}  // namespace himeno
