#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "himeno.hpp"

using himeno::HimenoConfig;
using himeno::HimenoMode;
using himeno::HimenoResult;

namespace {

struct CliOptions {
    std::string size = "xs";
    int imax = -1;
    int jmax = -1;
    int kmax = -1;
    int iters = -1;
    int threads =
        static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int warmup = 2;
    int repeat = 3;
    double eps = 1e-8;
    std::string mode = "optimized";
    std::string output = "json";
    bool custom = false;
};

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "Options:\n"
        << "  --size {XS|S|M|L|custom}   Grid preset (default: XS)\n"
        << "  --imax N --jmax N --kmax N  Custom grid sizes (requires --size "
           "custom)\n"
        << "  --iters N                  Iterations per run (default: 50)\n"
        << "  --threads N                OpenMP threads (default: HW "
           "concurrency)\n"
        << "  --warmup N                 Warmup iterations (default: 2)\n"
        << "  --repeat N                 Measurement repeats (default: 3)\n"
        << "  --eps VAL                  Correctness tolerance (default: 1e-8)\n"
        << "  --mode reference|optimized|both (default: optimized)\n"
        << "  --output text|json         Output format (default: json)\n";
}

bool parse_int(const std::string& value, int& out) {
    try {
        out = std::stoi(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_double(const std::string& value, double& out) {
    try {
        out = std::stod(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) {
            opts.size = argv[++i];
            std::string lower = opts.size;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            opts.custom = (lower == "custom");
        } else if (arg == "--imax" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.imax)) {
                std::cerr << "Invalid --imax value\n";
                return false;
            }
        } else if (arg == "--jmax" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.jmax)) {
                std::cerr << "Invalid --jmax value\n";
                return false;
            }
        } else if (arg == "--kmax" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.kmax)) {
                std::cerr << "Invalid --kmax value\n";
                return false;
            }
        } else if (arg == "--iters" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.iters)) {
                std::cerr << "Invalid --iters value\n";
                return false;
            }
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.threads)) {
                std::cerr << "Invalid --threads value\n";
                return false;
            }
        } else if (arg == "--warmup" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.warmup)) {
                std::cerr << "Invalid --warmup value\n";
                return false;
            }
        } else if (arg == "--repeat" && i + 1 < argc) {
            if (!parse_int(argv[++i], opts.repeat)) {
                std::cerr << "Invalid --repeat value\n";
                return false;
            }
        } else if (arg == "--eps" && i + 1 < argc) {
            if (!parse_double(argv[++i], opts.eps)) {
                std::cerr << "Invalid --eps value\n";
                return false;
            }
        } else if (arg == "--mode" && i + 1 < argc) {
            opts.mode = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            opts.output = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    return true;
}

HimenoMode parse_mode(const std::string& mode_str) {
    std::string lower = mode_str;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if (lower == "reference") {
        return HimenoMode::Reference;
    }
    if (lower == "both") {
        return HimenoMode::Both;
    }
    return HimenoMode::Optimized;
}

std::string to_json(const std::string& mode, const HimenoResult& result) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss << std::setprecision(6);
    oss << "{\"mode\":\"" << mode << "\",";
    oss << "\"seconds\":" << result.seconds << ",";
    oss << "\"mflops\":" << result.mflops << ",";
    oss << "\"gosa\":" << result.gosa << ",";
    oss << "\"checksum\":" << result.checksum << ",";
    oss << "\"valid\":" << (result.valid ? "true" : "false") << "}";
    return oss.str();
}

void print_text(const std::string& mode, const HimenoResult& result) {
    std::cout << mode << " seconds=" << result.seconds
              << " mflops=" << result.mflops << " gosa=" << result.gosa
              << " checksum=" << result.checksum
              << " valid=" << (result.valid ? "true" : "false") << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CliOptions opts;
        if (!parse_args(argc, argv, opts)) {
            return 2;
        }

        HimenoConfig cfg;
        if (opts.custom) {
            if (opts.imax < 3 || opts.jmax < 3 || opts.kmax < 3) {
                std::cerr << "Custom size requires imax/jmax/kmax >= 3\n";
                return 2;
            }
            cfg.imax = opts.imax;
            cfg.jmax = opts.jmax;
            cfg.kmax = opts.kmax;
            if (opts.iters > 0) {
                cfg.iters = opts.iters;
            }
        } else {
            cfg = himeno::config_for_size(opts.size, opts.iters);
        }
        cfg.threads = std::max(1, opts.threads);
        cfg.warmup_iters = std::max(0, opts.warmup);
        cfg.repeat = std::max(1, opts.repeat);
        cfg.eps = (opts.eps > 0.0) ? opts.eps : 1e-8;

        const HimenoMode mode = parse_mode(opts.mode);

        HimenoResult ref_result;
        bool have_reference = false;
        // Run reference for correctness gate (always computed when optimized is used).
        if (mode == HimenoMode::Reference || mode == HimenoMode::Both ||
            mode == HimenoMode::Optimized) {
            ref_result = himeno::run_reference(cfg);
            have_reference = true;
        }

        HimenoResult opt_result;
        bool have_optimized = false;
        if (mode == HimenoMode::Optimized || mode == HimenoMode::Both) {
            opt_result = himeno::run_optimized(cfg);
            have_optimized = true;
        }

        if (have_reference) {
            ref_result.valid = ref_result.valid &&
                               std::isfinite(ref_result.gosa) &&
                               std::isfinite(ref_result.checksum);
        }

        if (have_optimized && have_reference) {
            const bool ref_ok = ref_result.valid;
            const bool gosa_ok =
                himeno::almost_equal(opt_result.gosa, ref_result.gosa, cfg.eps);
            const bool checksum_ok = himeno::almost_equal(
                opt_result.checksum, ref_result.checksum, cfg.eps * 10.0);
            opt_result.valid =
                opt_result.valid && ref_ok && gosa_ok && checksum_ok;
        }

        std::vector<std::pair<std::string, HimenoResult>> outputs;
        if (mode == HimenoMode::Reference) {
            outputs.push_back({"reference", ref_result});
        } else if (mode == HimenoMode::Optimized) {
            outputs.push_back({"optimized", opt_result});
        } else {
            outputs.push_back({"reference", ref_result});
            outputs.push_back({"optimized", opt_result});
        }

        for (const auto& entry : outputs) {
            if (opts.output == "text") {
                print_text(entry.first, entry.second);
            } else {
                std::cout << to_json(entry.first, entry.second) << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "run_himeno failed: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
