#pragma once

#include <vector>

#include "himeno_config.hpp"

namespace himeno {

struct HimenoFields {
    std::vector<double> a;     // 6 * N
    std::vector<double> b;     // 3 * N (reserved for cross terms)
    std::vector<double> c;     // 3 * N (first entry used as denominator)
    std::vector<double> p;     // primary grid
    std::vector<double> bnd;   // boundary mask
    std::vector<double> wrk1;  // auxiliary input
    std::vector<double> wrk2;  // next-step output
};

using JacobiStepFn = double (*)(const HimenoConfig&, HimenoFields&);

size_t idx(int i, int j, int k, const HimenoConfig& cfg);

HimenoFields make_fields(const HimenoConfig& cfg);
void initialize_fields(HimenoFields& fields, const HimenoConfig& cfg);

double calculate_checksum(const HimenoFields& fields, const HimenoConfig& cfg);
double calculate_mflops(const HimenoConfig& cfg, double seconds);
bool almost_equal(double lhs, double rhs, double eps);

HimenoResult run_kernel(const HimenoConfig& cfg, JacobiStepFn step_fn);

double jacobi_step_reference(const HimenoConfig& cfg, HimenoFields& fields);
double jacobi_step_optimized(const HimenoConfig& cfg, HimenoFields& fields);

HimenoResult run_reference(const HimenoConfig& cfg);
HimenoResult run_optimized(const HimenoConfig& cfg);

}  // namespace himeno
