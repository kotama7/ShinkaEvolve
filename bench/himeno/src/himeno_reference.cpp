#include "himeno.hpp"

#include <cmath>

namespace himeno {

double jacobi_step_reference(const HimenoConfig& cfg, HimenoFields& fields) {
    const int imax = cfg.imax;
    const int jmax = cfg.jmax;
    const int kmax = cfg.kmax;
    const double omega = 0.8;
    double gosa = 0.0;

    for (int i = 1; i < imax - 1; ++i) {
        for (int j = 1; j < jmax - 1; ++j) {
            for (int k = 1; k < kmax - 1; ++k) {
                const size_t center = idx(i, j, k, cfg);
                const size_t a_base = center * 6;
                const size_t bc_base = center * 3;

                const double neighbor_sum =
                    fields.a[a_base + 0] * fields.p[idx(i + 1, j, k, cfg)] +
                    fields.a[a_base + 1] * fields.p[idx(i - 1, j, k, cfg)] +
                    fields.a[a_base + 2] * fields.p[idx(i, j + 1, k, cfg)] +
                    fields.a[a_base + 3] * fields.p[idx(i, j - 1, k, cfg)] +
                    fields.a[a_base + 4] * fields.p[idx(i, j, k + 1, cfg)] +
                    fields.a[a_base + 5] * fields.p[idx(i, j, k - 1, cfg)];

                const double s0 =
                    neighbor_sum + fields.bnd[center] * fields.wrk1[center];
                const double ss = s0 / fields.c[bc_base];
                const double diff = ss - fields.p[center];
                gosa += diff * diff;
                fields.wrk2[center] = fields.p[center] + omega * diff;
            }
        }
    }
    return gosa;
}

HimenoResult run_reference(const HimenoConfig& cfg) {
    return run_kernel(cfg, jacobi_step_reference);
}

}  // namespace himeno
