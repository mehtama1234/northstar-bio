#pragma once

#include "oracle/bio_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace northstar::bio::solvers {

inline std::vector<uint8_t> make_ab_sequence(int L) {
    // Amphipathic hydrophobic-polar sequence with ~60% A (1) and ~40% B (0)
    // Pattern: A A A B A A B B A A A B B A A B (16-mer repeat)
    static constexpr uint8_t pat[16] = {
        1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0
    };
    std::vector<uint8_t> seq(static_cast<std::size_t>(L));
    for (int i = 0; i < L; ++i) {
        seq[static_cast<std::size_t>(i)] = pat[i % 16];
    }
    return seq;
}

inline std::vector<double> make_extended_chain(int L, double b0 = 1.0) {
    // Extended 3D zig-zag chain with exact bond length b0 and ~120 deg backbone angle
    std::vector<double> R(static_cast<std::size_t>(3 * L), 0.0);
    const double step_x = b0 * std::sqrt(3.0) * 0.5; // cos(30 deg)
    const double step_y = b0 * 0.5;                  // sin(30 deg)
    for (int i = 1; i < L; ++i) {
        R[static_cast<std::size_t>(3 * i + 0)] = static_cast<double>(i) * step_x;
        R[static_cast<std::size_t>(3 * i + 1)] = (i % 2 == 0) ? 0.0 : step_y;
        R[static_cast<std::size_t>(3 * i + 2)] = 0.05 * std::sin(0.3 * static_cast<double>(i));
    }
    // Re-normalize each bond to exact b0
    for (int i = 1; i < L; ++i) {
        const std::size_t p3 = static_cast<std::size_t>(3 * (i - 1));
        const std::size_t c3 = static_cast<std::size_t>(3 * i);
        const double dx = R[c3 + 0] - R[p3 + 0];
        const double dy = R[c3 + 1] - R[p3 + 1];
        const double dz = R[c3 + 2] - R[p3 + 2];
        const double inv = b0 / std::sqrt(dx * dx + dy * dy + dz * dz);
        R[c3 + 0] = R[p3 + 0] + dx * inv;
        R[c3 + 1] = R[p3 + 1] + dy * inv;
        R[c3 + 2] = R[p3 + 2] + dz * inv;
    }
    return R;
}

// Reference non-vectorized scalar kernel for honest AVX2+FMA+OMP speedup comparison
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
inline double compute_protein_energy_forces_scalar(
    int L,
    const uint8_t* seq,
    const double* R,
    const oracle::ProteinParams& p,
    double* F // length 3*L, optional (may be nullptr)
) {
    double U = 0.0;
    if (F) {
        for (int k = 0; k < 3 * L; ++k) F[k] = 0.0;
    }

    // 1. Bonds
    for (int i = 0; i < L - 1; ++i) {
        const int i3 = 3 * i;
        const int j3 = 3 * (i + 1);
        const double dx = R[j3 + 0] - R[i3 + 0];
        const double dy = R[j3 + 1] - R[i3 + 1];
        const double dz = R[j3 + 2] - R[i3 + 2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double diff = r - p.b0;
        U += 0.5 * p.k_bond * diff * diff;
        if (F && r > 1e-15) {
            const double coef = (p.k_bond * diff) / r;
            F[i3 + 0] += coef * dx; F[i3 + 1] += coef * dy; F[i3 + 2] += coef * dz;
            F[j3 + 0] -= coef * dx; F[j3 + 1] -= coef * dy; F[j3 + 2] -= coef * dz;
        }
    }

    // 2. Angles
    for (int i = 0; i < L - 2; ++i) {
        const int i0 = 3 * i;
        const int i1 = 3 * (i + 1);
        const int i2 = 3 * (i + 2);
        const double ax = R[i0 + 0] - R[i1 + 0];
        const double ay = R[i0 + 1] - R[i1 + 1];
        const double az = R[i0 + 2] - R[i1 + 2];
        const double bx = R[i2 + 0] - R[i1 + 0];
        const double by = R[i2 + 1] - R[i1 + 1];
        const double bz = R[i2 + 2] - R[i1 + 2];
        const double ra2 = ax * ax + ay * ay + az * az;
        const double rb2 = bx * bx + by * by + bz * bz;
        const double ra = std::sqrt(ra2);
        const double rb = std::sqrt(rb2);
        if (ra > 1e-15 && rb > 1e-15) {
            const double inv_ra = 1.0 / ra;
            const double inv_rb = 1.0 / rb;
            const double cos_t = (ax * bx + ay * by + az * bz) * inv_ra * inv_rb;
            const double diff = cos_t - p.cos_theta0;
            U += 0.5 * p.k_angle * diff * diff;
            if (F) {
                const double dU = p.k_angle * diff;
                const double inv_rarb = inv_ra * inv_rb;
                const double inv_ra2 = 1.0 / ra2;
                const double inv_rb2 = 1.0 / rb2;
                const double g0x = dU * (bx * inv_rarb - cos_t * ax * inv_ra2);
                const double g0y = dU * (by * inv_rarb - cos_t * ay * inv_ra2);
                const double g0z = dU * (bz * inv_rarb - cos_t * az * inv_ra2);
                const double g2x = dU * (ax * inv_rarb - cos_t * bx * inv_rb2);
                const double g2y = dU * (ay * inv_rarb - cos_t * by * inv_rb2);
                const double g2z = dU * (az * inv_rarb - cos_t * bz * inv_rb2);
                F[i0 + 0] -= g0x; F[i0 + 1] -= g0y; F[i0 + 2] -= g0z;
                F[i2 + 0] -= g2x; F[i2 + 1] -= g2y; F[i2 + 2] -= g2z;
                F[i1 + 0] += g0x + g2x; F[i1 + 1] += g0y + g2y; F[i1 + 2] += g0z + g2z;
            }
        }
    }

    // 3. Non-bonded Lennard-Jones 12-6
    for (int i = 0; i < L - 2; ++i) {
        const int i3 = 3 * i;
        const double xi = R[i3 + 0], yi = R[i3 + 1], zi = R[i3 + 2];
        const uint8_t ti = seq[i];
        for (int j = i + 2; j < L; ++j) {
            const int j3 = 3 * j;
            const double dx = R[j3 + 0] - xi;
            const double dy = R[j3 + 1] - yi;
            const double dz = R[j3 + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv2 = 1.0 / r2;
            const double inv6 = inv2 * inv2 * inv2;
            const double inv12 = inv6 * inv6;
            const double cij = oracle::ab_lj_coeff(ti, seq[j]);
            U += 4.0 * (inv12 - cij * inv6);
            if (F) {
                const double fc = -24.0 * inv2 * (2.0 * inv12 - cij * inv6);
                const double fx = fc * dx, fy = fc * dy, fz = fc * dz;
                F[i3 + 0] += fx; F[i3 + 1] += fy; F[i3 + 2] += fz;
                F[j3 + 0] -= fx; F[j3 + 1] -= fy; F[j3 + 2] -= fz;
            }
        }
    }
    return U;
}

// Precomputed sequence coefficient table + SoA scratch buffers for AVX2+FMA
struct ProteinAVX2Workspace {
    int L = 0;
    std::vector<double> c_table; // 2 x L: row 0 for ti==0, row 1 for ti==1
    std::vector<double> xs, ys, zs;
    std::vector<double> fx, fy, fz;
    std::vector<double> bdx, bdy, bdz, binv;

    void init(int len, const uint8_t* seq) {
        L = len;
        c_table.resize(static_cast<std::size_t>(2 * L));
        for (int j = 0; j < L; ++j) {
            c_table[static_cast<std::size_t>(0 * L + j)] = oracle::ab_lj_coeff(0, seq[j]);
            c_table[static_cast<std::size_t>(1 * L + j)] = oracle::ab_lj_coeff(1, seq[j]);
        }
        xs.resize(static_cast<std::size_t>(L));
        ys.resize(static_cast<std::size_t>(L));
        zs.resize(static_cast<std::size_t>(L));
        fx.resize(static_cast<std::size_t>(L));
        fy.resize(static_cast<std::size_t>(L));
        fz.resize(static_cast<std::size_t>(L));
        bdx.resize(static_cast<std::size_t>(L));
        bdy.resize(static_cast<std::size_t>(L));
        bdz.resize(static_cast<std::size_t>(L));
        binv.resize(static_cast<std::size_t>(L));
    }
};

inline double compute_protein_energy_forces_avx2(
    int L,
    const uint8_t* __restrict__ seq,
    const double* __restrict__ R,
    const oracle::ProteinParams& p,
    ProteinAVX2Workspace& ws,
    double* __restrict__ F // length 3*L, optional (may be nullptr)
) {
    if (ws.L != L) ws.init(L, seq);

    double* __restrict__ X = ws.xs.data();
    double* __restrict__ Y = ws.ys.data();
    double* __restrict__ Z = ws.zs.data();
    double* __restrict__ FX = ws.fx.data();
    double* __restrict__ FY = ws.fy.data();
    double* __restrict__ FZ = ws.fz.data();
    double* __restrict__ BDX = ws.bdx.data();
    double* __restrict__ BDY = ws.bdy.data();
    double* __restrict__ BDZ = ws.bdz.data();
    double* __restrict__ BINV = ws.binv.data();

    // Pack AoS -> SoA
    for (int i = 0; i < L; ++i) {
        X[i] = R[3 * i + 0];
        Y[i] = R[3 * i + 1];
        Z[i] = R[3 * i + 2];
    }
    if (F) {
        for (int i = 0; i < L; ++i) {
            FX[i] = 0.0;
            FY[i] = 0.0;
            FZ[i] = 0.0;
        }
    }

    double U = 0.0;

    // 1. Harmonic peptide bonds (caching bond vectors & 1/r for reuse in angle term)
    for (int i = 0; i < L - 1; ++i) {
        const double dx = X[i + 1] - X[i];
        const double dy = Y[i + 1] - Y[i];
        const double dz = Z[i + 1] - Z[i];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
        BDX[i] = dx;
        BDY[i] = dy;
        BDZ[i] = dz;
        BINV[i] = inv_r;
        const double diff = r - p.b0;
        U += 0.5 * p.k_bond * diff * diff;
        if (F && inv_r > 0.0) {
            const double coef = p.k_bond * diff * inv_r;
            FX[i] += coef * dx;     FY[i] += coef * dy;     FZ[i] += coef * dz;
            FX[i + 1] -= coef * dx; FY[i + 1] -= coef * dy; FZ[i + 1] -= coef * dz;
        }
    }

    // 2. Angular bending (reuses cached bond vectors & 1/r — zero extra sqrt/div!)
    for (int i = 0; i < L - 2; ++i) {
        const double inv_ra = BINV[i];
        const double inv_rb = BINV[i + 1];
        if (inv_ra > 0.0 && inv_rb > 0.0) {
            const double ax = -BDX[i], ay = -BDY[i], az = -BDZ[i];
            const double bx = BDX[i + 1], by = BDY[i + 1], bz = BDZ[i + 1];
            const double inv_rarb = inv_ra * inv_rb;
            const double cos_t = (ax * bx + ay * by + az * bz) * inv_rarb;
            const double diff = cos_t - p.cos_theta0;
            U += 0.5 * p.k_angle * diff * diff;
            if (F) {
                const double dU = p.k_angle * diff;
                const double inv_ra2 = inv_ra * inv_ra;
                const double inv_rb2 = inv_rb * inv_rb;
                const double g0x = dU * (bx * inv_rarb - cos_t * ax * inv_ra2);
                const double g0y = dU * (by * inv_rarb - cos_t * ay * inv_ra2);
                const double g0z = dU * (bz * inv_rarb - cos_t * az * inv_ra2);
                const double g2x = dU * (ax * inv_rarb - cos_t * bx * inv_rb2);
                const double g2y = dU * (ay * inv_rarb - cos_t * by * inv_rb2);
                const double g2z = dU * (az * inv_rarb - cos_t * bz * inv_rb2);
                FX[i] -= g0x;     FY[i] -= g0y;     FZ[i] -= g0z;
                FX[i + 2] -= g2x; FY[i + 2] -= g2y; FZ[i + 2] -= g2z;
                FX[i + 1] += g0x + g2x; FY[i + 1] += g0y + g2y; FZ[i + 1] += g0z + g2z;
            }
        }
    }

    // 3. AVX2 + FMA vectorized Lennard-Jones 12-6 (4-wide FP64, exact vdivpd)
#if defined(__AVX2__) && defined(__FMA__)
    const double* __restrict__ CTAB = ws.c_table.data();
    auto run_lj_avx2 = [&](auto compute_forces_tag) {
        constexpr bool kForces = decltype(compute_forces_tag)::value;
        const __m256d v_one = _mm256_set1_pd(1.0);
        const __m256d v_two = _mm256_set1_pd(2.0);
        const __m256d v_four = _mm256_set1_pd(4.0);
        const __m256d v_m24 = _mm256_set1_pd(-24.0);
        __m256d v_u_acc = _mm256_setzero_pd();

        for (int i = 0; i < L - 2; ++i) {
            const double xi = X[i], yi = Y[i], zi = Z[i];
            const __m256d v_xi = _mm256_set1_pd(xi);
            const __m256d v_yi = _mm256_set1_pd(yi);
            const __m256d v_zi = _mm256_set1_pd(zi);
            const double* __restrict__ c_row = CTAB + static_cast<std::size_t>(seq[i] ? L : 0);

            __m256d v_fxi = _mm256_setzero_pd();
            __m256d v_fyi = _mm256_setzero_pd();
            __m256d v_fzi = _mm256_setzero_pd();

            int j = i + 2;
            for (; j + 3 < L; j += 4) {
                const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(X + j), v_xi);
                const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(Y + j), v_yi);
                const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(Z + j), v_zi);

                const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
                const __m256d inv2 = _mm256_div_pd(v_one, r2);
                const __m256d inv6 = _mm256_mul_pd(_mm256_mul_pd(inv2, inv2), inv2);
                const __m256d inv12 = _mm256_mul_pd(inv6, inv6);
                const __m256d cij = _mm256_loadu_pd(c_row + j);

                v_u_acc = _mm256_fmadd_pd(v_four, _mm256_fnmadd_pd(cij, inv6, inv12), v_u_acc);

                if constexpr (kForces) {
                    const __m256d fc = _mm256_mul_pd(
                        _mm256_mul_pd(v_m24, inv2),
                        _mm256_fnmadd_pd(cij, inv6, _mm256_mul_pd(v_two, inv12)));

                    const __m256d dfx = _mm256_mul_pd(fc, dx);
                    const __m256d dfy = _mm256_mul_pd(fc, dy);
                    const __m256d dfz = _mm256_mul_pd(fc, dz);

                    v_fxi = _mm256_add_pd(v_fxi, dfx);
                    v_fyi = _mm256_add_pd(v_fyi, dfy);
                    v_fzi = _mm256_add_pd(v_fzi, dfz);

                    _mm256_storeu_pd(FX + j, _mm256_sub_pd(_mm256_loadu_pd(FX + j), dfx));
                    _mm256_storeu_pd(FY + j, _mm256_sub_pd(_mm256_loadu_pd(FY + j), dfy));
                    _mm256_storeu_pd(FZ + j, _mm256_sub_pd(_mm256_loadu_pd(FZ + j), dfz));
                }
            }

            if constexpr (kForces) {
                alignas(32) double t[4];
                _mm256_store_pd(t, v_fxi); FX[i] += t[0] + t[1] + t[2] + t[3];
                _mm256_store_pd(t, v_fyi); FY[i] += t[0] + t[1] + t[2] + t[3];
                _mm256_store_pd(t, v_fzi); FZ[i] += t[0] + t[1] + t[2] + t[3];
            }

            for (; j < L; ++j) {
                const double dx = X[j] - xi;
                const double dy = Y[j] - yi;
                const double dz = Z[j] - zi;
                const double inv2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                const double inv6 = inv2 * inv2 * inv2;
                const double inv12 = inv6 * inv6;
                const double cij = c_row[j];
                U += 4.0 * (inv12 - cij * inv6);
                if constexpr (kForces) {
                    const double fc = -24.0 * inv2 * (2.0 * inv12 - cij * inv6);
                    const double dfx = fc * dx, dfy = fc * dy, dfz = fc * dz;
                    FX[i] += dfx; FY[i] += dfy; FZ[i] += dfz;
                    FX[j] -= dfx; FY[j] -= dfy; FZ[j] -= dfz;
                }
            }
        }

        alignas(32) double u_lanes[4];
        _mm256_store_pd(u_lanes, v_u_acc);
        U += u_lanes[0] + u_lanes[1] + u_lanes[2] + u_lanes[3];
    };

    if (F) {
        run_lj_avx2(std::true_type{});
    } else {
        run_lj_avx2(std::false_type{});
    }
#else
    return compute_protein_energy_forces_scalar(L, seq, R, p, F);
#endif

    if (F) {
        for (int i = 0; i < L; ++i) {
            F[3 * i + 0] = ws.fx[static_cast<std::size_t>(i)];
            F[3 * i + 1] = ws.fy[static_cast<std::size_t>(i)];
            F[3 * i + 2] = ws.fz[static_cast<std::size_t>(i)];
        }
    }
    return U;
}

struct ProteinFoldResult {
    int L = 0;
    double initial_energy = 0.0;
    double final_energy = 0.0;
    double initial_rg = 0.0;
    double final_rg = 0.0;
    double max_force_err_vs_oracle = 0.0;
    double max_fd_err = 0.0;
    double rel_energy_err = 0.0;
    bool oracle_pass = false;
    std::vector<uint8_t> seq;
    std::vector<double> R;
    std::vector<double> F;
    std::vector<double> energy_trajectory;
    std::vector<double> rg_trajectory;
};

namespace detail {

// Rotate tail [pivot_idx+1 .. L-1] around axis u through R[pivot_idx] by angle theta
inline void apply_pivot_rotation(
    int L,
    std::vector<double>& R,
    int pivot_idx,
    double ux, double uy, double uz,
    double theta
) {
    const double ox = R[static_cast<std::size_t>(3 * pivot_idx + 0)];
    const double oy = R[static_cast<std::size_t>(3 * pivot_idx + 1)];
    const double oz = R[static_cast<std::size_t>(3 * pivot_idx + 2)];
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double omc = 1.0 - c;

    for (int i = pivot_idx + 1; i < L; ++i) {
        const std::size_t i3 = static_cast<std::size_t>(3 * i);
        const double vx = R[i3 + 0] - ox;
        const double vy = R[i3 + 1] - oy;
        const double vz = R[i3 + 2] - oz;
        const double dot = ux * vx + uy * vy + uz * vz;
        const double cx = uy * vz - uz * vy;
        const double cy = uz * vx - ux * vz;
        const double cz = ux * vy - uy * vx;
        R[i3 + 0] = ox + vx * c + cx * s + ux * dot * omc;
        R[i3 + 1] = oy + vy * c + cy * s + uy * dot * omc;
        R[i3 + 2] = oz + vz * c + cz * s + uz * dot * omc;
    }
}

inline void fire_minimize(
    int L,
    const uint8_t* seq,
    std::vector<double>& R,
    std::vector<double>& F,
    double& U,
    const oracle::ProteinParams& p,
    ProteinAVX2Workspace& ws,
    int max_steps = 800
) {
    const int N3 = 3 * L;
    std::vector<double> V(static_cast<std::size_t>(N3), 0.0);
    F.resize(static_cast<std::size_t>(N3));

    U = compute_protein_energy_forces_avx2(L, seq, R.data(), p, ws, F.data());
    double best_U = U;
    std::vector<double> best_R = R;

    double dt = 0.004;
    const double dt_max = 0.025;
    const double dt_min = 1e-5;
    double alpha = 0.1;
    int n_pos = 0;

    for (int step = 0; step < max_steps; ++step) {
        // First half-step velocity
        double max_step = 0.0;
        for (int k = 0; k < N3; ++k) {
            V[static_cast<std::size_t>(k)] += 0.5 * dt * F[static_cast<std::size_t>(k)];
            max_step = std::max(max_step, std::abs(dt * V[static_cast<std::size_t>(k)]));
        }
        // Step clamp to prevent stepping into LJ singularity
        const double scale = (max_step > 0.04) ? (0.04 / max_step) : 1.0;
        for (int k = 0; k < N3; ++k) {
            R[static_cast<std::size_t>(k)] += scale * dt * V[static_cast<std::size_t>(k)];
        }

        const double U_new = compute_protein_energy_forces_avx2(L, seq, R.data(), p, ws, F.data());
        if (!std::isfinite(U_new)) {
            R = best_R;
            U = compute_protein_energy_forces_avx2(L, seq, R.data(), p, ws, F.data());
            std::fill(V.begin(), V.end(), 0.0);
            dt = std::max(dt * 0.25, dt_min);
            alpha = 0.1;
            n_pos = 0;
            continue;
        }

        double P = 0.0;
        double fn2 = 0.0;
        double vn2 = 0.0;
        double fmax = 0.0;
        for (int k = 0; k < N3; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            V[kk] += 0.5 * dt * F[kk];
            P += F[kk] * V[kk];
            fn2 += F[kk] * F[kk];
            vn2 += V[kk] * V[kk];
            fmax = std::max(fmax, std::abs(F[kk]));
        }

        U = U_new;
        if (U < best_U) {
            best_U = U;
            best_R = R;
        }
        if (fmax < 1e-6) break;

        if (P > 0.0 && fn2 > 1e-30) {
            const double mix = alpha * std::sqrt(vn2 / fn2);
            const double oma = 1.0 - alpha;
            for (int k = 0; k < N3; ++k) {
                const std::size_t kk = static_cast<std::size_t>(k);
                V[kk] = oma * V[kk] + mix * F[kk];
            }
            if (++n_pos > 5) {
                dt = std::min(dt * 1.1, dt_max);
                alpha *= 0.99;
            }
        } else {
            std::fill(V.begin(), V.end(), 0.0);
            dt = std::max(dt * 0.5, dt_min);
            alpha = 0.1;
            n_pos = 0;
        }
    }

    R = best_R;
    U = compute_protein_energy_forces_avx2(L, seq, R.data(), p, ws, F.data());
}

} // namespace detail

inline ProteinFoldResult fold_protein_omp(
    int L,
    int n_starts = 16,
    int sa_steps = 1800,
    int fire_steps = 900,
    const oracle::ProteinParams& p = oracle::ProteinParams{}
) {
    const auto seq = make_ab_sequence(L);
    const auto R_init = make_extended_chain(L, p.b0);

    ProteinAVX2Workspace ws0;
    ws0.init(L, seq.data());
    const double U_init = compute_protein_energy_forces_avx2(L, seq.data(), R_init.data(), p, ws0, nullptr);
    const double rg_init = oracle::compute_radius_of_gyration(L, R_init.data());

    struct StartOut {
        double U = std::numeric_limits<double>::infinity();
        std::vector<double> R;
        std::vector<double> e_traj;
        std::vector<double> rg_traj;
    };
    std::vector<StartOut> starts(static_cast<std::size_t>(n_starts));

    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < n_starts; ++s) {
        std::mt19937_64 rng(20260420ULL + static_cast<uint64_t>(s) * 1000003ULL + static_cast<uint64_t>(L) * 7919ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> um11(-1.0, 1.0);
        std::uniform_int_distribution<int> pivot_dist(1, L - 2);

        ProteinAVX2Workspace ws;
        ws.init(L, seq.data());

        std::vector<double> R = R_init;
        double U = compute_protein_energy_forces_avx2(L, seq.data(), R.data(), p, ws, nullptr);
        double best_U = U;
        std::vector<double> best_R = R;

        std::vector<double> e_traj;
        std::vector<double> rg_traj;
        const int traj_stride = std::max(1, sa_steps / 40);
        e_traj.push_back(U);
        rg_traj.push_back(rg_init);

        // Stage A: Simulated Annealing with bond-preserving 3D pivot moves
        const double T_start = 2.5;
        const double T_end = 0.04;
        std::vector<double> R_try(static_cast<std::size_t>(3 * L));
        for (int step = 0; step < sa_steps; ++step) {
            const double frac = static_cast<double>(step) / static_cast<double>(std::max(1, sa_steps - 1));
            const double T = T_start * std::pow(T_end / T_start, frac);
            const double max_ang = 1.6 * (1.0 - 0.75 * frac);

            R_try = R;
            const int piv = pivot_dist(rng);
            double ux = um11(rng), uy = um11(rng), uz = um11(rng);
            const double un = std::sqrt(ux * ux + uy * uy + uz * uz);
            if (un < 1e-8) continue;
            ux /= un; uy /= un; uz /= un;
            const double theta = um11(rng) * max_ang;
            detail::apply_pivot_rotation(L, R_try, piv, ux, uy, uz, theta);

            const double U_try = compute_protein_energy_forces_avx2(L, seq.data(), R_try.data(), p, ws, nullptr);
            if (std::isfinite(U_try) && U_try < 1e6) {
                const double dU = U_try - U;
                if (dU <= 0.0 || u01(rng) < std::exp(-dU / T)) {
                    R.swap(R_try);
                    U = U_try;
                    if (U < best_U) {
                        best_U = U;
                        best_R = R;
                    }
                }
            }

            if ((step + 1) % traj_stride == 0) {
                e_traj.push_back(best_U);
                rg_traj.push_back(oracle::compute_radius_of_gyration(L, best_R.data()));
            }
        }

        // Stage B: FIRE continuous-space gradient relaxation
        R = best_R;
        std::vector<double> F;
        detail::fire_minimize(L, seq.data(), R, F, U, p, ws, fire_steps);
        e_traj.push_back(U);
        rg_traj.push_back(oracle::compute_radius_of_gyration(L, R.data()));

        starts[static_cast<std::size_t>(s)].U = U;
        starts[static_cast<std::size_t>(s)].R = std::move(R);
        starts[static_cast<std::size_t>(s)].e_traj = std::move(e_traj);
        starts[static_cast<std::size_t>(s)].rg_traj = std::move(rg_traj);
    }

    int best_idx = 0;
    for (int s = 1; s < n_starts; ++s) {
        if (starts[static_cast<std::size_t>(s)].U < starts[static_cast<std::size_t>(best_idx)].U) {
            best_idx = s;
        }
    }

    ProteinFoldResult res;
    res.L = L;
    res.initial_energy = U_init;
    res.initial_rg = rg_init;
    res.seq = seq;
    res.R = std::move(starts[static_cast<std::size_t>(best_idx)].R);
    res.F.resize(static_cast<std::size_t>(3 * L));
    res.final_energy = compute_protein_energy_forces_avx2(L, res.seq.data(), res.R.data(), p, ws0, res.F.data());
    res.final_rg = oracle::compute_radius_of_gyration(L, res.R.data());
    res.energy_trajectory = std::move(starts[static_cast<std::size_t>(best_idx)].e_traj);
    res.rg_trajectory = std::move(starts[static_cast<std::size_t>(best_idx)].rg_traj);

    const auto ver = oracle::verify_protein_folding(L, res.seq.data(), res.R.data(), res.final_energy, res.F.data(), p);
    res.oracle_pass = ver.pass;
    res.rel_energy_err = ver.rel_energy_err;
    res.max_force_err_vs_oracle = ver.max_force_err;
    res.max_fd_err = ver.max_fd_err;
    return res;
}

} // namespace northstar::bio::solvers
