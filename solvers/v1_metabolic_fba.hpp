#pragma once

#include "oracle/bio_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace northstar::bio::solvers {

struct MetabolicNetwork {
    oracle::FBAProblem problem;
    std::vector<std::string> metabolite_names;
    std::vector<std::string> reaction_names;
    int biomass_rxn_idx = -1;
};

inline MetabolicNetwork build_core_carbon_network() {
    MetabolicNetwork net;
    net.metabolite_names = {
        "glc_e", "g6p", "f6p", "fbp", "dhap", "g3p", "bpg13", "pg3", "pg2", "pep",
        "pyr", "accoa", "cit", "icit", "akg", "succoa", "succ", "fum", "mal", "oaa",
        "pg6", "ru5p", "r5p", "xu5p", "s7p", "e4p", "atp", "nadh", "nadph", "o2"
    };
    net.reaction_names = {
        "EX_glc", "GLCpts", "EX_o2", "EX_lac", "EX_ac",
        "GLK", "PGI", "PFK", "FBP", "FBA", "TPI", "GAPD", "PGK", "PGM", "ENO", "PYK",
        "PDH", "PPC", "PPCK", "ME1", "ME2",
        "CS", "ACONT", "ICDHyr", "AKGDH", "SUCOAS", "SUCDi", "FUM", "MDH", "GLYOX", "PYC",
        "G6PDH2r", "GND", "RPI", "RPE", "TKT1", "TALA", "TKT2", "EDD_EDA",
        "NADH_OX", "THD2", "NADTRHD", "ATPM", "EX_etoh", "BIOMASS"
    };

    const int m = static_cast<int>(net.metabolite_names.size()); // 30
    const int n = static_cast<int>(net.reaction_names.size());   // 45
    net.problem.m = m;
    net.problem.n = n;
    net.problem.S.assign(static_cast<std::size_t>(m * n), 0.0);
    net.problem.lb.assign(static_cast<std::size_t>(n), 0.0);
    net.problem.ub.assign(static_cast<std::size_t>(n), 20.0);
    net.problem.c.assign(static_cast<std::size_t>(n), 0.0);

    auto mid = [&](const std::string& name) -> int {
        for (int i = 0; i < m; ++i) {
            if (net.metabolite_names[static_cast<std::size_t>(i)] == name) return i;
        }
        throw std::runtime_error("unknown metabolite: " + name);
    };
    auto set_rxn = [&](int r, double lb, double ub,
                       std::initializer_list<std::pair<const char*, double>> stoich) {
        net.problem.lb[static_cast<std::size_t>(r)] = lb;
        net.problem.ub[static_cast<std::size_t>(r)] = ub;
        for (const auto& kv : stoich) {
            const int i = mid(kv.first);
            net.problem.S[static_cast<std::size_t>(i * n + r)] += kv.second;
        }
    };

    // Exchanges & Transport (0..4)
    set_rxn(0, 0.0, 10.0, {{"glc_e", 1.0}});                                    // EX_glc
    set_rxn(1, 0.0, 20.0, {{"glc_e", -1.0}, {"pep", -1.0}, {"g6p", 1.0}, {"pyr", 1.0}}); // GLCpts
    set_rxn(2, 0.0, 20.0, {{"o2", 1.0}});                                       // EX_o2
    set_rxn(3, 0.0, 20.0, {{"pyr", -1.0}, {"nadh", -1.0}});                     // EX_lac
    set_rxn(4, 0.0, 20.0, {{"accoa", -1.0}, {"atp", 1.0}});                     // EX_ac

    // Glycolysis (5..15)
    set_rxn(5, 0.0, 10.0, {{"glc_e", -1.0}, {"atp", -1.0}, {"g6p", 1.0}});      // GLK
    set_rxn(6, -20.0, 20.0, {{"g6p", -1.0}, {"f6p", 1.0}});                     // PGI
    set_rxn(7, 0.0, 20.0, {{"f6p", -1.0}, {"atp", -1.0}, {"fbp", 1.0}});        // PFK
    set_rxn(8, 0.0, 20.0, {{"fbp", -1.0}, {"f6p", 1.0}});                       // FBP
    set_rxn(9, -20.0, 20.0, {{"fbp", -1.0}, {"dhap", 1.0}, {"g3p", 1.0}});      // FBA
    set_rxn(10, -20.0, 20.0, {{"dhap", -1.0}, {"g3p", 1.0}});                   // TPI
    set_rxn(11, -20.0, 20.0, {{"g3p", -1.0}, {"bpg13", 1.0}, {"nadh", 1.0}});   // GAPD
    set_rxn(12, -20.0, 20.0, {{"bpg13", -1.0}, {"pg3", 1.0}, {"atp", 1.0}});    // PGK
    set_rxn(13, -20.0, 20.0, {{"pg3", -1.0}, {"pg2", 1.0}});                    // PGM
    set_rxn(14, -20.0, 20.0, {{"pg2", -1.0}, {"pep", 1.0}});                    // ENO
    set_rxn(15, 0.0, 20.0, {{"pep", -1.0}, {"pyr", 1.0}, {"atp", 1.0}});        // PYK

    // Pyruvate & Anaplerosis (16..20)
    set_rxn(16, 0.0, 20.0, {{"pyr", -1.0}, {"accoa", 1.0}, {"nadh", 1.0}});     // PDH
    set_rxn(17, 0.0, 20.0, {{"pep", -1.0}, {"oaa", 1.0}});                      // PPC
    set_rxn(18, 0.0, 20.0, {{"oaa", -1.0}, {"atp", -1.0}, {"pep", 1.0}});       // PPCK
    set_rxn(19, 0.0, 20.0, {{"mal", -1.0}, {"pyr", 1.0}, {"nadh", 1.0}});       // ME1
    set_rxn(20, 0.0, 20.0, {{"mal", -1.0}, {"pyr", 1.0}, {"nadph", 1.0}});      // ME2

    // TCA Cycle & Glyoxylate Shunt (21..30)
    set_rxn(21, 0.0, 20.0, {{"accoa", -1.0}, {"oaa", -1.0}, {"cit", 1.0}});     // CS
    set_rxn(22, -20.0, 20.0, {{"cit", -1.0}, {"icit", 1.0}});                   // ACONT
    set_rxn(23, 0.0, 20.0, {{"icit", -1.0}, {"akg", 1.0}, {"nadph", 1.0}});     // ICDHyr
    set_rxn(24, 0.0, 20.0, {{"akg", -1.0}, {"succoa", 1.0}, {"nadh", 1.0}});    // AKGDH
    set_rxn(25, -20.0, 20.0, {{"succoa", -1.0}, {"succ", 1.0}, {"atp", 1.0}});  // SUCOAS
    set_rxn(26, 0.0, 20.0, {{"succ", -1.0}, {"fum", 1.0}, {"nadh", 0.5}});      // SUCDi
    set_rxn(27, -20.0, 20.0, {{"fum", -1.0}, {"mal", 1.0}});                    // FUM
    set_rxn(28, -20.0, 20.0, {{"mal", -1.0}, {"oaa", 1.0}, {"nadh", 1.0}});     // MDH
    set_rxn(29, 0.0, 20.0, {{"icit", -1.0}, {"accoa", -1.0}, {"succ", 1.0}, {"mal", 1.0}}); // GLYOX
    set_rxn(30, 0.0, 20.0, {{"pyr", -1.0}, {"atp", -1.0}, {"oaa", 1.0}});       // PYC

    // Pentose Phosphate Pathway (31..38)
    set_rxn(31, 0.0, 20.0, {{"g6p", -1.0}, {"pg6", 1.0}, {"nadph", 1.0}});      // G6PDH2r
    set_rxn(32, 0.0, 20.0, {{"pg6", -1.0}, {"ru5p", 1.0}, {"nadph", 1.0}});     // GND
    set_rxn(33, -20.0, 20.0, {{"ru5p", -1.0}, {"r5p", 1.0}});                   // RPI
    set_rxn(34, -20.0, 20.0, {{"ru5p", -1.0}, {"xu5p", 1.0}});                  // RPE
    set_rxn(35, -20.0, 20.0, {{"r5p", -1.0}, {"xu5p", -1.0}, {"g3p", 1.0}, {"s7p", 1.0}}); // TKT1
    set_rxn(36, -20.0, 20.0, {{"g3p", -1.0}, {"s7p", -1.0}, {"f6p", 1.0}, {"e4p", 1.0}});  // TALA
    set_rxn(37, -20.0, 20.0, {{"xu5p", -1.0}, {"e4p", -1.0}, {"f6p", 1.0}, {"g3p", 1.0}}); // TKT2
    set_rxn(38, 0.0, 20.0, {{"pg6", -1.0}, {"pyr", 1.0}, {"g3p", 1.0}});        // EDD_EDA

    // Oxidative Phosphorylation, Transhydrogenase & Maintenance (39..43)
    set_rxn(39, 0.0, 40.0, {{"nadh", -1.0}, {"o2", -0.5}, {"atp", 2.5}});       // NADH_OX
    set_rxn(40, 0.0, 20.0, {{"nadh", -1.0}, {"atp", -0.5}, {"nadph", 1.0}});    // THD2
    set_rxn(41, 0.0, 20.0, {{"nadph", -1.0}, {"nadh", 1.0}});                   // NADTRHD
    set_rxn(42, 0.0, 100.0, {{"atp", -1.0}});                                   // ATPM
    set_rxn(43, 0.0, 20.0, {{"accoa", -1.0}, {"nadh", -2.0}});                  // EX_etoh

    // Biomass Reaction (44)
    set_rxn(44, 0.0, 100.0, {
        {"g6p", -0.20}, {"f6p", -0.10}, {"r5p", -0.80}, {"e4p", -0.35},
        {"g3p", -0.15}, {"pg3", -1.50}, {"pep", -0.50}, {"pyr", -2.80},
        {"accoa", -3.70}, {"oaa", -1.80}, {"akg", -1.10},
        {"atp", -35.0}, {"nadph", -12.0}, {"nadh", 3.5}
    });

    net.biomass_rxn_idx = 44;
    net.problem.c[44] = 1.0;
    return net;
}

namespace detail {

inline bool solve_linear_system(int N, std::vector<double> A, std::vector<double> b, std::vector<double>& x) {
    x.assign(static_cast<std::size_t>(N), 0.0);
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double best = std::abs(A[static_cast<std::size_t>(col * N + col)]);
        for (int row = col + 1; row < N; ++row) {
            const double val = std::abs(A[static_cast<std::size_t>(row * N + col)]);
            if (val > best) {
                best = val;
                piv = row;
            }
        }
        if (best < 1e-14) return false;
        if (piv != col) {
            for (int j = col; j < N; ++j) {
                std::swap(A[static_cast<std::size_t>(col * N + j)],
                          A[static_cast<std::size_t>(piv * N + j)]);
            }
            std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(piv)]);
        }
        const double diag = A[static_cast<std::size_t>(col * N + col)];
        for (int row = col + 1; row < N; ++row) {
            const double factor = A[static_cast<std::size_t>(row * N + col)] / diag;
            if (factor == 0.0) continue;
            A[static_cast<std::size_t>(row * N + col)] = 0.0;
            for (int j = col + 1; j < N; ++j) {
                A[static_cast<std::size_t>(row * N + j)] -= factor * A[static_cast<std::size_t>(col * N + j)];
            }
            b[static_cast<std::size_t>(row)] -= factor * b[static_cast<std::size_t>(col)];
        }
    }
    for (int row = N - 1; row >= 0; --row) {
        double sum = b[static_cast<std::size_t>(row)];
        for (int j = row + 1; j < N; ++j) {
            sum -= A[static_cast<std::size_t>(row * N + j)] * x[static_cast<std::size_t>(j)];
        }
        x[static_cast<std::size_t>(row)] = sum / A[static_cast<std::size_t>(row * N + row)];
    }
    return true;
}

} // namespace detail

// Certified Two-Phase Simplex LP Solver for:
//   max c^T v  s.t.  S v = 0,  lb <= v <= ub
// Produces exact primal v and Strong-Duality dual certificate (y, s_lb, s_ub).
inline oracle::FBASolution solve_fba_simplex(const oracle::FBAProblem& prob) {
    const int m = prob.m;
    const int n = prob.n;
    const int M = m + n;         // total equality rows: m mass balance + n upper-bound slacks
    const int N_struct = 2 * n;  // [x_0..x_{n-1}, w_0..w_{n-1}] where x = v - lb, x + w = ub - lb
    const int N_tot = N_struct + m; // plus m artificial variables for rows 0..m-1

    std::vector<double> row_sign(static_cast<std::size_t>(m), 1.0);
    std::vector<double> rhs(static_cast<std::size_t>(M), 0.0);

    // Build original A (M x N_tot) and rhs (M)
    std::vector<double> A_orig(static_cast<std::size_t>(M * N_tot), 0.0);
    for (int i = 0; i < m; ++i) {
        double b_i = 0.0;
        for (int j = 0; j < n; ++j) {
            b_i -= prob.S[static_cast<std::size_t>(i * n + j)] * prob.lb[static_cast<std::size_t>(j)];
        }
        double sgn = (b_i < 0.0) ? -1.0 : 1.0;
        row_sign[static_cast<std::size_t>(i)] = sgn;
        rhs[static_cast<std::size_t>(i)] = sgn * b_i;
        for (int j = 0; j < n; ++j) {
            A_orig[static_cast<std::size_t>(i * N_tot + j)] =
                sgn * prob.S[static_cast<std::size_t>(i * n + j)];
        }
        A_orig[static_cast<std::size_t>(i * N_tot + N_struct + i)] = 1.0; // artificial
    }
    for (int j = 0; j < n; ++j) {
        const int row = m + j;
        rhs[static_cast<std::size_t>(row)] = std::max(0.0, prob.ub[static_cast<std::size_t>(j)] -
                                                           prob.lb[static_cast<std::size_t>(j)]);
        A_orig[static_cast<std::size_t>(row * N_tot + j)] = 1.0;     // x_j
        A_orig[static_cast<std::size_t>(row * N_tot + n + j)] = 1.0; // w_j
    }

    // Tableau: (M + 1) rows x (N_tot + 1) cols; last col is RHS, last row is reduced costs (c_j - c_B^T B^{-1} a_j)
    const int cols = N_tot + 1;
    std::vector<double> tab(static_cast<std::size_t>((M + 1) * cols), 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N_tot; ++j) {
            tab[static_cast<std::size_t>(i * cols + j)] = A_orig[static_cast<std::size_t>(i * N_tot + j)];
        }
        tab[static_cast<std::size_t>(i * cols + N_tot)] = rhs[static_cast<std::size_t>(i)];
    }

    std::vector<int> basis(static_cast<std::size_t>(M));
    for (int i = 0; i < m; ++i) basis[static_cast<std::size_t>(i)] = N_struct + i;
    for (int j = 0; j < n; ++j) basis[static_cast<std::size_t>(m + j)] = n + j;

    auto pivot = [&](int piv_row, int piv_col) {
        const double pv = tab[static_cast<std::size_t>(piv_row * cols + piv_col)];
        const double inv_pv = 1.0 / pv;
        for (int j = 0; j < cols; ++j) {
            tab[static_cast<std::size_t>(piv_row * cols + j)] *= inv_pv;
        }
        tab[static_cast<std::size_t>(piv_row * cols + piv_col)] = 1.0;
        for (int i = 0; i <= M; ++i) {
            if (i == piv_row) continue;
            const double factor = tab[static_cast<std::size_t>(i * cols + piv_col)];
            if (std::abs(factor) < 1e-18) continue;
            for (int j = 0; j < cols; ++j) {
                tab[static_cast<std::size_t>(i * cols + j)] -=
                    factor * tab[static_cast<std::size_t>(piv_row * cols + j)];
            }
            tab[static_cast<std::size_t>(i * cols + piv_col)] = 0.0;
        }
        basis[static_cast<std::size_t>(piv_row)] = piv_col;
    };

    auto run_simplex = [&](int active_cols, int max_iters) {
        const double rc_tol = 1e-10;
        const double piv_tol = 1e-11;
        int deg_streak = 0;
        for (int iter = 0; iter < max_iters; ++iter) {
            int enter = -1;
            if (deg_streak > 20) {
                // Bland's rule for strict anti-cycling under degeneracy
                for (int j = 0; j < active_cols; ++j) {
                    if (tab[static_cast<std::size_t>(M * cols + j)] > rc_tol) {
                        enter = j;
                        break;
                    }
                }
            } else {
                // Dantzig steepest-reduced-cost rule
                double best_rc = rc_tol;
                for (int j = 0; j < active_cols; ++j) {
                    const double rc = tab[static_cast<std::size_t>(M * cols + j)];
                    if (rc > best_rc) {
                        best_rc = rc;
                        enter = j;
                    }
                }
            }
            if (enter < 0) break;

            int leave = -1;
            double min_ratio = std::numeric_limits<double>::infinity();
            for (int i = 0; i < M; ++i) {
                const double aij = tab[static_cast<std::size_t>(i * cols + enter)];
                if (aij > piv_tol) {
                    const double bi = std::max(0.0, tab[static_cast<std::size_t>(i * cols + N_tot)]);
                    const double ratio = bi / aij;
                    if (ratio < min_ratio - 1e-12 ||
                        (std::abs(ratio - min_ratio) <= 1e-12 &&
                         (leave < 0 || basis[static_cast<std::size_t>(i)] < basis[static_cast<std::size_t>(leave)]))) {
                        min_ratio = ratio;
                        leave = i;
                    }
                }
            }
            if (leave < 0) break; // unbounded (should not happen with finite [lb, ub])

            if (min_ratio < 1e-12) {
                ++deg_streak;
            } else {
                deg_streak = 0;
            }
            pivot(leave, enter);
        }
    };

    // ---- Phase I: maximize -sum(artificials) ----
    std::vector<double> c_p1(static_cast<std::size_t>(N_tot), 0.0);
    for (int i = 0; i < m; ++i) c_p1[static_cast<std::size_t>(N_struct + i)] = -1.0;

    // Initialize reduced cost row: rc_j = c_j - sum_i c_{B_i} * tab[i, j]
    for (int j = 0; j < cols; ++j) {
        double sum = (j < N_tot) ? c_p1[static_cast<std::size_t>(j)] : 0.0;
        for (int i = 0; i < M; ++i) {
            sum -= c_p1[static_cast<std::size_t>(basis[static_cast<std::size_t>(i)])] *
                   tab[static_cast<std::size_t>(i * cols + j)];
        }
        tab[static_cast<std::size_t>(M * cols + j)] = sum;
    }

    run_simplex(N_tot, 5000);

    // Check Phase I feasibility
    double art_sum = 0.0;
    for (int i = 0; i < M; ++i) {
        if (basis[static_cast<std::size_t>(i)] >= N_struct) {
            art_sum += std::max(0.0, tab[static_cast<std::size_t>(i * cols + N_tot)]);
        }
    }

    oracle::FBASolution sol;
    sol.v.assign(static_cast<std::size_t>(n), 0.0);
    sol.y.assign(static_cast<std::size_t>(m), 0.0);
    sol.s_lb.assign(static_cast<std::size_t>(n), 0.0);
    sol.s_ub.assign(static_cast<std::size_t>(n), 0.0);
    if (art_sum > 1e-7) {
        sol.feasible = false;
        return sol;
    }

    // Pivot out any degenerate artificial variables still in the basis if possible
    for (int i = 0; i < M; ++i) {
        if (basis[static_cast<std::size_t>(i)] >= N_struct) {
            int enter = -1;
            double best = 1e-9;
            for (int j = 0; j < N_struct; ++j) {
                const double val = std::abs(tab[static_cast<std::size_t>(i * cols + j)]);
                if (val > best) {
                    best = val;
                    enter = j;
                }
            }
            if (enter >= 0) {
                pivot(i, enter);
            }
        }
    }

    // ---- Phase II: maximize c^T x ----
    std::vector<double> c_p2(static_cast<std::size_t>(N_tot), 0.0);
    for (int j = 0; j < n; ++j) c_p2[static_cast<std::size_t>(j)] = prob.c[static_cast<std::size_t>(j)];

    for (int j = 0; j < cols; ++j) {
        double sum = (j < N_tot) ? c_p2[static_cast<std::size_t>(j)] : 0.0;
        for (int i = 0; i < M; ++i) {
            sum -= c_p2[static_cast<std::size_t>(basis[static_cast<std::size_t>(i)])] *
                   tab[static_cast<std::size_t>(i * cols + j)];
        }
        tab[static_cast<std::size_t>(M * cols + j)] = sum;
    }

    run_simplex(N_struct, 5000);

    // ---- Exact Primal & Dual Recovery from Optimal Basis B ----
    std::vector<double> B_mat(static_cast<std::size_t>(M * M), 0.0);
    std::vector<double> BT_mat(static_cast<std::size_t>(M * M), 0.0);
    std::vector<double> c_B(static_cast<std::size_t>(M), 0.0);
    for (int k = 0; k < M; ++k) {
        const int col_idx = basis[static_cast<std::size_t>(k)];
        c_B[static_cast<std::size_t>(k)] = c_p2[static_cast<std::size_t>(col_idx)];
        for (int i = 0; i < M; ++i) {
            const double a_ik = A_orig[static_cast<std::size_t>(i * N_tot + col_idx)];
            B_mat[static_cast<std::size_t>(i * M + k)] = a_ik;
            BT_mat[static_cast<std::size_t>(k * M + i)] = a_ik;
        }
    }

    std::vector<double> z_B, pi;
    const bool ok_primal = detail::solve_linear_system(M, B_mat, rhs, z_B);
    const bool ok_dual = detail::solve_linear_system(M, BT_mat, c_B, pi);

    std::vector<double> x(static_cast<std::size_t>(n), 0.0);
    if (ok_primal) {
        for (int k = 0; k < M; ++k) {
            const int col_idx = basis[static_cast<std::size_t>(k)];
            if (col_idx < n) {
                x[static_cast<std::size_t>(col_idx)] = z_B[static_cast<std::size_t>(k)];
            }
        }
    } else {
        for (int k = 0; k < M; ++k) {
            const int col_idx = basis[static_cast<std::size_t>(k)];
            if (col_idx < n) {
                x[static_cast<std::size_t>(col_idx)] = tab[static_cast<std::size_t>(k * cols + N_tot)];
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        sol.v[static_cast<std::size_t>(j)] = prob.lb[static_cast<std::size_t>(j)] + x[static_cast<std::size_t>(j)];
    }

    if (ok_dual) {
        for (int i = 0; i < m; ++i) {
            sol.y[static_cast<std::size_t>(i)] =
                row_sign[static_cast<std::size_t>(i)] * pi[static_cast<std::size_t>(i)];
        }
        for (int j = 0; j < n; ++j) {
            double su = pi[static_cast<std::size_t>(m + j)];
            if (su < 0.0 && su > -1e-11) su = 0.0;
            sol.s_ub[static_cast<std::size_t>(j)] = su;

            double sty = 0.0;
            for (int i = 0; i < m; ++i) {
                sty += prob.S[static_cast<std::size_t>(i * n + j)] * sol.y[static_cast<std::size_t>(i)];
            }
            double sl = sty + su - prob.c[static_cast<std::size_t>(j)];
            if (sl < 0.0 && sl > -1e-11) sl = 0.0;
            sol.s_lb[static_cast<std::size_t>(j)] = sl;
        }
    }

    double p_obj = 0.0;
    double d_obj = 0.0;
    for (int j = 0; j < n; ++j) {
        const std::size_t jj = static_cast<std::size_t>(j);
        p_obj += prob.c[jj] * sol.v[jj];
        d_obj += sol.s_ub[jj] * prob.ub[jj] - sol.s_lb[jj] * prob.lb[jj];
    }
    sol.primal_obj = p_obj;
    sol.dual_obj = d_obj;
    sol.feasible = true;
    return sol;
}

struct KnockoutEntry {
    int rxn_idx = -1;
    std::string rxn_name;
    double growth_rate = 0.0;
    double rel_growth = 0.0;
    bool essential = false;
    bool oracle_pass = false;
    double duality_gap = 0.0;
};

struct KnockoutScreenResult {
    double wildtype_growth = 0.0;
    bool wildtype_oracle_pass = false;
    double wildtype_duality_gap = 0.0;
    int total_reactions = 0;
    int essential_count = 0;
    int non_essential_count = 0;
    int oracle_pass_count = 0;
    std::vector<KnockoutEntry> entries;
};

inline KnockoutScreenResult run_knockout_screen_omp(
    const MetabolicNetwork& net,
    double essential_threshold = 0.10
) {
    KnockoutScreenResult out;
    const auto wt_sol = solve_fba_simplex(net.problem);
    const auto wt_ver = oracle::verify_fba(net.problem, wt_sol);
    out.wildtype_growth = wt_sol.primal_obj;
    out.wildtype_oracle_pass = wt_ver.pass;
    out.wildtype_duality_gap = wt_ver.duality_gap;

    const int n = net.problem.n;
    out.total_reactions = n;
    out.entries.resize(static_cast<std::size_t>(n));

    #pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < n; ++j) {
        oracle::FBAProblem ko_prob = net.problem;
        ko_prob.lb[static_cast<std::size_t>(j)] = 0.0;
        ko_prob.ub[static_cast<std::size_t>(j)] = 0.0;

        const auto ko_sol = solve_fba_simplex(ko_prob);
        const auto ko_ver = oracle::verify_fba(ko_prob, ko_sol);

        KnockoutEntry e;
        e.rxn_idx = j;
        e.rxn_name = net.reaction_names[static_cast<std::size_t>(j)];
        e.growth_rate = ko_sol.primal_obj;
        e.rel_growth = (out.wildtype_growth > 1e-12) ? (ko_sol.primal_obj / out.wildtype_growth) : 0.0;
        e.essential = (e.rel_growth < essential_threshold);
        e.oracle_pass = ko_ver.pass;
        e.duality_gap = ko_ver.duality_gap;
        out.entries[static_cast<std::size_t>(j)] = std::move(e);
    }

    for (const auto& e : out.entries) {
        if (e.essential) ++out.essential_count;
        else ++out.non_essential_count;
        if (e.oracle_pass) ++out.oracle_pass_count;
    }
    return out;
}

} // namespace northstar::bio::solvers
