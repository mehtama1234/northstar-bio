#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace northstar::bio::oracle {

// ============================================================================
// 1. Whole-Cell Metabolic Flux Balance Analysis (FBA) Strong-Duality Oracle
// ============================================================================

struct FBAProblem {
    int m = 0; // number of metabolites
    int n = 0; // number of reactions
    std::vector<double> S;  // m x n row-major stoichiometric matrix
    std::vector<double> lb; // size n
    std::vector<double> ub; // size n
    std::vector<double> c;  // size n (maximize c^T v)
};

struct FBASolution {
    std::vector<double> v;    // primal fluxes, size n
    std::vector<double> y;    // dual multipliers for S v = 0, size m
    std::vector<double> s_lb; // dual multipliers for v >= lb (>= 0), size n
    std::vector<double> s_ub; // dual multipliers for v <= ub (>= 0), size n
    double primal_obj = 0.0;
    double dual_obj = 0.0;
    bool feasible = false;
};

struct FBAVerifyResult {
    bool pass = false;
    bool finite_ok = false;
    bool mass_balance_ok = false;
    bool bounds_ok = false;
    bool dual_sign_ok = false;
    bool dual_stationarity_ok = false;
    bool strong_duality_ok = false;
    double max_mass_residual = 0.0;
    double max_bound_violation = 0.0;
    double max_dual_stationarity = 0.0;
    double min_dual_slack = 0.0;
    double primal_obj = 0.0;
    double dual_obj = 0.0;
    double duality_gap = 0.0;
    std::string reason;
};

inline FBAVerifyResult verify_fba(const FBAProblem& prob, const FBASolution& sol) {
    FBAVerifyResult res{};
    if (prob.m <= 0 || prob.n <= 0 ||
        static_cast<int>(prob.S.size()) != prob.m * prob.n ||
        static_cast<int>(prob.lb.size()) != prob.n ||
        static_cast<int>(prob.ub.size()) != prob.n ||
        static_cast<int>(prob.c.size()) != prob.n) {
        res.reason = "invalid FBA problem dimensions";
        return res;
    }
    if (static_cast<int>(sol.v.size()) != prob.n ||
        static_cast<int>(sol.y.size()) != prob.m ||
        static_cast<int>(sol.s_lb.size()) != prob.n ||
        static_cast<int>(sol.s_ub.size()) != prob.n) {
        res.reason = "invalid FBA solution dimensions";
        return res;
    }

    auto all_finite = [](const std::vector<double>& vec) {
        for (double x : vec) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };

    res.finite_ok = all_finite(prob.S) && all_finite(prob.lb) &&
                    all_finite(prob.ub) && all_finite(prob.c) &&
                    all_finite(sol.v) && all_finite(sol.y) &&
                    all_finite(sol.s_lb) && all_finite(sol.s_ub);
    if (!res.finite_ok) {
        res.reason = "non-finite values in FBA problem or solution";
        return res;
    }

    // 1. Steady-state mass balance: ||S * v||_inf < 1e-10
    double max_mass = 0.0;
    for (int i = 0; i < prob.m; ++i) {
        double sum = 0.0;
        const std::size_t row_off = static_cast<std::size_t>(i) * static_cast<std::size_t>(prob.n);
        for (int j = 0; j < prob.n; ++j) {
            sum += prob.S[row_off + static_cast<std::size_t>(j)] * sol.v[static_cast<std::size_t>(j)];
        }
        max_mass = std::max(max_mass, std::abs(sum));
    }
    res.max_mass_residual = max_mass;
    res.mass_balance_ok = (max_mass < 1e-10);

    // 2. Flux capacity bounds: lb - 1e-10 <= v <= ub + 1e-10
    double max_bviol = 0.0;
    for (int j = 0; j < prob.n; ++j) {
        const std::size_t jj = static_cast<std::size_t>(j);
        if (prob.lb[jj] > prob.ub[jj] + 1e-12) {
            res.reason = "inconsistent flux bounds lb > ub";
            return res;
        }
        const double v_lo = prob.lb[jj] - sol.v[jj];
        const double v_hi = sol.v[jj] - prob.ub[jj];
        if (v_lo > max_bviol) max_bviol = v_lo;
        if (v_hi > max_bviol) max_bviol = v_hi;
    }
    res.max_bound_violation = max_bviol;
    res.bounds_ok = (max_bviol <= 1e-10);

    // 3. Dual feasibility & Strong Duality:
    // Primal: max c^T v  s.t. S v = 0, v >= lb, v <= ub
    // Dual:   min s_ub^T ub - s_lb^T lb  s.t. S^T y - s_lb + s_ub = c, s_lb >= 0, s_ub >= 0
    double min_slack = 0.0;
    double max_stat = 0.0;
    double primal_obj = 0.0;
    double dual_obj = 0.0;
    for (int j = 0; j < prob.n; ++j) {
        const std::size_t jj = static_cast<std::size_t>(j);
        min_slack = std::min(min_slack, sol.s_lb[jj]);
        min_slack = std::min(min_slack, sol.s_ub[jj]);

        double sty = 0.0;
        for (int i = 0; i < prob.m; ++i) {
            sty += prob.S[static_cast<std::size_t>(i) * static_cast<std::size_t>(prob.n) + jj] *
                   sol.y[static_cast<std::size_t>(i)];
        }
        const double stat_res = std::abs(sty - sol.s_lb[jj] + sol.s_ub[jj] - prob.c[jj]);
        max_stat = std::max(max_stat, stat_res);

        primal_obj += prob.c[jj] * sol.v[jj];
        dual_obj += sol.s_ub[jj] * prob.ub[jj] - sol.s_lb[jj] * prob.lb[jj];
    }

    res.min_dual_slack = min_slack;
    res.max_dual_stationarity = max_stat;
    res.primal_obj = primal_obj;
    res.dual_obj = dual_obj;
    res.duality_gap = std::abs(primal_obj - dual_obj);

    res.dual_sign_ok = (min_slack >= -1e-10);
    res.dual_stationarity_ok = (max_stat < 1e-9);
    res.strong_duality_ok = res.dual_sign_ok && res.dual_stationarity_ok && (res.duality_gap < 1e-8);

    res.pass = res.finite_ok && res.mass_balance_ok && res.bounds_ok && res.strong_duality_ok;
    if (!res.mass_balance_ok) {
        res.reason = "steady-state mass balance violated (||S*v||_inf >= 1e-10)";
    } else if (!res.bounds_ok) {
        res.reason = "flux capacity bounds violated";
    } else if (!res.dual_sign_ok) {
        res.reason = "dual multiplier sign violation (s_lb or s_ub < 0)";
    } else if (!res.dual_stationarity_ok) {
        res.reason = "dual stationarity violated (||S^T y - s_lb + s_ub - c||_inf >= 1e-9)";
    } else if (!res.strong_duality_ok) {
        res.reason = "strong duality gap exceeded 1e-8";
    } else {
        res.reason = "PASS";
    }
    return res;
}

// ============================================================================
// 2. 2-Compartment Nonlinear PK/PD Drug Dosing ODE Oracle
// ============================================================================

struct PKPDParams {
    double ka = 1.2;       // 1/h oral absorption rate (0 => IV bolus)
    double F_bio = 0.85;   // oral bioavailability
    double V1 = 12.0;      // L central compartment volume
    double V2 = 24.0;      // L peripheral compartment volume
    double Q = 2.5;        // L/h inter-compartmental clearance
    double CL_lin = 0.4;   // L/h linear clearance
    double Vmax = 18.0;    // mg/h Michaelis-Menten max elimination rate
    double Km = 8.0;       // mg/L Michaelis-Menten half-saturation
    double C_eff = 2.0;    // mg/L minimum therapeutic concentration
    double C_toxic = 8.0;  // mg/L maximum safe concentration
    double EC50 = 3.0;     // mg/L PD half-maximal concentration
    double hill_n = 1.5;   // Hill coefficient
};

struct PKPDState {
    double Ag = 0.0; // gut amount (mg)
    double C1 = 0.0; // central plasma concentration (mg/L)
    double C2 = 0.0; // peripheral tissue concentration (mg/L)
};

struct PKPDRegimen {
    double dose_mg = 50.0;
    double interval_h = 8.0;
    int n_doses = 12;
};

struct PKPDTrace {
    std::vector<double> t;
    std::vector<double> c1;
    std::vector<double> c2;
    std::vector<double> effect;
};

struct PKPDVerifyResult {
    bool pass = false;
    bool toxicity_ok = false;
    bool efficacy_ok = false;
    bool titw_ok = false;
    double c_max = 0.0;
    double trough_c_min = 0.0;
    double titw_total = 0.0;
    double titw_ss = 0.0;
    double mean_pd_effect = 0.0;
    std::string reason;
};

inline PKPDState pkpd_rhs(const PKPDState& s, const PKPDParams& p) {
    const double c1_pos = std::max(s.C1, 0.0);
    const double mm_elim = (p.Vmax * c1_pos) / (p.V1 * (p.Km + c1_pos));
    PKPDState ds{};
    ds.Ag = -p.ka * s.Ag;
    ds.C1 = (p.F_bio * p.ka * s.Ag) / p.V1
          - (p.Q / p.V1) * (s.C1 - s.C2)
          - (p.CL_lin / p.V1) * s.C1
          - mm_elim;
    ds.C2 = (p.Q / p.V2) * (s.C1 - s.C2);
    return ds;
}

inline PKPDState pkpd_rk4_step(const PKPDState& s, const PKPDParams& p, double dt) {
    const PKPDState k1 = pkpd_rhs(s, p);
    const PKPDState s2{s.Ag + 0.5 * dt * k1.Ag, s.C1 + 0.5 * dt * k1.C1, s.C2 + 0.5 * dt * k1.C2};
    const PKPDState k2 = pkpd_rhs(s2, p);
    const PKPDState s3{s.Ag + 0.5 * dt * k2.Ag, s.C1 + 0.5 * dt * k2.C1, s.C2 + 0.5 * dt * k2.C2};
    const PKPDState k3 = pkpd_rhs(s3, p);
    const PKPDState s4{s.Ag + dt * k3.Ag, s.C1 + dt * k3.C1, s.C2 + dt * k3.C2};
    const PKPDState k4 = pkpd_rhs(s4, p);
    return PKPDState{
        s.Ag + (dt / 6.0) * (k1.Ag + 2.0 * k2.Ag + 2.0 * k3.Ag + k4.Ag),
        s.C1 + (dt / 6.0) * (k1.C1 + 2.0 * k2.C1 + 2.0 * k3.C1 + k4.C1),
        s.C2 + (dt / 6.0) * (k1.C2 + 2.0 * k2.C2 + 2.0 * k3.C2 + k4.C2)
    };
}

inline double pkpd_hill_effect(double c1, const PKPDParams& p) {
    if (c1 <= 0.0) return 0.0;
    const double cn = std::pow(c1, p.hill_n);
    const double en = std::pow(p.EC50, p.hill_n);
    return cn / (en + cn);
}

inline PKPDVerifyResult verify_pkpd_regimen(
    const PKPDParams& p,
    const PKPDRegimen& reg,
    double min_titw = 0.0,
    double max_dt = 0.005,
    PKPDTrace* out_trace = nullptr,
    int trace_stride = 20
) {
    PKPDVerifyResult res{};
    if (reg.dose_mg <= 0.0 || reg.interval_h <= 0.0 || reg.n_doses <= 0 ||
        p.V1 <= 0.0 || p.V2 <= 0.0 || p.Km <= 0.0 || p.C_toxic <= p.C_eff) {
        res.reason = "invalid PK/PD parameters or regimen";
        return res;
    }

    const int steps_per_interval = std::max(10, static_cast<int>(std::ceil(reg.interval_h / max_dt)));
    const double dt = reg.interval_h / static_cast<double>(steps_per_interval);
    const int ss_start_dose = std::max(1, reg.n_doses - 3);

    PKPDState s{0.0, 0.0, 0.0};
    double c_max = 0.0;
    double trough_min = std::numeric_limits<double>::infinity();
    int in_window_total = 0;
    int total_steps = 0;
    int in_window_ss = 0;
    int ss_steps = 0;
    double sum_effect = 0.0;

    if (out_trace) {
        out_trace->t.clear();
        out_trace->c1.clear();
        out_trace->c2.clear();
        out_trace->effect.clear();
    }

    double t = 0.0;
    int global_step = 0;
    for (int d = 0; d < reg.n_doses; ++d) {
        if (p.ka > 0.0) {
            s.Ag += reg.dose_mg;
        } else {
            s.C1 += reg.dose_mg / p.V1;
        }
        c_max = std::max(c_max, s.C1);

        for (int k = 0; k < steps_per_interval; ++k) {
            if (out_trace && (global_step % trace_stride == 0)) {
                out_trace->t.push_back(t);
                out_trace->c1.push_back(s.C1);
                out_trace->c2.push_back(s.C2);
                out_trace->effect.push_back(pkpd_hill_effect(s.C1, p));
            }

            s = pkpd_rk4_step(s, p, dt);
            t += dt;
            ++global_step;

            if (!std::isfinite(s.Ag) || !std::isfinite(s.C1) || !std::isfinite(s.C2)) {
                res.reason = "non-finite PK/PD state during RK4 integration";
                return res;
            }

            c_max = std::max(c_max, s.C1);
            const bool in_win = (s.C1 >= p.C_eff && s.C1 <= p.C_toxic);
            ++total_steps;
            if (in_win) ++in_window_total;
            if (d >= ss_start_dose) {
                ++ss_steps;
                if (in_win) ++in_window_ss;
            }
            sum_effect += pkpd_hill_effect(s.C1, p);
        }

        if (d >= ss_start_dose) {
            trough_min = std::min(trough_min, s.C1);
        }
    }

    if (out_trace) {
        out_trace->t.push_back(t);
        out_trace->c1.push_back(s.C1);
        out_trace->c2.push_back(s.C2);
        out_trace->effect.push_back(pkpd_hill_effect(s.C1, p));
    }

    if (!std::isfinite(trough_min)) {
        trough_min = s.C1;
    }

    res.c_max = c_max;
    res.trough_c_min = trough_min;
    res.titw_total = static_cast<double>(in_window_total) / static_cast<double>(total_steps);
    res.titw_ss = (ss_steps > 0) ? (static_cast<double>(in_window_ss) / static_cast<double>(ss_steps)) : res.titw_total;
    res.mean_pd_effect = sum_effect / static_cast<double>(total_steps);

    res.toxicity_ok = (res.c_max <= p.C_toxic);
    res.efficacy_ok = (res.trough_c_min >= p.C_eff);
    res.titw_ok = (res.titw_total >= min_titw);
    res.pass = res.toxicity_ok && res.efficacy_ok && res.titw_ok;

    if (!res.toxicity_ok) {
        res.reason = "toxicity violation (C_max > C_toxic)";
    } else if (!res.efficacy_ok) {
        res.reason = "sub-therapeutic trough (C_min < C_eff)";
    } else if (!res.titw_ok) {
        res.reason = "time-in-therapeutic-window below required threshold";
    } else {
        res.reason = "PASS";
    }
    return res;
}

struct RK4ConvergenceResult {
    bool pass = false;
    double err_coarse = 0.0;
    double err_mid = 0.0;
    double err_fine = 0.0;
    double order_1 = 0.0;
    double order_2 = 0.0;
    double measured_order = 0.0;
};

inline RK4ConvergenceResult verify_rk4_convergence(
    const PKPDParams& p,
    double dose_mg = 60.0,
    double T = 8.0,
    int n_coarse = 32
) {
    auto integrate = [&](int steps) -> PKPDState {
        PKPDState s{p.ka > 0.0 ? dose_mg : 0.0, p.ka > 0.0 ? 0.0 : dose_mg / p.V1, 0.0};
        const double dt = T / static_cast<double>(steps);
        for (int i = 0; i < steps; ++i) {
            s = pkpd_rk4_step(s, p, dt);
        }
        return s;
    };

    const PKPDState s_ref = integrate(n_coarse * 16);
    const PKPDState s_1 = integrate(n_coarse);
    const PKPDState s_2 = integrate(n_coarse * 2);
    const PKPDState s_4 = integrate(n_coarse * 4);

    auto norm_diff = [](const PKPDState& a, const PKPDState& b) {
        const double d0 = a.Ag - b.Ag;
        const double d1 = a.C1 - b.C1;
        const double d2 = a.C2 - b.C2;
        return std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    };

    RK4ConvergenceResult r{};
    r.err_coarse = norm_diff(s_1, s_ref);
    r.err_mid = norm_diff(s_2, s_ref);
    r.err_fine = norm_diff(s_4, s_ref);
    if (r.err_mid > 0.0 && r.err_fine > 0.0) {
        r.order_1 = std::log2(r.err_coarse / r.err_mid);
        r.order_2 = std::log2(r.err_mid / r.err_fine);
        r.measured_order = 0.5 * (r.order_1 + r.order_2);
        r.pass = (r.order_1 >= 3.8 && r.order_2 >= 3.8);
    }
    return r;
}

// ============================================================================
// 3. 3D Coarse-Grained AB Protein Folding Energy & Force Oracle
// ============================================================================

struct ProteinParams {
    double k_bond = 200.0;      // harmonic peptide bond stiffness
    double b0 = 1.0;            // equilibrium peptide bond length
    double k_angle = 4.0;       // cosine bending stiffness
    double cos_theta0 = -0.5;   // 120 deg equilibrium backbone angle
    double max_bond_dev = 0.15; // peptide bond integrity tolerance
    double min_clash_dist = 0.75; // minimum non-bonded distance (zero steric clash)
};

inline double ab_lj_coeff(uint8_t t_i, uint8_t t_j) {
    // 1 = Hydrophobic (A), 0 = Polar (B)
    if (t_i == 1 && t_j == 1) return 1.0;  // A-A strong hydrophobic attraction
    if (t_i == 0 && t_j == 0) return 0.5;  // B-B weak polar attraction
    return -0.5;                           // A-B hydrophobic-polar repulsion
}

inline void compute_protein_energy_forces_oracle(
    int L,
    const uint8_t* seq,
    const double* R, // length 3*L: [x0,y0,z0, x1,y1,z1, ...]
    const ProteinParams& p,
    double& out_energy,
    std::vector<double>* out_forces // optional, length 3*L
) {
    double U = 0.0;
    if (out_forces) {
        out_forces->assign(static_cast<std::size_t>(3 * L), 0.0);
    }

    // 1. Harmonic peptide bonds: U = 0.5 * k_b * (r - b0)^2
    for (int i = 0; i < L - 1; ++i) {
        const std::size_t i3 = static_cast<std::size_t>(3 * i);
        const std::size_t j3 = static_cast<std::size_t>(3 * (i + 1));
        const double dx = R[j3 + 0] - R[i3 + 0];
        const double dy = R[j3 + 1] - R[i3 + 1];
        const double dz = R[j3 + 2] - R[i3 + 2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double diff = r - p.b0;
        U += 0.5 * p.k_bond * diff * diff;
        if (out_forces && r > 1e-15) {
            // dU/dR_j = k_b * (r - b0) * (R_j - R_i) / r => F_i = +coef * d, F_j = -coef * d
            const double coef = (p.k_bond * diff) / r;
            (*out_forces)[i3 + 0] += coef * dx;
            (*out_forces)[i3 + 1] += coef * dy;
            (*out_forces)[i3 + 2] += coef * dz;
            (*out_forces)[j3 + 0] -= coef * dx;
            (*out_forces)[j3 + 1] -= coef * dy;
            (*out_forces)[j3 + 2] -= coef * dz;
        }
    }

    // 2. Angular bending: U = 0.5 * k_angle * (cos(theta) - cos_theta0)^2
    // a = R_i - R_{i+1}, b = R_{i+2} - R_{i+1}, cos_theta = (a . b) / (|a| |b|)
    for (int i = 0; i < L - 2; ++i) {
        const std::size_t i0 = static_cast<std::size_t>(3 * i);
        const std::size_t i1 = static_cast<std::size_t>(3 * (i + 1));
        const std::size_t i2 = static_cast<std::size_t>(3 * (i + 2));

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
            const double dot = ax * bx + ay * by + az * bz;
            const double cos_t = dot * inv_ra * inv_rb;
            const double diff = cos_t - p.cos_theta0;
            U += 0.5 * p.k_angle * diff * diff;

            if (out_forces) {
                const double dU_dcos = p.k_angle * diff;
                const double inv_rarb = inv_ra * inv_rb;
                const double inv_ra2 = 1.0 / ra2;
                const double inv_rb2 = 1.0 / rb2;

                // d(cos_t)/da = b/(|a||b|) - cos_t * a/|a|^2
                const double g0x = dU_dcos * (bx * inv_rarb - cos_t * ax * inv_ra2);
                const double g0y = dU_dcos * (by * inv_rarb - cos_t * ay * inv_ra2);
                const double g0z = dU_dcos * (bz * inv_rarb - cos_t * az * inv_ra2);

                // d(cos_t)/db = a/(|a||b|) - cos_t * b/|b|^2
                const double g2x = dU_dcos * (ax * inv_rarb - cos_t * bx * inv_rb2);
                const double g2y = dU_dcos * (ay * inv_rarb - cos_t * by * inv_rb2);
                const double g2z = dU_dcos * (az * inv_rarb - cos_t * bz * inv_rb2);

                // F = -grad U
                (*out_forces)[i0 + 0] -= g0x;
                (*out_forces)[i0 + 1] -= g0y;
                (*out_forces)[i0 + 2] -= g0z;

                (*out_forces)[i2 + 0] -= g2x;
                (*out_forces)[i2 + 1] -= g2y;
                (*out_forces)[i2 + 2] -= g2z;

                (*out_forces)[i1 + 0] += (g0x + g2x);
                (*out_forces)[i1 + 1] += (g0y + g2y);
                (*out_forces)[i1 + 2] += (g0z + g2z);
            }
        }
    }

    // 3. Sequence-dependent Lennard-Jones 12-6 for non-bonded pairs j >= i + 2
    for (int i = 0; i < L - 2; ++i) {
        const std::size_t i3 = static_cast<std::size_t>(3 * i);
        const double xi = R[i3 + 0];
        const double yi = R[i3 + 1];
        const double zi = R[i3 + 2];
        const uint8_t ti = seq[i];

        for (int j = i + 2; j < L; ++j) {
            const std::size_t j3 = static_cast<std::size_t>(3 * j);
            const double dx = R[j3 + 0] - xi;
            const double dy = R[j3 + 1] - yi;
            const double dz = R[j3 + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv2 = 1.0 / r2;
            const double inv6 = inv2 * inv2 * inv2;
            const double inv12 = inv6 * inv6;
            const double cij = ab_lj_coeff(ti, seq[j]);

            U += 4.0 * (inv12 - cij * inv6);
            if (out_forces) {
                const double fcoef = -24.0 * inv2 * (2.0 * inv12 - cij * inv6);
                const double fx = fcoef * dx;
                const double fy = fcoef * dy;
                const double fz = fcoef * dz;
                (*out_forces)[i3 + 0] += fx;
                (*out_forces)[i3 + 1] += fy;
                (*out_forces)[i3 + 2] += fz;
                (*out_forces)[j3 + 0] -= fx;
                (*out_forces)[j3 + 1] -= fy;
                (*out_forces)[j3 + 2] -= fz;
            }
        }
    }

    out_energy = U;
}

inline double compute_radius_of_gyration(int L, const double* R) {
    if (L <= 0) return 0.0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int i = 0; i < L; ++i) {
        cx += R[3 * i + 0];
        cy += R[3 * i + 1];
        cz += R[3 * i + 2];
    }
    const double invL = 1.0 / static_cast<double>(L);
    cx *= invL;
    cy *= invL;
    cz *= invL;
    double sum2 = 0.0;
    for (int i = 0; i < L; ++i) {
        const double dx = R[3 * i + 0] - cx;
        const double dy = R[3 * i + 1] - cy;
        const double dz = R[3 * i + 2] - cz;
        sum2 += dx * dx + dy * dy + dz * dz;
    }
    return std::sqrt(sum2 * invL);
}

struct ProteinVerifyResult {
    bool pass = false;
    bool finite_ok = false;
    bool bond_integrity_ok = false;
    bool clash_free_ok = false;
    bool energy_match_ok = false;
    bool force_match_ok = false;
    bool fd_gradient_ok = false;
    double oracle_energy = 0.0;
    double rel_energy_err = 0.0;
    double max_force_err = 0.0;
    double max_fd_err = 0.0;
    double max_bond_dev = 0.0;
    double min_nonbonded_dist = 0.0;
    double radius_of_gyration = 0.0;
    std::string reason;
};

inline ProteinVerifyResult verify_protein_folding(
    int L,
    const uint8_t* seq,
    const double* R,
    double solver_energy,
    const double* solver_forces, // length 3*L
    const ProteinParams& p = ProteinParams{}
) {
    ProteinVerifyResult res{};
    if (L < 4 || !seq || !R || !solver_forces) {
        res.reason = "invalid protein inputs";
        return res;
    }

    res.finite_ok = std::isfinite(solver_energy);
    for (int k = 0; k < 3 * L; ++k) {
        if (!std::isfinite(R[k]) || !std::isfinite(solver_forces[k])) {
            res.finite_ok = false;
            break;
        }
    }
    if (!res.finite_ok) {
        res.reason = "non-finite coordinates, energy, or forces";
        return res;
    }

    // 1. Peptide bond integrity
    double max_bdev = 0.0;
    for (int i = 0; i < L - 1; ++i) {
        const double dx = R[3 * (i + 1) + 0] - R[3 * i + 0];
        const double dy = R[3 * (i + 1) + 1] - R[3 * i + 1];
        const double dz = R[3 * (i + 1) + 2] - R[3 * i + 2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        max_bdev = std::max(max_bdev, std::abs(r - p.b0));
    }
    res.max_bond_dev = max_bdev;
    res.bond_integrity_ok = (max_bdev <= p.max_bond_dev);

    // 2. Zero steric clash
    double min_nb = std::numeric_limits<double>::infinity();
    for (int i = 0; i < L - 2; ++i) {
        for (int j = i + 2; j < L; ++j) {
            const double dx = R[3 * j + 0] - R[3 * i + 0];
            const double dy = R[3 * j + 1] - R[3 * i + 1];
            const double dz = R[3 * j + 2] - R[3 * i + 2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            min_nb = std::min(min_nb, r);
        }
    }
    res.min_nonbonded_dist = min_nb;
    res.clash_free_ok = (min_nb >= p.min_clash_dist);

    // 3. Exact FP64 brute-force energy & analytical force
    double U_oracle = 0.0;
    std::vector<double> F_oracle;
    compute_protein_energy_forces_oracle(L, seq, R, p, U_oracle, &F_oracle);
    res.oracle_energy = U_oracle;

    res.rel_energy_err = std::abs(solver_energy - U_oracle) / std::max(1.0, std::abs(U_oracle));
    res.energy_match_ok = (res.rel_energy_err < 1e-12);

    double max_ferr = 0.0;
    for (int k = 0; k < 3 * L; ++k) {
        max_ferr = std::max(max_ferr, std::abs(solver_forces[k] - F_oracle[static_cast<std::size_t>(k)]));
    }
    res.max_force_err = max_ferr;
    res.force_match_ok = (max_ferr < 1e-11);

    // 4. Central finite-difference gradient check on solver forces against oracle energy
    std::vector<double> R_pert(R, R + 3 * L);
    const double h = 1e-6;
    double max_fd = 0.0;
    for (int k = 0; k < 3 * L; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        const double orig = R_pert[kk];
        R_pert[kk] = orig + h;
        double U_plus = 0.0;
        compute_protein_energy_forces_oracle(L, seq, R_pert.data(), p, U_plus, nullptr);
        R_pert[kk] = orig - h;
        double U_minus = 0.0;
        compute_protein_energy_forces_oracle(L, seq, R_pert.data(), p, U_minus, nullptr);
        R_pert[kk] = orig;

        const double f_fd = -(U_plus - U_minus) / (2.0 * h);
        const double rel_fd = std::abs(solver_forces[k] - f_fd) / std::max(1.0, std::abs(f_fd));
        max_fd = std::max(max_fd, rel_fd);
    }
    res.max_fd_err = max_fd;
    res.fd_gradient_ok = (max_fd < 1e-6);

    res.radius_of_gyration = compute_radius_of_gyration(L, R);
    res.pass = res.finite_ok && res.bond_integrity_ok && res.clash_free_ok &&
               res.energy_match_ok && res.force_match_ok && res.fd_gradient_ok;

    if (!res.bond_integrity_ok) {
        res.reason = "peptide bond integrity violated";
    } else if (!res.clash_free_ok) {
        res.reason = "steric clash detected (non-bonded distance < 0.75)";
    } else if (!res.energy_match_ok) {
        res.reason = "solver energy mismatch vs frozen oracle (>= 1e-12)";
    } else if (!res.force_match_ok) {
        res.reason = "solver force mismatch vs frozen oracle (>= 1e-11)";
    } else if (!res.fd_gradient_ok) {
        res.reason = "central finite-difference gradient check failed (>= 1e-6)";
    } else {
        res.reason = "PASS";
    }
    return res;
}

} // namespace northstar::bio::oracle
