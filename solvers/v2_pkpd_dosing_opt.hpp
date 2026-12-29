#pragma once

#include "oracle/bio_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace northstar::bio::solvers {

struct PKPDOptResult {
    oracle::PKPDRegimen optimal_regimen{};
    double nominal_c_max = 0.0;
    double nominal_trough_c_min = 0.0;
    double nominal_titw = 0.0;
    double nominal_titw_ss = 0.0;
    double nominal_mean_pd_effect = 0.0;
    bool nominal_oracle_pass = false;

    int population_size = 0;
    int population_toxicity_violations = 0;
    int population_efficacy_pass_count = 0;
    double population_mean_titw = 0.0;
    double population_min_titw = 0.0;
    double population_max_c_max = 0.0;

    double rk4_measured_order = 0.0;
    bool rk4_convergence_pass = false;

    oracle::PKPDTrace nominal_trace;
};

inline std::vector<oracle::PKPDParams> generate_virtual_population(
    const oracle::PKPDParams& base,
    int n_patients = 100,
    uint64_t seed = 20260420ULL
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> z(0.0, 1.0);
    auto clamp_mult = [&](double cv) {
        const double m = std::exp(cv * z(rng));
        return std::clamp(m, 0.85, 1.15);
    };

    std::vector<oracle::PKPDParams> pop;
    pop.reserve(static_cast<std::size_t>(n_patients));
    for (int i = 0; i < n_patients; ++i) {
        oracle::PKPDParams p = base;
        if (i > 0) { // patient 0 is nominal reference
            p.V1 *= clamp_mult(0.06);
            p.V2 *= clamp_mult(0.06);
            p.Vmax *= clamp_mult(0.06);
            p.CL_lin *= clamp_mult(0.06);
            p.ka *= clamp_mult(0.08);
            p.F_bio = std::clamp(base.F_bio * clamp_mult(0.04), 0.5, 0.99);
        }
        pop.push_back(p);
    }
    return pop;
}

inline PKPDOptResult optimize_pkpd_regimen_omp(
    const oracle::PKPDParams& nominal = oracle::PKPDParams{},
    int n_patients = 100,
    int n_doses = 18
) {
    const auto pop = generate_virtual_population(nominal, n_patients);

    // Candidate grid: intervals in {4.0, 6.0, 8.0, 12.0} h, doses from 20 to 160 mg
    struct Candidate {
        double dose = 0.0;
        double interval = 0.0;
        double score = -1.0;
        int tox_viol = 999999;
        double mean_titw = 0.0;
    };

    std::vector<Candidate> grid;
    const double intervals[] = {4.0, 6.0, 8.0, 12.0};
    for (double tau : intervals) {
        for (double dose = 20.0; dose <= 150.0; dose += 5.0) {
            grid.push_back(Candidate{dose, tau, -1.0, 999999, 0.0});
        }
    }

    auto eval_candidate = [&](double dose, double tau, double dt_eval, int& tox_viol, double& mean_titw, double& min_trough) {
        tox_viol = 0;
        double sum_titw = 0.0;
        min_trough = std::numeric_limits<double>::infinity();
        const oracle::PKPDRegimen reg{dose, tau, n_doses};
        for (int i = 0; i < n_patients; ++i) {
            const auto r = oracle::verify_pkpd_regimen(pop[static_cast<std::size_t>(i)], reg, 0.0, dt_eval);
            if (!r.toxicity_ok) ++tox_viol;
            sum_titw += r.titw_total;
            min_trough = std::min(min_trough, r.trough_c_min);
        }
        mean_titw = sum_titw / static_cast<double>(n_patients);
    };

    #pragma omp parallel for schedule(dynamic)
    for (int idx = 0; idx < static_cast<int>(grid.size()); ++idx) {
        int tox = 0;
        double mtitw = 0.0;
        double mtrough = 0.0;
        eval_candidate(grid[static_cast<std::size_t>(idx)].dose,
                       grid[static_cast<std::size_t>(idx)].interval,
                       0.04, tox, mtitw, mtrough);
        grid[static_cast<std::size_t>(idx)].tox_viol = tox;
        grid[static_cast<std::size_t>(idx)].mean_titw = mtitw;
        // Strictly prioritize 0 toxicity violations across entire virtual population,
        // then maximize mean TiTW with a small bonus for comfortable trough margin.
        if (tox == 0 && mtrough >= nominal.C_eff) {
            grid[static_cast<std::size_t>(idx)].score = mtitw + 0.001 * std::min(mtrough - nominal.C_eff, 2.0);
        } else if (tox == 0) {
            grid[static_cast<std::size_t>(idx)].score = mtitw - 0.5;
        } else {
            grid[static_cast<std::size_t>(idx)].score = -10.0 * static_cast<double>(tox);
        }
    }

    auto best_it = std::max_element(grid.begin(), grid.end(), [](const Candidate& a, const Candidate& b) {
        return a.score < b.score;
    });

    // Fine local refinement around best dose (step 1.0 mg)
    const double best_tau = best_it->interval;
    const double center_dose = best_it->dose;
    std::vector<Candidate> fine;
    for (double d = std::max(10.0, center_dose - 6.0); d <= center_dose + 6.0; d += 1.0) {
        fine.push_back(Candidate{d, best_tau, -1.0, 999999, 0.0});
    }

    #pragma omp parallel for schedule(dynamic)
    for (int idx = 0; idx < static_cast<int>(fine.size()); ++idx) {
        int tox = 0;
        double mtitw = 0.0;
        double mtrough = 0.0;
        eval_candidate(fine[static_cast<std::size_t>(idx)].dose,
                       fine[static_cast<std::size_t>(idx)].interval,
                       0.01, tox, mtitw, mtrough);
        fine[static_cast<std::size_t>(idx)].tox_viol = tox;
        fine[static_cast<std::size_t>(idx)].mean_titw = mtitw;
        if (tox == 0 && mtrough >= nominal.C_eff) {
            fine[static_cast<std::size_t>(idx)].score = mtitw + 0.001 * std::min(mtrough - nominal.C_eff, 2.0);
        } else if (tox == 0) {
            fine[static_cast<std::size_t>(idx)].score = mtitw - 0.5;
        } else {
            fine[static_cast<std::size_t>(idx)].score = -10.0 * static_cast<double>(tox);
        }
    }

    auto best_fine = std::max_element(fine.begin(), fine.end(), [](const Candidate& a, const Candidate& b) {
        return a.score < b.score;
    });

    // Final frozen-oracle verification on nominal patient + all N=100 virtual patients
    PKPDOptResult res{};
    res.optimal_regimen = oracle::PKPDRegimen{best_fine->dose, best_fine->interval, n_doses};
    res.population_size = n_patients;

    const auto nom_ver = oracle::verify_pkpd_regimen(
        nominal, res.optimal_regimen, 0.90, 0.005, &res.nominal_trace, 25);
    res.nominal_c_max = nom_ver.c_max;
    res.nominal_trough_c_min = nom_ver.trough_c_min;
    res.nominal_titw = nom_ver.titw_total;
    res.nominal_titw_ss = nom_ver.titw_ss;
    res.nominal_mean_pd_effect = nom_ver.mean_pd_effect;
    res.nominal_oracle_pass = nom_ver.pass;

    int tox_v = 0;
    int eff_ok = 0;
    double sum_titw = 0.0;
    double min_titw = 1.0;
    double max_cmax = 0.0;

    #pragma omp parallel for reduction(+:tox_v,eff_ok,sum_titw) reduction(min:min_titw) reduction(max:max_cmax)
    for (int i = 0; i < n_patients; ++i) {
        const auto r = oracle::verify_pkpd_regimen(pop[static_cast<std::size_t>(i)], res.optimal_regimen, 0.0, 0.005);
        if (!r.toxicity_ok) ++tox_v;
        if (r.efficacy_ok) ++eff_ok;
        sum_titw += r.titw_total;
        if (r.titw_total < min_titw) min_titw = r.titw_total;
        if (r.c_max > max_cmax) max_cmax = r.c_max;
    }

    res.population_toxicity_violations = tox_v;
    res.population_efficacy_pass_count = eff_ok;
    res.population_mean_titw = sum_titw / static_cast<double>(n_patients);
    res.population_min_titw = min_titw;
    res.population_max_c_max = max_cmax;

    const auto rk4_conv = oracle::verify_rk4_convergence(nominal, res.optimal_regimen.dose_mg, res.optimal_regimen.interval_h, 32);
    res.rk4_measured_order = rk4_conv.measured_order;
    res.rk4_convergence_pass = rk4_conv.pass;

    return res;
}

} // namespace northstar::bio::solvers
