#include "cabi/northstar_bio_cabi.h"

#include "oracle/bio_oracle.hpp"
#include "solvers/v1_metabolic_fba.hpp"
#include "solvers/v2_pkpd_dosing_opt.hpp"
#include "solvers/v3_avx2_protein_folding.hpp"

#include <chrono>

using namespace northstar::bio;

extern "C" {

const char* ns_bio_version(void) {
    return "1.0.0";
}

int32_t ns_bio_abi_version(void) {
    return 1;
}

int32_t ns_bio_fba_wildtype(ns_bio_fba_wt_result_t* out) {
    if (!out) return -1;
    try {
        const auto net = solvers::build_core_carbon_network();
        const auto sol = solvers::solve_fba_simplex(net.problem);
        const auto ver = oracle::verify_fba(net.problem, sol);

        out->wildtype_growth = sol.primal_obj;
        out->duality_gap = ver.duality_gap;
        out->max_mass_residual = ver.max_mass_residual;
        out->num_metabolites = net.problem.m;
        out->num_reactions = net.problem.n;
        out->oracle_pass = ver.pass ? 1 : 0;
        return ver.pass ? 0 : 1;
    } catch (...) {
        return -2;
    }
}

int32_t ns_bio_fba_knockout_screen(double essential_threshold, ns_bio_fba_ko_result_t* out) {
    if (!out) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const auto net = solvers::build_core_carbon_network();
        const auto res = solvers::run_knockout_screen_omp(net, essential_threshold);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        out->wildtype_growth = res.wildtype_growth;
        out->elapsed_ms = ms;
        out->total_reactions = res.total_reactions;
        out->essential_count = res.essential_count;
        out->non_essential_count = res.non_essential_count;
        out->oracle_pass_count = res.oracle_pass_count;
        out->all_oracle_pass = (res.wildtype_oracle_pass && res.oracle_pass_count == res.total_reactions) ? 1 : 0;
        return out->all_oracle_pass ? 0 : 1;
    } catch (...) {
        return -2;
    }
}

int32_t ns_bio_pkpd_optimize(int32_t n_patients, ns_bio_pkpd_result_t* out) {
    if (!out || n_patients <= 0) return -1;
    try {
        const auto res = solvers::optimize_pkpd_regimen_omp(oracle::PKPDParams{}, n_patients, 18);
        out->optimal_dose_mg = res.optimal_regimen.dose_mg;
        out->optimal_interval_h = res.optimal_regimen.interval_h;
        out->nominal_c_max = res.nominal_c_max;
        out->nominal_trough_c_min = res.nominal_trough_c_min;
        out->nominal_titw = res.nominal_titw;
        out->population_mean_titw = res.population_mean_titw;
        out->rk4_measured_order = res.rk4_measured_order;
        out->population_size = res.population_size;
        out->toxicity_violations = res.population_toxicity_violations;
        out->oracle_pass = (res.nominal_oracle_pass && res.population_toxicity_violations == 0) ? 1 : 0;
        out->rk4_pass = res.rk4_convergence_pass ? 1 : 0;
        return (out->oracle_pass && out->rk4_pass) ? 0 : 1;
    } catch (...) {
        return -2;
    }
}

int32_t ns_bio_fold_protein_32(int32_t n_starts, ns_bio_fold_result_t* out) {
    if (!out || n_starts <= 0) return -1;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const auto res = solvers::fold_protein_omp(32, n_starts, 1600, 800);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        out->initial_energy = res.initial_energy;
        out->final_energy = res.final_energy;
        out->initial_rg = res.initial_rg;
        out->final_rg = res.final_rg;
        out->max_force_err = res.max_force_err_vs_oracle;
        out->max_fd_err = res.max_fd_err;
        out->elapsed_ms = ms;
        out->chain_length = res.L;
        out->oracle_pass = res.oracle_pass ? 1 : 0;
        return res.oracle_pass ? 0 : 1;
    } catch (...) {
        return -2;
    }
}

} // extern "C"
