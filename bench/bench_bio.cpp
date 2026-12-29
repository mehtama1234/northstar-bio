#include "oracle/bio_oracle.hpp"
#include "solvers/v1_metabolic_fba.hpp"
#include "solvers/v2_pkpd_dosing_opt.hpp"
#include "solvers/v3_avx2_protein_folding.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace northstar::bio;

namespace {

double now_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void write_double_array(std::ostream& os, const std::vector<double>& v, int precision = 6) {
    os << "[";
    os << std::fixed << std::setprecision(precision);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) os << ", ";
        os << v[i];
    }
    os << "]";
}

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    std::string out_path = "results/bio_v1_results.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke = true;
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    int omp_threads = 1;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif

    std::printf("=== NorthStar-Bio v1.0.0 Silicon Benchmark (%s, %d OpenMP threads) ===\n",
                smoke ? "SMOKE" : "FULL", omp_threads);

    // ------------------------------------------------------------------------
    // 1. Metabolic FBA + 45-Gene Knockout Screen
    // ------------------------------------------------------------------------
    const auto net = solvers::build_core_carbon_network();
    const auto t_wt0 = std::chrono::steady_clock::now();
    const auto wt_sol = solvers::solve_fba_simplex(net.problem);
    const auto wt_ver = oracle::verify_fba(net.problem, wt_sol);
    const double wt_ms = now_ms(t_wt0);

    // 1-thread vs N-thread knockout screen timing
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    const auto t_ko1 = std::chrono::steady_clock::now();
    const auto ko_1t = solvers::run_knockout_screen_omp(net, 0.10);
    const double ko_1t_ms = now_ms(t_ko1);
    (void)ko_1t;

#ifdef _OPENMP
    omp_set_num_threads(omp_threads);
#endif
    const auto t_ko_omp = std::chrono::steady_clock::now();
    const auto ko_res = solvers::run_knockout_screen_omp(net, 0.10);
    const double ko_omp_ms = now_ms(t_ko_omp);
    const double ko_speedup = ko_1t_ms / std::max(1e-6, ko_omp_ms);

    std::vector<std::string> essential_genes;
    for (const auto& e : ko_res.entries) {
        if (e.essential) essential_genes.push_back(e.rxn_name);
    }

    std::printf("[FBA] WT growth=%.6f, gap=%.2e, mass_res=%.2e, oracle=%s (%.2f ms)\n",
                wt_sol.primal_obj, wt_ver.duality_gap, wt_ver.max_mass_residual,
                wt_ver.pass ? "PASS" : "FAIL", wt_ms);
    std::printf("[FBA-KO] 45 knockouts: %d essential, %d non-essential, %d/45 oracle PASS | 1T=%.2f ms, %dT=%.2f ms (%.2fx)\n",
                ko_res.essential_count, ko_res.non_essential_count, ko_res.oracle_pass_count,
                ko_1t_ms, omp_threads, ko_omp_ms, ko_speedup);

    // ------------------------------------------------------------------------
    // 2. PK/PD Optimal Multi-Dose & Virtual Population Optimizer
    // ------------------------------------------------------------------------
    const int n_patients = smoke ? 16 : 100;
    const auto t_pk0 = std::chrono::steady_clock::now();
    const auto pk_res = solvers::optimize_pkpd_regimen_omp(oracle::PKPDParams{}, n_patients, 18);
    const double pk_ms = now_ms(t_pk0);

    std::printf("[PK/PD] Optimal=%.1fmg q%.1fh | nom TiTW=%.2f%%, pop(N=%d) TiTW=%.2f%%, tox_viol=%d, RK4 p=%.3f | oracle=%s (%.1f ms)\n",
                pk_res.optimal_regimen.dose_mg, pk_res.optimal_regimen.interval_h,
                pk_res.nominal_titw * 100.0, pk_res.population_size,
                pk_res.population_mean_titw * 100.0, pk_res.population_toxicity_violations,
                pk_res.rk4_measured_order,
                (pk_res.nominal_oracle_pass && pk_res.population_toxicity_violations == 0 && pk_res.rk4_convergence_pass) ? "PASS" : "FAIL",
                pk_ms);

    // ------------------------------------------------------------------------
    // 3. Protein Folding Kernel Benchmark (Scalar vs AVX2+OMP at L=64) + Folding L=32 & L=64
    // ------------------------------------------------------------------------
    const int L_bench = 64;
    const auto seq64 = solvers::make_ab_sequence(L_bench);
    const auto R64_base = solvers::make_extended_chain(L_bench);
    const oracle::ProteinParams p_prot{};

    // Build batch of B conformations with small perturbations
    const int B = smoke ? 16 : 64;
    const int reps = smoke ? 10 : 120;
    std::vector<std::vector<double>> batch_R(static_cast<std::size_t>(B), R64_base);
    for (int b = 0; b < B; ++b) {
        const double phase = 0.02 * static_cast<double>(b + 1);
        for (int i = 0; i < L_bench; ++i) {
            batch_R[static_cast<std::size_t>(b)][static_cast<std::size_t>(3 * i + 2)] +=
                0.05 * std::sin(phase * static_cast<double>(i));
        }
    }

    // Verify exact force parity on conformation 0 against frozen oracle
    double U_oracle64 = 0.0;
    std::vector<double> F_oracle64;
    oracle::compute_protein_energy_forces_oracle(L_bench, seq64.data(), batch_R[0].data(), p_prot, U_oracle64, &F_oracle64);

    solvers::ProteinAVX2Workspace ws64_check;
    ws64_check.init(L_bench, seq64.data());
    std::vector<double> F_avx64(static_cast<std::size_t>(3 * L_bench), 0.0);
    const double U_avx64 = solvers::compute_protein_energy_forces_avx2(
        L_bench, seq64.data(), batch_R[0].data(), p_prot, ws64_check, F_avx64.data());

    double kernel_max_ferr = 0.0;
    for (int k = 0; k < 3 * L_bench; ++k) {
        kernel_max_ferr = std::max(kernel_max_ferr, std::abs(F_avx64[static_cast<std::size_t>(k)] - F_oracle64[static_cast<std::size_t>(k)]));
    }
    const double kernel_rel_uerr = std::abs(U_avx64 - U_oracle64) / std::max(1.0, std::abs(U_oracle64));

    // Scalar 1-core benchmark
    double scalar_sink = 0.0;
    std::vector<double> F_tmp(static_cast<std::size_t>(3 * L_bench), 0.0);
    const auto t_sc0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        for (int b = 0; b < B; ++b) {
            scalar_sink += solvers::compute_protein_energy_forces_scalar(
                L_bench, seq64.data(), batch_R[static_cast<std::size_t>(b)].data(), p_prot, F_tmp.data());
        }
    }
    const double scalar_ms = now_ms(t_sc0);

    // AVX2 1-core benchmark
    double avx1_sink = 0.0;
    solvers::ProteinAVX2Workspace ws_1t;
    ws_1t.init(L_bench, seq64.data());
    const auto t_a10 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        for (int b = 0; b < B; ++b) {
            avx1_sink += solvers::compute_protein_energy_forces_avx2(
                L_bench, seq64.data(), batch_R[static_cast<std::size_t>(b)].data(), p_prot, ws_1t, F_tmp.data());
        }
    }
    const double avx1_ms = now_ms(t_a10);

    // AVX2 + OpenMP 4-core benchmark (parallel over batch, zero inner barriers)
    double avx_omp_sink = 0.0;
    const auto t_ao0 = std::chrono::steady_clock::now();
    #pragma omp parallel reduction(+:avx_omp_sink)
    {
        solvers::ProteinAVX2Workspace ws_t;
        ws_t.init(L_bench, seq64.data());
        std::vector<double> F_local(static_cast<std::size_t>(3 * L_bench), 0.0);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            const double* Rb = batch_R[static_cast<std::size_t>(b)].data();
            for (int r = 0; r < reps; ++r) {
                avx_omp_sink += solvers::compute_protein_energy_forces_avx2(
                    L_bench, seq64.data(), Rb, p_prot, ws_t, F_local.data());
            }
        }
    }
    const double avx_omp_ms = now_ms(t_ao0);

    // Prevent dead-code elimination
    if (std::abs(scalar_sink - avx_omp_sink) > 1e-6 || std::abs(scalar_sink - avx1_sink) > 1e-6) {
        std::fprintf(stderr, "ERROR: scalar/AVX2 sink mismatch!\n");
        return 2;
    }

    const double speedup_avx2_1t = scalar_ms / std::max(1e-6, avx1_ms);
    const double speedup_avx2_omp = scalar_ms / std::max(1e-6, avx_omp_ms);

    std::printf("[FOLD-KERNEL L=64] scalar=%.2f ms, avx2_1T=%.2f ms (%.2fx), avx2_omp=%.2f ms (%.2fx) | ||dF||_inf=%.2e\n",
                scalar_ms, avx1_ms, speedup_avx2_1t, avx_omp_ms, speedup_avx2_omp, kernel_max_ferr);

    // Full folding L=32 and L=64
    const auto t_f32 = std::chrono::steady_clock::now();
    const auto fold32 = solvers::fold_protein_omp(32, smoke ? 4 : 16, smoke ? 600 : 2000, smoke ? 300 : 1000);
    const double fold32_ms = now_ms(t_f32);

    const auto t_f64 = std::chrono::steady_clock::now();
    const auto fold64 = solvers::fold_protein_omp(64, smoke ? 4 : 16, smoke ? 1000 : 2200, smoke ? 350 : 1000);
    const double fold64_ms = now_ms(t_f64);

    std::printf("[FOLD L=32] U: %.2f -> %.2f | Rg: %.2f -> %.2f | ||dF||_inf=%.2e, FD=%.2e | oracle=%s (%.1f ms)\n",
                fold32.initial_energy, fold32.final_energy, fold32.initial_rg, fold32.final_rg,
                fold32.max_force_err_vs_oracle, fold32.max_fd_err,
                fold32.oracle_pass ? "PASS" : "FAIL", fold32_ms);
    std::printf("[FOLD L=64] U: %.2f -> %.2f | Rg: %.2f -> %.2f | ||dF||_inf=%.2e, FD=%.2e | oracle=%s (%.1f ms)\n",
                fold64.initial_energy, fold64.final_energy, fold64.initial_rg, fold64.final_rg,
                fold64.max_force_err_vs_oracle, fold64.max_fd_err,
                fold64.oracle_pass ? "PASS" : "FAIL", fold64_ms);

    const bool all_gates_pass =
        wt_ver.pass &&
        ko_res.wildtype_oracle_pass &&
        (ko_res.oracle_pass_count == ko_res.total_reactions) &&
        pk_res.nominal_oracle_pass &&
        (pk_res.population_toxicity_violations == 0) &&
        (pk_res.nominal_titw >= 0.90) &&
        (pk_res.population_mean_titw >= 0.90) &&
        pk_res.rk4_convergence_pass &&
        (pk_res.rk4_measured_order >= 3.8) &&
        (kernel_max_ferr < 1e-11) &&
        (smoke || speedup_avx2_omp >= 3.0) &&
        fold32.oracle_pass &&
        fold64.oracle_pass &&
        (fold32.final_energy < fold32.initial_energy) &&
        (fold64.final_energy < fold64.initial_energy) &&
        (fold32.final_rg < fold32.initial_rg) &&
        (fold64.final_rg < fold64.initial_rg);

    if (!smoke) {
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open %s for writing\n", out_path.c_str());
            return 3;
        }
        ofs << "{\n";
        ofs << "  \"version\": \"1.0.0\",\n";
        ofs << "  \"measured_on_silicon\": true,\n";
        ofs << "  \"gpu_measured\": false,\n";
        ofs << "  \"omp_threads\": " << omp_threads << ",\n";
        ofs << "  \"all_gates_pass\": " << (all_gates_pass ? "true" : "false") << ",\n";

        ofs << "  \"metabolic_fba\": {\n";
        ofs << "    \"metabolites\": " << net.problem.m << ",\n";
        ofs << "    \"reactions\": " << net.problem.n << ",\n";
        ofs << std::fixed << std::setprecision(6);
        ofs << "    \"wildtype_growth\": " << wt_sol.primal_obj << ",\n";
        ofs << std::scientific << std::setprecision(4);
        ofs << "    \"duality_gap\": " << wt_ver.duality_gap << ",\n";
        ofs << "    \"max_mass_residual\": " << wt_ver.max_mass_residual << ",\n";
        ofs << std::fixed << std::setprecision(3);
        ofs << "    \"wildtype_ms\": " << wt_ms << ",\n";
        ofs << "    \"knockout_1t_ms\": " << ko_1t_ms << ",\n";
        ofs << "    \"knockout_omp_ms\": " << ko_omp_ms << ",\n";
        ofs << "    \"knockout_omp_speedup\": " << ko_speedup << ",\n";
        ofs << "    \"essential_count\": " << ko_res.essential_count << ",\n";
        ofs << "    \"non_essential_count\": " << ko_res.non_essential_count << ",\n";
        ofs << "    \"oracle_pass_count\": " << ko_res.oracle_pass_count << ",\n";
        ofs << "    \"oracle_pass\": " << ((wt_ver.pass && ko_res.oracle_pass_count == ko_res.total_reactions) ? "true" : "false") << ",\n";
        ofs << "    \"essential_genes\": [";
        for (std::size_t i = 0; i < essential_genes.size(); ++i) {
            if (i > 0) ofs << ", ";
            ofs << "\"" << essential_genes[i] << "\"";
        }
        ofs << "]\n";
        ofs << "  },\n";

        ofs << "  \"pkpd_dosing\": {\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "    \"optimal_dose_mg\": " << pk_res.optimal_regimen.dose_mg << ",\n";
        ofs << "    \"optimal_interval_h\": " << pk_res.optimal_regimen.interval_h << ",\n";
        ofs << "    \"n_doses\": " << pk_res.optimal_regimen.n_doses << ",\n";
        ofs << "    \"c_eff\": " << oracle::PKPDParams{}.C_eff << ",\n";
        ofs << "    \"c_toxic\": " << oracle::PKPDParams{}.C_toxic << ",\n";
        ofs << "    \"nominal_c_max\": " << pk_res.nominal_c_max << ",\n";
        ofs << "    \"nominal_trough_c_min\": " << pk_res.nominal_trough_c_min << ",\n";
        ofs << "    \"nominal_titw\": " << pk_res.nominal_titw << ",\n";
        ofs << "    \"nominal_titw_ss\": " << pk_res.nominal_titw_ss << ",\n";
        ofs << "    \"population_size\": " << pk_res.population_size << ",\n";
        ofs << "    \"population_mean_titw\": " << pk_res.population_mean_titw << ",\n";
        ofs << "    \"population_min_titw\": " << pk_res.population_min_titw << ",\n";
        ofs << "    \"population_max_c_max\": " << pk_res.population_max_c_max << ",\n";
        ofs << "    \"population_toxicity_violations\": " << pk_res.population_toxicity_violations << ",\n";
        ofs << "    \"rk4_measured_order\": " << pk_res.rk4_measured_order << ",\n";
        ofs << "    \"rk4_convergence_pass\": " << (pk_res.rk4_convergence_pass ? "true" : "false") << ",\n";
        ofs << "    \"oracle_pass\": " << ((pk_res.nominal_oracle_pass && pk_res.population_toxicity_violations == 0) ? "true" : "false") << ",\n";
        ofs << "    \"elapsed_ms\": " << pk_ms << ",\n";
        ofs << "    \"trace_t\": "; write_double_array(ofs, pk_res.nominal_trace.t, 3); ofs << ",\n";
        ofs << "    \"trace_c1\": "; write_double_array(ofs, pk_res.nominal_trace.c1, 4); ofs << "\n";
        ofs << "  },\n";

        ofs << "  \"protein_folding\": {\n";
        ofs << "    \"kernel_L64\": {\n";
        ofs << std::fixed << std::setprecision(3);
        ofs << "      \"batch_size\": " << B << ",\n";
        ofs << "      \"reps\": " << reps << ",\n";
        ofs << "      \"scalar_ms\": " << scalar_ms << ",\n";
        ofs << "      \"avx2_1t_ms\": " << avx1_ms << ",\n";
        ofs << "      \"avx2_omp_ms\": " << avx_omp_ms << ",\n";
        ofs << "      \"speedup_avx2_1t\": " << speedup_avx2_1t << ",\n";
        ofs << "      \"speedup_avx2_omp\": " << speedup_avx2_omp << ",\n";
        ofs << std::scientific << std::setprecision(4);
        ofs << "      \"rel_energy_err\": " << kernel_rel_uerr << ",\n";
        ofs << "      \"max_force_err\": " << kernel_max_ferr << "\n";
        ofs << "    },\n";

        ofs << "    \"fold_L32\": {\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"L\": 32,\n";
        ofs << "      \"initial_energy\": " << fold32.initial_energy << ",\n";
        ofs << "      \"final_energy\": " << fold32.final_energy << ",\n";
        ofs << "      \"initial_rg\": " << fold32.initial_rg << ",\n";
        ofs << "      \"final_rg\": " << fold32.final_rg << ",\n";
        ofs << std::scientific << std::setprecision(4);
        ofs << "      \"rel_energy_err\": " << fold32.rel_energy_err << ",\n";
        ofs << "      \"max_force_err\": " << fold32.max_force_err_vs_oracle << ",\n";
        ofs << "      \"max_fd_err\": " << fold32.max_fd_err << ",\n";
        ofs << std::fixed << std::setprecision(2);
        ofs << "      \"elapsed_ms\": " << fold32_ms << ",\n";
        ofs << "      \"oracle_pass\": " << (fold32.oracle_pass ? "true" : "false") << ",\n";
        ofs << "      \"energy_trajectory\": "; write_double_array(ofs, fold32.energy_trajectory, 4); ofs << ",\n";
        ofs << "      \"rg_trajectory\": "; write_double_array(ofs, fold32.rg_trajectory, 4); ofs << "\n";
        ofs << "    },\n";

        ofs << "    \"fold_L64\": {\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"L\": 64,\n";
        ofs << "      \"initial_energy\": " << fold64.initial_energy << ",\n";
        ofs << "      \"final_energy\": " << fold64.final_energy << ",\n";
        ofs << "      \"initial_rg\": " << fold64.initial_rg << ",\n";
        ofs << "      \"final_rg\": " << fold64.final_rg << ",\n";
        ofs << std::scientific << std::setprecision(4);
        ofs << "      \"rel_energy_err\": " << fold64.rel_energy_err << ",\n";
        ofs << "      \"max_force_err\": " << fold64.max_force_err_vs_oracle << ",\n";
        ofs << "      \"max_fd_err\": " << fold64.max_fd_err << ",\n";
        ofs << std::fixed << std::setprecision(2);
        ofs << "      \"elapsed_ms\": " << fold64_ms << ",\n";
        ofs << "      \"oracle_pass\": " << (fold64.oracle_pass ? "true" : "false") << ",\n";
        ofs << "      \"energy_trajectory\": "; write_double_array(ofs, fold64.energy_trajectory, 4); ofs << ",\n";
        ofs << "      \"rg_trajectory\": "; write_double_array(ofs, fold64.rg_trajectory, 4); ofs << "\n";
        ofs << "    }\n";
        ofs << "  }\n";
        ofs << "}\n";
        ofs.close();
        std::printf("Wrote silicon benchmark JSON to %s\n", out_path.c_str());
    }

    if (!all_gates_pass) {
        std::fprintf(stderr, "BENCHMARK GATE FAILED!\n");
        return 1;
    }
    std::printf("ALL SILICON BENCHMARK GATES PASSED!\n");
    return 0;
}
