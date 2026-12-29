#include "oracle/bio_oracle.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

using namespace northstar::bio::oracle;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_failed;
        std::printf("[FAIL] %s\n", name);
    }
}

// Simple 2-metabolite, 3-reaction FBA network:
//   -> A (v0), A -> B (v1), B -> biomass (v2)
//   S = [[ 1, -1,  0],
//        [ 0,  1, -1]]
//   lb = [0, 0, 0], ub = [10, 7, 12], c = [0, 0, 1]
//   Optimal: v = [7, 7, 7], obj = 7
//   Dual: S^T y - s_lb + s_ub = c
//     v0: y0 - s_lb0 + s_ub0 = 0
//     v1: -y0 + y1 - s_lb1 + s_ub1 = 0
//     v2: -y1 - s_lb2 + s_ub2 = 1
//   Choose y = [0, -1], s_lb = [0, 0, 0], s_ub = [0, 1, 0]:
//     v0: 0 = 0
//     v1: 0 + (-1) + 1 = 0
//     v2: -(-1) = 1
//   dual_obj = s_ub^T ub - s_lb^T lb = 1 * 7 = 7 == primal_obj!
void make_valid_fba(FBAProblem& prob, FBASolution& sol) {
    prob.m = 2;
    prob.n = 3;
    prob.S = {
        1.0, -1.0,  0.0,
        0.0,  1.0, -1.0
    };
    prob.lb = {0.0, 0.0, 0.0};
    prob.ub = {10.0, 7.0, 12.0};
    prob.c  = {0.0, 0.0, 1.0};

    sol.v    = {7.0, 7.0, 7.0};
    sol.y    = {0.0, -1.0};
    sol.s_lb = {0.0, 0.0, 0.0};
    sol.s_ub = {0.0, 1.0, 0.0};
    sol.primal_obj = 7.0;
    sol.dual_obj = 7.0;
    sol.feasible = true;
}

void make_valid_protein(int L, std::vector<uint8_t>& seq, std::vector<double>& R) {
    seq.resize(static_cast<std::size_t>(L));
    R.resize(static_cast<std::size_t>(3 * L));
    // Zig-zag 3D helical chain with exact unit bond length and 120 deg angles (no steric clash)
    for (int i = 0; i < L; ++i) {
        seq[static_cast<std::size_t>(i)] = static_cast<uint8_t>((i % 3 == 0) ? 1 : 0);
    }
    R[0] = 0.0; R[1] = 0.0; R[2] = 0.0;
    for (int i = 1; i < L; ++i) {
        const double angle = 0.7 * static_cast<double>(i);
        const double dx = std::cos(angle) * 0.55;
        const double dy = std::sin(angle) * 0.55;
        const double dz = std::sqrt(1.0 - dx * dx - dy * dy);
        R[static_cast<std::size_t>(3 * i + 0)] = R[static_cast<std::size_t>(3 * (i - 1) + 0)] + dx;
        R[static_cast<std::size_t>(3 * i + 1)] = R[static_cast<std::size_t>(3 * (i - 1) + 1)] + dy;
        R[static_cast<std::size_t>(3 * i + 2)] = R[static_cast<std::size_t>(3 * (i - 1) + 2)] + dz;
    }
}

} // namespace

int main() {
    // ---- FBA Oracle Tests (1..8) ----
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        const auto r = verify_fba(prob, sol);
        check(r.pass && std::abs(r.primal_obj - 7.0) < 1e-12 && r.duality_gap < 1e-12,
              "01_fba_valid_optimal_accepted");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.v[0] = 7.001; // breaks S*v = 0
        const auto r = verify_fba(prob, sol);
        check(!r.pass && !r.mass_balance_ok, "02_fba_broken_stoichiometry_rejected");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.v = {-1e-3, -1e-3, -1e-3}; // violates lb = 0
        const auto r = verify_fba(prob, sol);
        check(!r.pass && !r.bounds_ok, "03_fba_lower_bound_violation_rejected");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.v = {7.5, 7.5, 7.5}; // violates ub[1] = 7.0
        const auto r = verify_fba(prob, sol);
        check(!r.pass && !r.bounds_ok, "04_fba_upper_bound_violation_rejected");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.v = {5.0, 5.0, 5.0}; // feasible but suboptimal (gap = 2.0)
        const auto r = verify_fba(prob, sol);
        check(!r.pass && r.mass_balance_ok && r.bounds_ok && !r.strong_duality_ok && r.duality_gap > 1.9,
              "05_fba_suboptimal_duality_gap_rejected");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.s_ub[1] = -0.1; // negative dual slack
        const auto r = verify_fba(prob, sol);
        check(!r.pass && !r.dual_sign_ok, "06_fba_negative_dual_slack_rejected");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.y[1] = -0.5; // breaks S^T y - s_lb + s_ub = c
        const auto r = verify_fba(prob, sol);
        check(!r.pass && !r.dual_stationarity_ok, "07_fba_dual_stationarity_violation_rejected");
    }
    {
        FBAProblem prob;
        FBASolution sol;
        make_valid_fba(prob, sol);
        sol.v[2] = std::numeric_limits<double>::quiet_NaN();
        const auto r = verify_fba(prob, sol);
        check(!r.pass && !r.finite_ok, "08_fba_nan_rejected");
    }

    // ---- PK/PD Oracle Tests (9..13) ----
    {
        PKPDParams p{};
        PKPDRegimen reg{65.0, 6.0, 16};
        const auto r = verify_pkpd_regimen(p, reg, 0.80);
        check(r.pass && r.toxicity_ok && r.efficacy_ok && r.titw_ok,
              "09_pkpd_valid_therapeutic_regimen_accepted");
    }
    {
        PKPDParams p{};
        PKPDRegimen reg{250.0, 6.0, 12}; // huge dose => C_max > C_toxic
        const auto r = verify_pkpd_regimen(p, reg, 0.0);
        check(!r.pass && !r.toxicity_ok && r.c_max > p.C_toxic,
              "10_pkpd_toxic_regimen_rejected");
    }
    {
        PKPDParams p{};
        PKPDRegimen reg{15.0, 12.0, 10}; // tiny dose => trough < C_eff
        const auto r = verify_pkpd_regimen(p, reg, 0.0);
        check(!r.pass && !r.efficacy_ok && r.trough_c_min < p.C_eff,
              "11_pkpd_subtherapeutic_trough_rejected");
    }
    {
        PKPDParams p{};
        PKPDRegimen reg{65.0, 6.0, 16};
        const auto r = verify_pkpd_regimen(p, reg, 0.9999); // impossible TiTW starting from C1=0
        check(!r.pass && !r.titw_ok, "12_pkpd_titw_threshold_enforced");
    }
    {
        PKPDParams p{};
        const auto rc = verify_rk4_convergence(p, 60.0, 8.0, 32);
        check(rc.pass && rc.measured_order >= 3.8, "13_pkpd_rk4_fourth_order_convergence_verified");
    }

    // ---- Protein Folding Oracle Tests (14..20) ----
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(16, seq, R);
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(16, seq.data(), R.data(), ProteinParams{}, U, &F);
        const auto r = verify_protein_folding(16, seq.data(), R.data(), U, F.data());
        check(r.pass && r.fd_gradient_ok && r.max_fd_err < 1e-6,
              "14_protein_valid_chain_and_fd_gradient_accepted");
    }
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(12, seq, R);
        R[3 * 11 + 2] += 0.5; // stretch last peptide bond beyond 0.15
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(12, seq.data(), R.data(), ProteinParams{}, U, &F);
        const auto r = verify_protein_folding(12, seq.data(), R.data(), U, F.data());
        check(!r.pass && !r.bond_integrity_ok, "15_protein_broken_peptide_bond_rejected");
    }
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(12, seq, R);
        // Move residue 5 close to residue 0 (non-bonded clash < 0.75)
        R[3 * 5 + 0] = R[0] + 0.3;
        R[3 * 5 + 1] = R[1] + 0.3;
        R[3 * 5 + 2] = R[2] + 0.3;
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(12, seq.data(), R.data(), ProteinParams{}, U, &F);
        const auto r = verify_protein_folding(12, seq.data(), R.data(), U, F.data());
        check(!r.pass && !r.clash_free_ok, "16_protein_steric_clash_rejected");
    }
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(12, seq, R);
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(12, seq.data(), R.data(), ProteinParams{}, U, &F);
        const auto r = verify_protein_folding(12, seq.data(), R.data(), U + 1e-6, F.data());
        check(!r.pass && !r.energy_match_ok, "17_protein_perturbed_energy_rejected");
    }
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(12, seq, R);
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(12, seq.data(), R.data(), ProteinParams{}, U, &F);
        F[5] += 1e-9; // exceeds 1e-11 tolerance
        const auto r = verify_protein_folding(12, seq.data(), R.data(), U, F.data());
        check(!r.pass && !r.force_match_ok, "18_protein_perturbed_force_rejected");
    }
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(12, seq, R);
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(12, seq.data(), R.data(), ProteinParams{}, U, &F);
        F[7] += 0.05; // large corruption fails both force match and FD gradient check
        const auto r = verify_protein_folding(12, seq.data(), R.data(), U, F.data());
        check(!r.pass && !r.force_match_ok && !r.fd_gradient_ok,
              "19_protein_corrupted_fd_gradient_rejected");
    }
    {
        std::vector<uint8_t> seq;
        std::vector<double> R;
        make_valid_protein(12, seq, R);
        double U = 0.0;
        std::vector<double> F;
        compute_protein_energy_forces_oracle(12, seq.data(), R.data(), ProteinParams{}, U, &F);
        R[4] = std::numeric_limits<double>::quiet_NaN();
        const auto r = verify_protein_folding(12, seq.data(), R.data(), U, F.data());
        check(!r.pass && !r.finite_ok, "20_protein_nan_coordinate_rejected");
    }

    std::printf("\nOracle test summary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0 && g_passed >= 16) ? 0 : 1;
}
