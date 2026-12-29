"""End-to-end verification of NorthStar-Bio C ABI & zero-dep Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from northstar_bio import NorthStarBio  # noqa: E402


def main() -> int:
    bio = NorthStarBio()

    ver = bio.version()
    abi = bio.abi_version()
    assert ver == "1.0.0", f"unexpected version: {ver}"
    assert abi == 1, f"unexpected abi version: {abi}"
    print(f"[PASS] version={ver}, abi_version={abi}")

    wt = bio.fba_wildtype()
    assert wt.oracle_pass, "FBA wild-type oracle check failed"
    assert wt.num_metabolites == 30 and wt.num_reactions == 45
    assert wt.wildtype_growth > 0.1, f"wildtype growth too low: {wt.wildtype_growth}"
    assert wt.duality_gap < 1e-8, f"duality gap too large: {wt.duality_gap}"
    assert wt.max_mass_residual < 1e-10, f"mass residual too large: {wt.max_mass_residual}"
    print(
        f"[PASS] FBA wildtype: growth={wt.wildtype_growth:.6f}, "
        f"duality_gap={wt.duality_gap:.2e}, mass_res={wt.max_mass_residual:.2e}"
    )

    ko = bio.fba_knockout_screen(0.10)
    assert ko.all_oracle_pass, "FBA knockout screen failed oracle verification"
    assert ko.total_reactions == 45
    assert ko.oracle_pass_count == 45
    assert ko.essential_count > 0 and ko.non_essential_count > 0
    print(
        f"[PASS] FBA knockout screen: {ko.essential_count} essential, "
        f"{ko.non_essential_count} non-essential, 45/45 oracle PASS in {ko.elapsed_ms:.2f} ms"
    )

    pk = bio.pkpd_optimize(100)
    assert pk.oracle_pass, "PK/PD optimizer failed oracle verification"
    assert pk.rk4_pass and pk.rk4_measured_order >= 3.8
    assert pk.toxicity_violations == 0
    assert pk.nominal_titw >= 0.90 and pk.population_mean_titw >= 0.90
    print(
        f"[PASS] PK/PD optimize (N={pk.population_size}): "
        f"dose={pk.optimal_dose_mg:.1f}mg q{pk.optimal_interval_h:.1f}h, "
        f"TiTW_nom={pk.nominal_titw*100:.2f}%, TiTW_pop={pk.population_mean_titw*100:.2f}%, "
        f"tox_viol={pk.toxicity_violations}, RK4_p={pk.rk4_measured_order:.3f}"
    )

    fold = bio.fold_protein_32(12)
    assert fold.oracle_pass, "Protein folding L=32 failed oracle verification"
    assert fold.chain_length == 32
    assert fold.final_energy < fold.initial_energy - 10.0
    assert fold.final_rg < fold.initial_rg * 0.6
    assert fold.max_force_err < 1e-11
    assert fold.max_fd_err < 1e-6
    print(
        f"[PASS] Protein folding L=32: U {fold.initial_energy:.2f} -> {fold.final_energy:.2f}, "
        f"Rg {fold.initial_rg:.2f} -> {fold.final_rg:.2f}, "
        f"||dF||_inf={fold.max_force_err:.2e}, FD={fold.max_fd_err:.2e} ({fold.elapsed_ms:.1f} ms)"
    )

    print("\nALL C ABI & PYTHON SDK E2E TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
