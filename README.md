# NorthStar-Bio v1.0.0

Hardware-verified Computational Systems Biology, Nonlinear PK/PD & 3D Coarse-Grained Protein Folding engine in C++20 (x86_64 AVX2/FMA + OpenMP) with a frozen FP64 biophysical oracle, unified C ABI (`libnorthstar_bio.so`), zero-dependency Python `ctypes` SDK, and Zero-CDN static dashboard.

## Architecture & No-Self-Grading Contract

1. **Frozen FP64 Biophysical Oracle (`oracle/bio_oracle.hpp`, locked in `ORACLE.sha256`):**
   - **Whole-Cell Metabolic FBA Oracle:** verifies steady-state mass balance (`||S * v||_inf < 1e-10`), flux capacity bounds (`lb - 1e-10 <= v <= ub + 1e-10`), and exact Strong-Duality LP optimality (`|c^T v - dual_obj| < 1e-8`, dual feasibility).
   - **2-Compartment Nonlinear PK/PD ODE Oracle:** independently integrates oral/IV absorption + Michaelis-Menten saturable elimination via fine-step RK4, verifying zero toxicity (`C_max <= C_toxic`), therapeutic trough (`C_min >= C_eff`), Time-in-Therapeutic-Window (TiTW), and RK4 fourth-order convergence (`p >= 3.8`).
   - **3D Coarse-Grained AB Protein Folding Oracle:** exact FP64 potential energy `U(R)` and analytical forces `-grad U(R)` (harmonic peptide bonds + cosine backbone bending + sequence-dependent Lennard-Jones 12-6), verifying peptide bond integrity, zero steric clash, `|U_solver - U_oracle| / max(1, |U_oracle|) < 1e-12`, `||F_solver - F_oracle||_inf < 1e-11`, and central finite-difference gradient check (`< 1e-6`).

2. **Evolved C++20 Solvers:**
   - `solvers/v1_metabolic_fba.hpp`: Certified Two-Phase Simplex FBA + 4-core OpenMP single-gene knockout essentiality screener on a 30-metabolite / 45-reaction Core Central Carbon Metabolism network (Glycolysis + PPP + TCA + Oxidative Phosphorylation + Biomass).
   - `solvers/v2_pkpd_dosing_opt.hpp`: Multi-dose PK/PD optimal `(Dose, Interval)` & virtual-population (`N = 100` patients) optimizer achieving `>= 90%` TiTW with `0` toxicity violations and verified `O(dt^4)` RK4 convergence.
   - `solvers/v3_avx2_protein_folding.hpp`: Explicit AVX2+FMA+OpenMP 3D off-lattice AB protein folding engine (Multi-Start Simulated Annealing + FIRE gradient relaxation) for `L = 32` and `L = 64` residue chains.

3. **Unified C ABI & Zero-Dep Python SDK:**
   - `cabi/northstar_bio_cabi.h` / `cabi/northstar_bio_cabi.cpp` -> `lib/libnorthstar_bio.so`
   - `python/northstar_bio/__init__.py` (`NorthStarBio` `ctypes` wrapper)

## Quick Start

```bash
chmod +x scripts/run_all_gates.sh
./scripts/run_all_gates.sh
```

This executes all 4 verification gates:
- **Gate 1:** `sha256sum -c ORACLE.sha256`
- **Gate 2:** `-Wall -Wextra -Werror` build + 20-test adversarial oracle suite + `libnorthstar_bio.so` + Python SDK E2E test
- **Gate 3:** Full silicon benchmark (`results/bio_v1_results.json`) + JSON audit + Zero-CDN dashboard (`site/index.html`)
- **Gate 4:** ASan + UBSan memory & undefined behavior audit on `test_oracle` and `bench_bio --smoke`
