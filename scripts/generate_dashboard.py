"""Audit results/bio_v1_results.json and generate Zero-CDN site/index.html."""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "results" / "bio_v1_results.json"
SITE_PATH = REPO_ROOT / "site" / "index.html"


def audit_results(data: dict) -> None:
    assert data.get("measured_on_silicon") is True, "measured_on_silicon must be true"
    assert data.get("gpu_measured") is False, "gpu_measured must be false"
    assert data.get("all_gates_pass") is True, "all_gates_pass must be true"

    fba = data["metabolic_fba"]
    assert fba["metabolites"] == 30 and fba["reactions"] == 45
    assert fba["oracle_pass"] is True and fba["oracle_pass_count"] == 45
    assert fba["duality_gap"] < 1e-8
    assert fba["max_mass_residual"] < 1e-10

    pk = data["pkpd_dosing"]
    assert pk["oracle_pass"] is True and pk["rk4_convergence_pass"] is True
    assert pk["population_toxicity_violations"] == 0
    assert pk["nominal_titw"] >= 0.90 and pk["population_mean_titw"] >= 0.90
    assert pk["rk4_measured_order"] >= 3.8
    assert pk["nominal_c_max"] <= pk["c_toxic"]
    assert pk["nominal_trough_c_min"] >= pk["c_eff"]

    pf = data["protein_folding"]
    k64 = pf["kernel_L64"]
    assert k64["speedup_avx2_omp"] >= 3.0, f"expected >=3x speedup, got {k64['speedup_avx2_omp']}"
    assert k64["max_force_err"] < 1e-11

    for key in ("fold_L32", "fold_L64"):
        f = pf[key]
        assert f["oracle_pass"] is True
        assert f["final_energy"] < f["initial_energy"]
        assert f["final_rg"] < f["initial_rg"]
        assert f["max_force_err"] < 1e-11
        assert f["max_fd_err"] < 1e-6


def build_pkpd_svg(pk: dict) -> str:
    W, H = 680, 260
    pad_l, pad_r, pad_t, pad_b = 56, 24, 20, 38
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    ts = pk["trace_t"]
    cs = pk["trace_c1"]
    t_max = max(ts) if ts else 1.0
    c_toxic = pk["c_toxic"]
    c_eff = pk["c_eff"]
    y_max = max(c_toxic * 1.15, max(cs) * 1.15 if cs else 10.0)

    def sx(t: float) -> float:
        return pad_l + (t / t_max) * pw

    def sy(c: float) -> float:
        return pad_t + ph - (c / y_max) * ph

    y_tox = sy(c_toxic)
    y_eff = sy(c_eff)

    pts = " ".join(f"{sx(t):.1f},{sy(c):.1f}" for t, c in zip(ts, cs))
    return f"""<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="PK/PD Concentration Curve">
  <rect x="0" y="0" width="{W}" height="{H}" fill="#0f172a" rx="10"/>
  <rect x="{pad_l}" y="{y_tox:.1f}" width="{pw}" height="{(y_eff - y_tox):.1f}" fill="#10b981" fill-opacity="0.16"/>
  <line x1="{pad_l}" y1="{y_tox:.1f}" x2="{W - pad_r}" y2="{y_tox:.1f}" stroke="#ef4444" stroke-dasharray="6,4" stroke-width="1.5"/>
  <line x1="{pad_l}" y1="{y_eff:.1f}" x2="{W - pad_r}" y2="{y_eff:.1f}" stroke="#10b981" stroke-dasharray="6,4" stroke-width="1.5"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>
  <line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>
  <polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{pts}"/>
  <text x="{pad_l + 6}" y="{y_tox - 5:.1f}" fill="#fca5a5" font-size="11" font-family="monospace">C_toxic = {c_toxic:.1f} mg/L (0 violations)</text>
  <text x="{pad_l + 6}" y="{y_eff + 14:.1f}" fill="#6ee7b7" font-size="11" font-family="monospace">C_eff = {c_eff:.1f} mg/L (Therapeutic Window)</text>
  <text x="{W / 2:.1f}" y="{H - 10}" fill="#94a3b8" font-size="11" text-anchor="middle" font-family="monospace">Time (hours, 0 to {t_max:.0f} h)</text>
  <text x="16" y="{H / 2:.1f}" fill="#94a3b8" font-size="11" text-anchor="middle" font-family="monospace" transform="rotate(-90 16 {H / 2:.1f})">Plasma C1 (mg/L)</text>
</svg>"""


def build_folding_svg(f32: dict, f64: dict) -> str:
    W, H = 680, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 24, 38
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    e32 = f32["energy_trajectory"]
    e64 = f64["energy_trajectory"]
    all_e = e32 + e64
    e_min = min(all_e) - 5.0
    e_max = max(all_e) + 5.0
    if math.isclose(e_min, e_max):
        e_max = e_min + 1.0

    def to_pts(vals: list[float]) -> str:
        n = max(1, len(vals) - 1)
        out = []
        for i, v in enumerate(vals):
            x = pad_l + (i / n) * pw
            y = pad_t + ph - ((v - e_min) / (e_max - e_min)) * ph
            out.append(f"{x:.1f},{y:.1f}")
        return " ".join(out)

    y_zero = pad_t + ph - ((0.0 - e_min) / (e_max - e_min)) * ph
    pts32 = to_pts(e32)
    pts64 = to_pts(e64)

    return f"""<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Protein Folding Energy Trajectory">
  <rect x="0" y="0" width="{W}" height="{H}" fill="#0f172a" rx="10"/>
  <line x1="{pad_l}" y1="{y_zero:.1f}" x2="{W - pad_r}" y2="{y_zero:.1f}" stroke="#334155" stroke-dasharray="4,4" stroke-width="1"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>
  <line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>
  <polyline fill="none" stroke="#a78bfa" stroke-width="2.4" points="{pts32}"/>
  <polyline fill="none" stroke="#f59e0b" stroke-width="2.4" points="{pts64}"/>
  <text x="{W - pad_r - 10}" y="{pad_t + 16}" fill="#a78bfa" font-size="11" text-anchor="end" font-family="monospace">L=32: {f32['initial_energy']:.1f} -&gt; {f32['final_energy']:.1f} (Rg {f32['initial_rg']:.2f} -&gt; {f32['final_rg']:.2f})</text>
  <text x="{W - pad_r - 10}" y="{pad_t + 32}" fill="#f59e0b" font-size="11" text-anchor="end" font-family="monospace">L=64: {f64['initial_energy']:.1f} -&gt; {f64['final_energy']:.1f} (Rg {f64['initial_rg']:.2f} -&gt; {f64['final_rg']:.2f})</text>
  <text x="{W / 2:.1f}" y="{H - 10}" fill="#94a3b8" font-size="11" text-anchor="middle" font-family="monospace">Simulated Annealing + FIRE Relaxation Progress</text>
  <text x="16" y="{H / 2:.1f}" fill="#94a3b8" font-size="11" text-anchor="middle" font-family="monospace" transform="rotate(-90 16 {H / 2:.1f})">Potential Energy U(R)</text>
</svg>"""


def render_html(data: dict) -> str:
    fba = data["metabolic_fba"]
    pk = data["pkpd_dosing"]
    pf = data["protein_folding"]
    k64 = pf["kernel_L64"]
    f32 = pf["fold_L32"]
    f64 = pf["fold_L64"]

    pkpd_svg = build_pkpd_svg(pk)
    fold_svg = build_folding_svg(f32, f64)
    ess_badges = " ".join(f'<span class="pill">{g}</span>' for g in fba["essential_genes"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>NorthStar-Bio v{data['version']} — Hardware-Verified Systems Biology &amp; Biophysics</title>
<style>
  :root {{
    --bg: #020617; --card: #0f172a; --border: #1e293b;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #10b981;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px 60px; }}
  h1 {{ margin: 0 0 6px; font-size: 1.8rem; }}
  .sub {{ color: var(--muted); margin: 0 0 24px; font-size: 0.95rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; color: var(--accent); margin: 4px 0; font-family: ui-monospace, monospace; }}
  .kpi-sub {{ color: var(--ok); font-size: 0.82rem; font-family: ui-monospace, monospace; }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 24px; }}
  h2 {{ margin: 0 0 10px; font-size: 1.1rem; }}
  .pill {{ display: inline-block; padding: 3px 9px; margin: 3px 4px 3px 0; border-radius: 999px; background: #1e293b; color: #f8fafc; font-family: ui-monospace, monospace; font-size: 0.8rem; border: 1px solid #334155; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); font-family: ui-monospace, monospace; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .pass {{ color: var(--ok); font-weight: 700; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>NorthStar-Bio v{data['version']}</h1>
  <p class="sub">Hardware-Verified Systems Biology, Nonlinear PK/PD &amp; AVX2+FMA+OpenMP 3D Protein Folding &bull; Zero-CDN &bull; measured_on_silicon=true &bull; gpu_measured=false ({data['omp_threads']} CPU cores)</p>

  <div class="grid">
    <div class="card">
      <div class="kpi-label">Metabolic FBA (30m &times; 45r)</div>
      <div class="kpi-val">{fba['wildtype_growth']:.4f} h<sup>-1</sup></div>
      <div class="kpi-sub">45/45 KO Oracle PASS &bull; gap={fba['duality_gap']:.1e} &bull; {fba['knockout_omp_ms']:.1f} ms</div>
    </div>
    <div class="card">
      <div class="kpi-label">PK/PD Virtual Pop (N={pk['population_size']})</div>
      <div class="kpi-val">{pk['population_mean_titw']*100:.2f}% TiTW</div>
      <div class="kpi-sub">{pk['optimal_dose_mg']:.0f}mg q{pk['optimal_interval_h']:.0f}h &bull; 0 tox violations &bull; RK4 p={pk['rk4_measured_order']:.2f}</div>
    </div>
    <div class="card">
      <div class="kpi-label">AVX2+FMA+OMP Kernel (L=64)</div>
      <div class="kpi-val">{k64['speedup_avx2_omp']:.2f}&times;</div>
      <div class="kpi-sub">vs scalar &bull; ||dF||_inf={k64['max_force_err']:.1e}</div>
    </div>
    <div class="card">
      <div class="kpi-label">3D Protein Folding (L=64)</div>
      <div class="kpi-val">U = {f64['final_energy']:.1f}</div>
      <div class="kpi-sub">Rg {f64['initial_rg']:.2f} &rarr; {f64['final_rg']:.2f} &bull; FD={f64['max_fd_err']:.1e} &bull; PASS</div>
    </div>
  </div>

  <div class="charts">
    <div class="card">
      <h2>2-Compartment Nonlinear PK/PD Concentration Curve</h2>
      {pkpd_svg}
    </div>
    <div class="card">
      <h2>3D AB Protein Folding Energy Trajectory (SA + FIRE)</h2>
      {fold_svg}
    </div>
  </div>

  <div class="card" style="margin-bottom: 18px;">
    <h2>Single-Gene Knockout Essentiality Screen ({fba['essential_count']} Essential / {fba['non_essential_count']} Non-Essential)</h2>
    <p style="color: var(--muted); margin: 0 0 10px; font-size: 0.9rem;">Essential reactions (knockout drops certified Strong-Duality biomass flux &lt; 10% of wild-type):</p>
    <div>{ess_badges}</div>
  </div>

  <div class="card">
    <h2>Frozen Biophysical Oracle Verification Summary</h2>
    <table>
      <thead>
        <tr><th>Engine</th><th>Primary Metric</th><th>Oracle Residual / Order</th><th>Status</th></tr>
      </thead>
      <tbody>
        <tr>
          <td>v1_metabolic_fba</td>
          <td>WT={fba['wildtype_growth']:.6f}, 45 KOs in {fba['knockout_omp_ms']:.2f} ms</td>
          <td>||Sv||={fba['max_mass_residual']:.2e}, gap={fba['duality_gap']:.2e}</td>
          <td class="pass">PASS (45/45)</td>
        </tr>
        <tr>
          <td>v2_pkpd_dosing_opt</td>
          <td>{pk['optimal_dose_mg']:.1f}mg q{pk['optimal_interval_h']:.1f}h, Pop TiTW={pk['population_mean_titw']*100:.2f}%</td>
          <td>Cmax={pk['nominal_c_max']:.2f}&le;{pk['c_toxic']:.1f}, RK4 p={pk['rk4_measured_order']:.3f}</td>
          <td class="pass">PASS (0 tox)</td>
        </tr>
        <tr>
          <td>v3_avx2_protein_folding (L=32)</td>
          <td>U {f32['initial_energy']:.2f} &rarr; {f32['final_energy']:.2f}, Rg {f32['initial_rg']:.2f} &rarr; {f32['final_rg']:.2f}</td>
          <td>||dF||={f32['max_force_err']:.2e}, FD={f32['max_fd_err']:.2e}</td>
          <td class="pass">PASS</td>
        </tr>
        <tr>
          <td>v3_avx2_protein_folding (L=64)</td>
          <td>U {f64['initial_energy']:.2f} &rarr; {f64['final_energy']:.2f}, Rg {f64['initial_rg']:.2f} &rarr; {f64['final_rg']:.2f}</td>
          <td>||dF||={f64['max_force_err']:.2e}, FD={f64['max_fd_err']:.2e}, {k64['speedup_avx2_omp']:.2f}&times;</td>
          <td class="pass">PASS</td>
        </tr>
      </tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def main() -> int:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    audit_results(data)
    SITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(data)
    assert "http://" not in html and "https://" not in html, "Zero-CDN check failed!"
    SITE_PATH.write_text(html, encoding="utf-8")
    print(f"[PASS] Audited {RESULTS_PATH} and generated Zero-CDN {SITE_PATH} ({len(html)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
