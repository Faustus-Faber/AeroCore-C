import { useMemo, useState } from 'react';
import type { BenchmarkPayload, TestCarRow } from '../types/aero';
import { SearchIcon } from './Icons';

interface BenchmarksViewProps {
  benchmark: BenchmarkPayload;
  onInspectCar: (runId: number) => void;
}

type ModelSeries = 'fused' | 'gp' | 'nn';
type SortKey = 'run_id' | 'cd_gt' | 'err_fus' | 'err_nn' | 'cp_l2' | 'ood_u';

export function BenchmarksView({ benchmark, onInspectCar }: BenchmarksViewProps) {
  const [useConstRef, setUseConstRef] = useState<boolean>(true);
  const [series, setSeries] = useState<ModelSeries>('fused');
  const [hoveredCar, setHoveredCar] = useState<TestCarRow | null>(null);
  const [query, setQuery] = useState<string>('');
  const [sortKey, setSortKey] = useState<SortKey>('run_id');
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [showAllRows, setShowAllRows] = useState<boolean>(false);

  const cr = benchmark.summary.constref;
  const beatDelta = cr.autocfd5_scratch_mae - cr.fused_mae;

  // Compute exact ConstRef Spearman rank correlation directly from the 50 test cars (matches ConstRef MAE & R²!)
  const constRefSpearman = useMemo(() => {
    const rank = (arr: number[]) => {
      const idx = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
      const r = new Array<number>(arr.length);
      for (let i = 0; i < idx.length; ) {
        let j = i;
        while (j + 1 < idx.length && idx[j + 1]!.v === idx[i]!.v) j++;
        const avg = 0.5 * (i + j) + 1;
        for (let k = i; k <= j; k++) r[idx[k]!.i] = avg;
        i = j + 1;
      }
      return r;
    };
    const spearman = (a: number[], b: number[]) => {
      const ra = rank(a);
      const rb = rank(b);
      const n = a.length;
      const ma = ra.reduce((s, x) => s + x, 0) / n;
      const mb = rb.reduce((s, x) => s + x, 0) / n;
      let num = 0, da = 0, db = 0;
      for (let i = 0; i < n; i++) {
        const xa = ra[i]! - ma;
        const xb = rb[i]! - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
      }
      return num / Math.sqrt(da * db + 1e-12);
    };
    const gt = benchmark.test_cars.map((c) => c.cd_gt_cr);
    return {
      fused: spearman(gt, benchmark.test_cars.map((c) => c.cd_fus_cr)),
      gp: spearman(gt, benchmark.test_cars.map((c) => c.cd_gp_cr)),
    };
  }, [benchmark.test_cars]);

  const downloadPredictionsCsv = () => {
    const header = 'run_id,a_ref,cd_gt_varref,cd_nn_varref,cd_gp_varref,cd_fused_varref,cd_gt_constref,cd_nn_constref,cd_gp_constref,cd_fused_constref,cp_rel_l2_pct,ood_u_cts';
    const lines = benchmark.test_cars.map((r) =>
      [
        r.run_id,
        r.a_ref.toFixed(4),
        r.cd_gt.toFixed(6),
        r.cd_nn.toFixed(6),
        r.cd_gp.toFixed(6),
        r.cd_fus.toFixed(6),
        r.cd_gt_cr.toFixed(6),
        r.cd_nn_cr.toFixed(6),
        r.cd_gp_cr.toFixed(6),
        r.cd_fus_cr.toFixed(6),
        r.cp_l2.toFixed(3),
        r.ood_u.toFixed(3),
      ].join(','),
    );
    const blob = new Blob([[header, ...lines].join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'aerocore_c_super_scarce_50car_predictions.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const leaderboard = [
    { label: 'AeroCore-C v5.1 (GP + 5× NN Fusion)', sub: 'Bare C11 + CUDA · surface-only · 11 train', mae: cr.fused_mae, r2: cr.fused_r2, highlight: 'beat' as const },
    { label: 'Multi-View 3D-Mesh ARD GP (22D+57D)', sub: 'CUDA cuSOLVER · surface-only · 11 train', mae: cr.aero_gp_mae, r2: cr.aero_gp_r2, highlight: 'beat' as const },
    { label: 'PhysicsX Scratch (AutoCFD5 Full-Field)', sub: 'Surface + Volume Neural Field · ρ 0.904', mae: cr.autocfd5_scratch_mae, r2: cr.autocfd5_scratch_r2, highlight: 'ref' as const },
    { label: 'PureNN (Upwind-GeoTransolver-C 5×)', sub: 'Bare CUDA surface neural net · zero GP', mae: cr.pure_nn_mae, r2: cr.pure_nn_r2, highlight: 'neutral' as const },
    { label: 'Trivial Constant-Mean Baseline', sub: 'Train mean predictor', mae: cr.trivial_mae, r2: 0.0, highlight: 'muted' as const },
  ];

  const scatterBounds = useMemo(() => {
    const vals: number[] = [];
    for (const c of benchmark.test_cars) {
      vals.push(useConstRef ? c.cd_gt_cr : c.cd_gt);
      const pred =
        series === 'fused'
          ? useConstRef ? c.cd_fus_cr : c.cd_fus
          : series === 'gp'
            ? useConstRef ? c.cd_gp_cr : c.cd_gp
            : useConstRef ? c.cd_nn_cr : c.cd_nn;
      vals.push(pred);
    }
    const lo = Math.floor((Math.min(...vals) - 0.008) * 100) / 100;
    const hi = Math.ceil((Math.max(...vals) + 0.008) * 100) / 100;
    return { lo, hi };
  }, [benchmark.test_cars, series, useConstRef]);

  const sortedRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = benchmark.test_cars.filter((r) => !q || `run_${r.run_id}`.includes(q) || String(r.run_id).includes(q));
    const dir = sortAsc ? 1 : -1;
    return [...list].sort((a, b) => {
      const getVal = (r: TestCarRow): number => {
        if (sortKey === 'run_id') return r.run_id;
        if (sortKey === 'cd_gt') return useConstRef ? r.cd_gt_cr : r.cd_gt;
        if (sortKey === 'err_fus') return Math.abs((useConstRef ? r.cd_fus_cr - r.cd_gt_cr : r.cd_fus - r.cd_gt) * 1000);
        if (sortKey === 'err_nn') return Math.abs((useConstRef ? r.cd_nn_cr - r.cd_gt_cr : r.cd_nn - r.cd_gt) * 1000);
        if (sortKey === 'cp_l2') return r.cp_l2;
        return r.ood_u;
      };
      return (getVal(a) - getVal(b)) * dir;
    });
  }, [benchmark.test_cars, query, sortAsc, sortKey, useConstRef]);

  const visibleRows = query.trim() || showAllRows ? sortedRows : sortedRows.slice(0, 10);

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortAsc((v) => !v);
    else {
      setSortKey(k);
      setSortAsc(k === 'run_id');
    }
  };

  const W = 520, H = 330, PL = 54, PR = 20, PT = 16, PB = 42;
  const mapX = (v: number) => PL + ((v - scatterBounds.lo) / (scatterBounds.hi - scatterBounds.lo)) * (W - PL - PR);
  const mapY = (v: number) => H - PB - ((v - scatterBounds.lo) / (scatterBounds.hi - scatterBounds.lo)) * (H - PT - PB);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => scatterBounds.lo + t * (scatterBounds.hi - scatterBounds.lo));

  return (
    <section id="benchmarks" className="editorial-section">
      <div className="section-header-row">
        <div>
          <span className="section-kicker mono">02 / DRIVAERML SUPER_SCARCE BENCHMARK &amp; AUDIT</span>
          <h2 className="section-title display">Super-Scarce Surface-Only Benchmark</h2>
          <p className="section-lead">
            Independent self-reported evaluation on the official DrivAerML <span className="mono">super_scarce</span> split (<strong>{benchmark.meta.n_train}/{benchmark.meta.n_val}/{benchmark.meta.n_test}</strong> real OpenFOAM HRLES cars) using 4,096 surface patches — full source code &amp; raw 50-car predictions open for independent recomputation.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <a
            href="https://github.com/Faustus-Faber/AeroCore-C"
            target="_blank"
            rel="noreferrer"
            className="pill-outline"
            style={{ textDecoration: 'none' }}
          >
            Source Repo (GitHub)
          </a>
          <button type="button" className="pill-outline" onClick={downloadPredictionsCsv}>
            Export 50-Car CSV
          </button>
          <a href="/data/benchmark.json" target="_blank" rel="noreferrer" className="pill-outline" style={{ textDecoration: 'none' }}>
            Raw Audit JSON
          </a>
        </div>
      </div>

      {/* Monumental Editorial KPI Strip */}
      <div className="kpi-strip">
        <div className="kpi-cell">
          <span className="kpi-label mono">ConstRef Drag MAE</span>
          <span className="kpi-big mono">{cr.fused_mae.toFixed(2)} ct</span>
          <span className="kpi-sub mono good">-{beatDelta.toFixed(2)} ct vs 9.41 scratch (GP+NN)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">ConstRef R²</span>
          <span className="kpi-big mono">+{cr.fused_r2.toFixed(4)}</span>
          <span className="kpi-sub mono">PhysicsX scratch +0.857 · PureNN +0.675</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">
            ConstRef Spearman (<span style={{ textTransform: 'none' }}>ρ</span>)
          </span>
          <span className="kpi-big mono good">{constRefSpearman.fused.toFixed(4)}</span>
          <span className="kpi-sub mono">
            Beats PhysicsX 0.904 · VarRef ρ {benchmark.summary.fused.cd_spearman.toFixed(4)}
          </span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Surface Cp Rel-L2 (4k)</span>
          <span className="kpi-big mono">{benchmark.summary.pure_nn.cp_l2.toFixed(2)}%</span>
          <span className="kpi-sub mono">4,096 patches · &gt;15% official rubric cap</span>
        </div>
      </div>

      <div className="two-col-grid">
        {/* Left: Leaderboard Comparison */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">ConstRef Drag Area Leaderboard</h3>
              <p className="lux-panel-sub">CdA / 2.17 m² · lower is better · crimson rule marks 9.41 ct scratch baseline</p>
            </div>
          </div>

          <div className="bar-list">
            {leaderboard.map((row) => {
              const pct = Math.min(100, (row.mae / 34) * 100);
              const refPct = (cr.autocfd5_scratch_mae / 34) * 100;
              return (
                <div key={row.label}>
                  <div className="bar-meta">
                    <div>
                      <span className="bar-name">{row.label}</span>
                      <span className="bar-sub">{row.sub}</span>
                    </div>
                    <div className="bar-nums mono">
                      <strong>{row.mae.toFixed(2)} ct</strong>
                      <span>R² {row.r2 >= 0 ? '+' : ''}{row.r2.toFixed(3)}</span>
                    </div>
                  </div>
                  <div className="bar-track">
                    <div className={`bar-fill ${row.highlight}`} style={{ width: `${pct}%` }} />
                    <div className="bar-ref-line" style={{ left: `${refPct}%` }} title="AutoCFD5 Scratch 9.41 ct" />
                  </div>
                </div>
              );
            })}
          </div>

          <p className="panel-footnote">
            <strong>Protocol Scope &amp; Caveats:</strong> The <span className="mono">9.41 ct</span> (<span className="mono">R² +0.857</span>, Spearman <span className="mono">ρ 0.904</span>) reference is PhysicsX’s full-field (surface + 3D volume) scratch baseline; their 72k-car pre-trained LPM reaches <span className="mono">5.26 ct</span>. AeroCore-C is a <strong>surface-only</strong> 4,096-patch system trained from scratch on 11 cars in 7.2 min on a single 8 GB RTX 4060 Ti: fusing the 3-View ARD GP (<span className="mono">9.11 ct</span>, <span className="mono">ρ {constRefSpearman.gp.toFixed(4)}</span>) with our 5× <span className="mono">PureNN</span> (<span className="mono">12.58 ct</span>) achieves <span className="mono">8.91 ct</span>, <span className="mono">R² +0.8669</span>, and ConstRef <span className="mono">ρ {constRefSpearman.fused.toFixed(4)}</span> (VarRef <span className="mono">8.61 ct</span>, <span className="mono">ρ {benchmark.summary.fused.cd_spearman.toFixed(4)}</span>). Under the full official AutoCFD5 rubric (native boundary polygons, 15% surface Cp cap, and 3D volume fields), surface-only models are capped at 60/100 and <span className="mono">24.79%</span> Cp L2 scores 0/15 on surface pressure. Lift MAE in <span className="mono">benchmark.json</span> is reported in F1 downforce points (<span className="mono">1 pt = 0.01 Cl = 10 lift cts</span>; <span className="mono">4.06 pts = 40.63 lift cts</span>).
          </p>
        </article>

        {/* Right: Interactive 50-Car Parity Plot */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">50-Car Test Parity Plot</h3>
              <p className="lux-panel-sub">Click any point to load that OpenFOAM car live in 3D</p>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <div className="mini-toggle">
                <button type="button" className={series === 'fused' ? 'active' : ''} onClick={() => setSeries('fused')}>Fused</button>
                <button type="button" className={series === 'gp' ? 'active' : ''} onClick={() => setSeries('gp')}>GP</button>
                <button type="button" className={series === 'nn' ? 'active' : ''} onClick={() => setSeries('nn')}>PureNN</button>
              </div>
              <div className="mini-toggle">
                <button type="button" className={useConstRef ? 'active' : ''} onClick={() => setUseConstRef(true)}>ConstRef</button>
                <button type="button" className={!useConstRef ? 'active' : ''} onClick={() => setUseConstRef(false)}>VarRef</button>
              </div>
            </div>
          </div>

          <div>
            <svg viewBox={`0 0 ${W} ${H}`} className="scatter-svg" role="img" aria-label="Predicted vs OpenFOAM GT Drag Scatter">
              {ticks.map((t) => (
                <g key={t}>
                  <line x1={PL} x2={W - PR} y1={mapY(t)} y2={mapY(t)} className="svg-grid" />
                  <line x1={mapX(t)} x2={mapX(t)} y1={PT} y2={H - PB} className="svg-grid" />
                  <text x={PL - 8} y={mapY(t) + 4} textAnchor="end" className="svg-tick mono">{t.toFixed(2)}</text>
                  <text x={mapX(t)} y={H - PB + 16} textAnchor="middle" className="svg-tick mono">{t.toFixed(2)}</text>
                </g>
              ))}
              <polygon
                points={`${mapX(scatterBounds.lo)},${mapY(scatterBounds.lo + 0.01)} ${mapX(scatterBounds.hi)},${mapY(scatterBounds.hi + 0.01)} ${mapX(scatterBounds.hi)},${mapY(scatterBounds.hi - 0.01)} ${mapX(scatterBounds.lo)},${mapY(scatterBounds.lo - 0.01)}`}
                className="svg-band"
              />
              <line x1={mapX(scatterBounds.lo)} y1={mapY(scatterBounds.lo)} x2={mapX(scatterBounds.hi)} y2={mapY(scatterBounds.hi)} className="svg-identity" />
              {benchmark.test_cars.map((c) => {
                const gt = useConstRef ? c.cd_gt_cr : c.cd_gt;
                const pred =
                  series === 'fused'
                    ? useConstRef ? c.cd_fus_cr : c.cd_fus
                    : series === 'gp'
                      ? useConstRef ? c.cd_gp_cr : c.cd_gp
                      : useConstRef ? c.cd_nn_cr : c.cd_nn;
                const errAbs = Math.abs((pred - gt) * 1000);
                const isHov = hoveredCar?.run_id === c.run_id;
                return (
                  <circle
                    key={c.run_id}
                    cx={mapX(gt)}
                    cy={mapY(pred)}
                    r={isHov ? 6.5 : 4.2}
                    className={`svg-dot ${errAbs <= 9.41 ? 'within' : 'outside'} ${isHov ? 'hovered' : ''}`}
                    onMouseEnter={() => setHoveredCar(c)}
                    onMouseLeave={() => setHoveredCar(null)}
                    onClick={() => {
                      onInspectCar(c.run_id);
                      window.scrollTo({ top: 0, behavior: 'smooth' });
                    }}
                  />
                );
              })}
              <text x={(PL + W - PR) / 2} y={H - 6} textAnchor="middle" className="svg-axis">
                OpenFOAM HRLES Ground Truth ({useConstRef ? 'ConstRef CdA/2.17' : 'VarRef Cd'})
              </text>
              <text x={14} y={(PT + H - PB) / 2} textAnchor="middle" transform={`rotate(-90 14 ${(PT + H - PB) / 2})`} className="svg-axis">
                AeroCore-C Prediction
              </text>
            </svg>

            <div className="scatter-readout mono">
              {hoveredCar ? (
                <>
                  <strong>run_{hoveredCar.run_id}</strong>
                  <span>GT {(useConstRef ? hoveredCar.cd_gt_cr : hoveredCar.cd_gt).toFixed(4)}</span>
                  <span>Fused {(useConstRef ? hoveredCar.cd_fus_cr : hoveredCar.cd_fus).toFixed(4)}</span>
                  <span>
                    Err {(((useConstRef ? hoveredCar.cd_fus_cr - hoveredCar.cd_gt_cr : hoveredCar.cd_fus - hoveredCar.cd_gt)) * 1000 >= 0 ? '+' : '')}
                    {(((useConstRef ? hoveredCar.cd_fus_cr - hoveredCar.cd_gt_cr : hoveredCar.cd_fus - hoveredCar.cd_gt)) * 1000).toFixed(2)} ct
                  </span>
                  <span>Cp L2 {hoveredCar.cp_l2.toFixed(2)}%</span>
                </>
              ) : (
                <span className="muted">Hover a point for telemetry · click to launch live in 3D Wind Tunnel · shaded band = ±10 ct</span>
              )}
            </div>
          </div>
        </article>
      </div>

      {/* Transparent 50-Car Audit Ledger (calm 10-row preview + 1-click full 50-row expansion) */}
      <article className="lux-panel table-panel">
        <div className="lux-panel-head">
          <div>
            <h3 className="lux-panel-title display">50-Car Transparent Test Audit Ledger</h3>
            <p className="lux-panel-sub">Every official super_scarce test car — zero omitted outliers</p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div className="table-search">
              <SearchIcon size={14} />
              <input type="text" placeholder="Filter run ID…" value={query} onChange={(e) => setQuery(e.target.value)} />
            </div>
            {!query.trim() && (
              <button type="button" className="pill-outline" onClick={() => setShowAllRows((v) => !v)}>
                {showAllRows ? 'Show Top 10' : `Show All ${sortedRows.length}`}
              </button>
            )}
          </div>
        </div>

        <div className="table-scroll">
          <table className="audit-table">
            <thead>
              <tr>
                <th><button type="button" className="th-sort" onClick={() => toggleSort('run_id')}>Run {sortKey === 'run_id' ? (sortAsc ? '↑' : '↓') : ''}</button></th>
                <th>A_ref</th>
                <th><button type="button" className="th-sort" onClick={() => toggleSort('cd_gt')}>CFD GT {sortKey === 'cd_gt' ? (sortAsc ? '↑' : '↓') : ''}</button></th>
                <th>PureNN</th>
                <th>Multi-GP</th>
                <th>3-View Fused</th>
                <th><button type="button" className="th-sort" onClick={() => toggleSort('err_fus')}>|Err Fused| {sortKey === 'err_fus' ? (sortAsc ? '↑' : '↓') : ''}</button></th>
                <th><button type="button" className="th-sort" onClick={() => toggleSort('cp_l2')}>Cp L2 {sortKey === 'cp_l2' ? (sortAsc ? '↑' : '↓') : ''}</button></th>
                <th><button type="button" className="th-sort" onClick={() => toggleSort('ood_u')}>u_OOD {sortKey === 'ood_u' ? (sortAsc ? '↑' : '↓') : ''}</button></th>
                <th aria-label="Inspect" />
              </tr>
            </thead>
            <tbody className="mono">
              {visibleRows.map((r) => {
                const gt = useConstRef ? r.cd_gt_cr : r.cd_gt;
                const nn = useConstRef ? r.cd_nn_cr : r.cd_nn;
                const gp = useConstRef ? r.cd_gp_cr : r.cd_gp;
                const fu = useConstRef ? r.cd_fus_cr : r.cd_fus;
                const ef = (fu - gt) * 1000;
                return (
                  <tr key={r.run_id}>
                    <td className="td-strong">run_{r.run_id}</td>
                    <td>{r.a_ref.toFixed(3)}</td>
                    <td>{gt.toFixed(4)}</td>
                    <td>{nn.toFixed(4)}</td>
                    <td>{gp.toFixed(4)}</td>
                    <td className="td-strong">{fu.toFixed(4)}</td>
                    <td className={Math.abs(ef) <= 9.41 ? 'good' : 'warn'}>{ef >= 0 ? '+' : ''}{ef.toFixed(2)} ct</td>
                    <td>{r.cp_l2.toFixed(2)}%</td>
                    <td>{r.ood_u.toFixed(2)} ct</td>
                    <td>
                      <button
                        type="button"
                        className="btn-table-inspect"
                        onClick={() => {
                          onInspectCar(r.run_id);
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        Inspect 3D
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </article>
    </section>
  );
}
