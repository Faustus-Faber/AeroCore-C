import { useMemo, useState } from 'react';
import type { BenchmarkPayload } from '../types/aero';

interface OodViewProps {
  benchmark: BenchmarkPayload;
  onInspectCar: (runId: number) => void;
}

const SPLIT_META: Record<string, { title: string; physics: string }> = {
  geometry: {
    title: 'Geometry Extrapolation',
    physics: 'Unseen body morph extremes outside training CAD envelope',
  },
  high_drag: {
    title: 'High-Drag Regime',
    physics: 'Upper-tail wake drag & bluff rear separation cars',
  },
  low_drag: {
    title: 'Low-Drag Regime',
    physics: 'Streamlined fastback & optimal diffuser lower-tail cars',
  },
  rear_separation: {
    title: 'Rear Separation Shift',
    physics: 'Shifted backlight slant & rear deck wake detachment regimes',
  },
};

export function OodView({ benchmark, onInspectCar }: OodViewProps) {
  const [coveragePct, setCoveragePct] = useState<number>(80);

  const curvePoints = useMemo(() => {
    const sorted = [...benchmark.test_cars].sort((a, b) => a.ood_u - b.ood_u);
    const pts: { cov: number; maeFus: number; maeNn: number }[] = [];
    for (let cov = 20; cov <= 100; cov += 5) {
      const k = Math.max(2, Math.round((cov / 100) * sorted.length));
      let sf = 0, sn = 0;
      for (let i = 0; i < k; i++) {
        const c = sorted[i]!;
        sf += Math.abs(c.cd_fus - c.cd_gt) * 1000;
        sn += Math.abs(c.cd_nn - c.cd_gt) * 1000;
      }
      pts.push({ cov, maeFus: sf / k, maeNn: sn / k });
    }
    return pts;
  }, [benchmark.test_cars]);

  const activePoint = useMemo(() => {
    const sorted = [...benchmark.test_cars].sort((a, b) => a.ood_u - b.ood_u);
    const k = Math.max(2, Math.round((coveragePct / 100) * sorted.length));
    let sf = 0, sn = 0;
    for (let i = 0; i < k; i++) {
      const c = sorted[i]!;
      sf += Math.abs(c.cd_fus - c.cd_gt) * 1000;
      sn += Math.abs(c.cd_nn - c.cd_gt) * 1000;
    }
    const cutoffU = sorted[k - 1]?.ood_u ?? 0;
    return { k, maeFus: sf / k, maeNn: sn / k, cutoffU };
  }, [benchmark.test_cars, coveragePct]);

  const W = 540, H = 260, PL = 52, PR = 20, PT = 16, PB = 38;
  const maxY = 14.0, minY = 5.0;
  const mx = (cov: number) => PL + ((cov - 20) / 80) * (W - PL - PR);
  const my = (v: number) => H - PB - ((Math.min(maxY, Math.max(minY, v)) - minY) / (maxY - minY)) * (H - PT - PB);

  const pathFus = curvePoints.map((p, i) => `${i === 0 ? 'M' : 'L'}${mx(p.cov).toFixed(1)},${my(p.maeFus).toFixed(1)}`).join(' ');
  const pathNn = curvePoints.map((p, i) => `${i === 0 ? 'M' : 'L'}${mx(p.cov).toFixed(1)},${my(p.maeNn).toFixed(1)}`).join(' ');

  return (
    <section id="ood" className="editorial-section">
      <div className="section-header-row">
        <div>
          <span className="section-kicker mono">03 / EPISTEMIC UNCERTAINTY &amp; OOD SAFETY</span>
          <h2 className="section-title display">Calibrated Out-of-Distribution Guardrails</h2>
          <p className="section-lead">
            Rasmussen &amp; Williams Eq. (2.41) Universal Kriging leverage variance paired with 5-member CUDA ensemble disagreement detects unseen regimes — including zero-shot F1 shapes — before committing CFD budget.
          </p>
        </div>
      </div>

      <div className="kpi-strip">
        <div className="kpi-cell">
          <span className="kpi-label mono">High-Drag AUROC</span>
          <span className="kpi-big mono good">
            {(benchmark.ood_splits.find((s) => s.name === 'high_drag')?.auroc ?? 0).toFixed(4)}
          </span>
          <span className="kpi-sub mono">n = 23 real OOD cars</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Geometry AUROC</span>
          <span className="kpi-big mono">
            {(benchmark.ood_splits.find((s) => s.name === 'geometry')?.auroc ?? 0).toFixed(4)}
          </span>
          <span className="kpi-sub mono">n = 16 real OOD cars</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Abstain @50% MAE</span>
          <span className="kpi-big mono good">{benchmark.summary.fused.abstain50.toFixed(2)} ct</span>
          <span className="kpi-sub mono">from {benchmark.summary.fused.cd_mae.toFixed(2)} ct full</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">PureNN UQ Corr</span>
          <span className="kpi-big mono">+{benchmark.summary.pure_nn.corr_u_e.toFixed(3)}</span>
          <span className="kpi-sub mono">Spearman(u, |error|)</span>
        </div>
      </div>

      <div className="two-col-grid">
        {/* Left: Risk-Coverage Simulator */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">Selective Abstention Risk–Coverage</h3>
              <p className="lux-panel-sub">Route only high-uncertainty cars to full OpenFOAM HRLES</p>
            </div>
          </div>

          <div className="control-row">
            <div className="control-label-row">
              <label htmlFor="cov-slider">Retained Autonomous Coverage ({activePoint.k} / 50 test cars)</label>
              <span className="mono">{coveragePct}% · u_OOD ≤ {activePoint.cutoffU.toFixed(2)} ct</span>
            </div>
            <input
              id="cov-slider"
              type="range"
              min={25}
              max={100}
              step={5}
              value={coveragePct}
              onChange={(e) => setCoveragePct(Number(e.target.value))}
              className="studio-slider accent"
            />
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="curve-svg" role="img" aria-label="Risk coverage curve">
            {[6, 8, 10, 12, 14].map((y) => (
              <g key={y}>
                <line x1={PL} x2={W - PR} y1={my(y)} y2={my(y)} className="svg-grid" />
                <text x={PL - 8} y={my(y) + 4} textAnchor="end" className="svg-tick mono">{y} ct</text>
              </g>
            ))}
            {[20, 40, 60, 80, 100].map((x) => (
              <g key={x}>
                <line x1={mx(x)} x2={mx(x)} y1={PT} y2={H - PB} className="svg-grid" />
                <text x={mx(x)} y={H - PB + 16} textAnchor="middle" className="svg-tick mono">{x}%</text>
              </g>
            ))}
            <path d={pathNn} className="svg-line-secondary" fill="none" />
            <path d={pathFus} className="svg-line-primary" fill="none" />
            <line x1={mx(coveragePct)} x2={mx(coveragePct)} y1={PT} y2={H - PB} className="svg-cursor" />
            <circle cx={mx(coveragePct)} cy={my(activePoint.maeFus)} r={5.5} className="svg-cursor-dot" />
            <circle cx={mx(coveragePct)} cy={my(activePoint.maeNn)} r={4.5} className="svg-cursor-dot-sec" />
            <text x={(PL + W - PR) / 2} y={H - 5} textAnchor="middle" className="svg-axis">
              Autonomous Prediction Coverage (%)
            </text>
          </svg>

          <div className="curve-legend mono">
            <span><i className="leg-swatch primary" /> 3-View Fused: <strong>{activePoint.maeFus.toFixed(2)} ct</strong></span>
            <span><i className="leg-swatch secondary" /> PureNN 5×: <strong>{activePoint.maeNn.toFixed(2)} ct</strong></span>
            <span className="muted">Escalated to CFD: {50 - activePoint.k} cars</span>
          </div>
        </article>

        {/* Right: 4 OOD Test-Set Intersections */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">4 DrivAerML OOD Test-Set Intersections</h3>
              <p className="lux-panel-sub">
                Overlapping intersections of the 4 official DrivAerML OOD split definitions (97 test cars each in full corpus) with our 50-car super_scarce test set — select any chip to inspect in 3D
              </p>
            </div>
          </div>

          <div className="ood-ledger">
            {benchmark.ood_splits.map((sp) => {
              const info = SPLIT_META[sp.name] ?? { title: sp.name, physics: '' };
              return (
                <div key={sp.name} className="ood-row">
                  <div className="ood-row-top">
                    <div>
                      <h4 className="ood-row-title">{info.title}</h4>
                      <p className="ood-row-desc">{info.physics}</p>
                    </div>
                    <div className="ood-auroc-box mono">
                      <span className="kpi-label">AUROC</span>
                      <strong className={sp.auroc >= 0.8 ? 'good' : ''}>{sp.auroc.toFixed(4)}</strong>
                    </div>
                  </div>
                  <div className="ood-metrics mono">
                    <span>n = {sp.n}</span>
                    <span>MAE <strong>{sp.cd_mae.toFixed(2)} ct</strong></span>
                    <span>Spearman <strong>{sp.cd_spearman.toFixed(3)}</strong></span>
                    <span>@50% {sp.abstain50.toFixed(2)} ct</span>
                  </div>
                  <div className="auroc-bar">
                    <div className="auroc-fill" style={{ width: `${Math.round(sp.auroc * 100)}%` }} />
                  </div>
                  <div className="ood-chips">
                    {sp.runs.slice(0, 7).map((rid) => (
                      <button
                        key={rid}
                        type="button"
                        className="ood-run-chip mono"
                        onClick={() => {
                          onInspectCar(rid);
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        run_{rid}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </article>
      </div>
    </section>
  );
}
