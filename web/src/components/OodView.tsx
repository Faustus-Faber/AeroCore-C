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
  const [useConstRef, setUseConstRef] = useState<boolean>(true);

  const splitLookup = useMemo(() => {
    const m = new Map<number, string>();
    for (const c of benchmark.catalog) m.set(c.run_id, c.split);
    return m;
  }, [benchmark.catalog]);

  const { curvePoints, activePoint, fullMaeFus, abstain50Fus, fusedUqCorr } = useMemo(() => {
    const sorted = [...benchmark.test_cars].sort((a, b) => a.ood_u - b.ood_u);
    const getErrFus = (c: (typeof sorted)[number]) =>
      Math.abs((useConstRef ? c.cd_fus_cr - c.cd_gt_cr : c.cd_fus - c.cd_gt) * 1000);
    const getErrNn = (c: (typeof sorted)[number]) =>
      Math.abs((useConstRef ? c.cd_nn_cr - c.cd_gt_cr : c.cd_nn - c.cd_gt) * 1000);

    const pts: { cov: number; maeFus: number; maeNn: number }[] = [];
    for (let cov = 20; cov <= 100; cov += 5) {
      const k = Math.max(2, Math.round((cov / 100) * sorted.length));
      let sf = 0, sn = 0;
      for (let i = 0; i < k; i++) {
        sf += getErrFus(sorted[i]!);
        sn += getErrNn(sorted[i]!);
      }
      pts.push({ cov, maeFus: sf / k, maeNn: sn / k });
    }

    const kAct = Math.max(2, Math.round((coveragePct / 100) * sorted.length));
    let sActF = 0, sActN = 0;
    for (let i = 0; i < kAct; i++) {
      sActF += getErrFus(sorted[i]!);
      sActN += getErrNn(sorted[i]!);
    }
    const cutoffU = sorted[kAct - 1]?.ood_u ?? 0;

    const k50 = Math.round(0.5 * sorted.length);
    let s50 = 0, s100 = 0;
    for (let i = 0; i < sorted.length; i++) {
      const e = getErrFus(sorted[i]!);
      s100 += e;
      if (i < k50) s50 += e;
    }

    // Exact Spearman(ood_u, |err_fused|) on the 50 test cars (honest headline Fused UQ calibration)
    const rank = (arr: number[]) => {
      const idx = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
      const r = new Array<number>(arr.length);
      for (let i = 0; i < idx.length; ) {
        let j = i;
        while (j + 1 < idx.length && idx[j + 1]!.v === idx[i]!.v) j++;
        const avg = 0.5 * (i + j) + 1;
        for (let t = i; t <= j; t++) r[idx[t]!.i] = avg;
        i = j + 1;
      }
      return r;
    };
    const uArr = sorted.map((c) => c.ood_u);
    const eArr = sorted.map((c) => getErrFus(c));
    const ru = rank(uArr);
    const re = rank(eArr);
    const n = sorted.length;
    const mu = ru.reduce((s, x) => s + x, 0) / n;
    const me = re.reduce((s, x) => s + x, 0) / n;
    let num = 0, du = 0, de = 0;
    for (let i = 0; i < n; i++) {
      const a = ru[i]! - mu;
      const b = re[i]! - me;
      num += a * b;
      du += a * a;
      de += b * b;
    }

    return {
      curvePoints: pts,
      activePoint: { k: kAct, maeFus: sActF / kAct, maeNn: sActN / kAct, cutoffU },
      fullMaeFus: s100 / n,
      abstain50Fus: s50 / k50,
      fusedUqCorr: num / Math.sqrt(du * de + 1e-12),
    };
  }, [benchmark.test_cars, coveragePct, useConstRef]);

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
          <span className="kpi-sub mono">n = 23 held-out (11 val + 12 test)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Geometry AUROC</span>
          <span className="kpi-big mono">
            {(benchmark.ood_splits.find((s) => s.name === 'geometry')?.auroc ?? 0).toFixed(4)}
          </span>
          <span className="kpi-sub mono">n = 16 held-out (8 val + 8 test)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Abstain @50% ({useConstRef ? 'ConstRef' : 'VarRef'})</span>
          <span className="kpi-big mono good">{abstain50Fus.toFixed(2)} ct</span>
          <span className="kpi-sub mono">from {fullMaeFus.toFixed(2)} ct full (n = 50 test)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Fused UQ Corr ({useConstRef ? 'ConstRef' : 'VarRef'})</span>
          <span className="kpi-big mono">{fusedUqCorr >= 0 ? '+' : ''}{fusedUqCorr.toFixed(3)}</span>
          <span className="kpi-sub mono">
            Spearman(ood_u, |err|) · PureNN +{benchmark.summary.pure_nn.corr_u_e.toFixed(3)}
          </span>
        </div>
      </div>

      <div className="two-col-grid">
        {/* Left: Risk-Coverage Simulator */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">Selective Abstention Risk–Coverage</h3>
              <p className="lux-panel-sub">Route only high-uncertainty test cars (n = 50) to full OpenFOAM HRLES</p>
            </div>
            <div className="mini-toggle">
              <button type="button" className={useConstRef ? 'active' : ''} onClick={() => setUseConstRef(true)}>ConstRef</button>
              <button type="button" className={!useConstRef ? 'active' : ''} onClick={() => setUseConstRef(false)}>VarRef</button>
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

        {/* Right: 4 OOD Held-Out Pool Intersections */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">4 DrivAerML OOD Held-Out Intersections</h3>
              <p className="lux-panel-sub">
                Intersections of the 4 official DrivAerML OOD split definitions (97 test cars each) with our 84-car held-out val + test pool (0 train cars; 34 val + 50 test) — select any chip to inspect in 3D
              </p>
            </div>
          </div>

          <div className="ood-ledger">
            {benchmark.ood_splits.map((sp) => {
              const info = SPLIT_META[sp.name] ?? { title: sp.name, physics: '' };
              const nVal = sp.runs.filter((rid) => splitLookup.get(rid) === 'val').length;
              const nTest = sp.runs.filter((rid) => splitLookup.get(rid) === 'test').length;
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
                    <span>n = {sp.n} ({nVal} val + {nTest} test · 0 train)</span>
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
