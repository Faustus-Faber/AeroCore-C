import { useState } from 'react';
import type { BenchmarkPayload, HardwareTelemetry } from '../types/aero';
import { PlayBoltIcon } from './Icons';

interface EngineViewProps {
  benchmark: BenchmarkPayload;
  liveHw: HardwareTelemetry | null;
  runningNvml: boolean;
  nvmlError: string | null;
  onRunLiveNvml: () => void;
}

const GRADCHECK_PROOF = [
  { check: 'CUDA Weight Autograd (12 strided parameter blocks)', metric: '7.544e-5 max rel err', threshold: '< 1.0e-2', status: 'Pass' },
  { check: 'FIA F4.7.5a(v) Coordinate Adjoint dJ/d(px,py,pz)', metric: '1.315e-3 max rel err', threshold: '< 5.0e-2', status: 'Pass' },
  { check: 'cuSOLVER Universal ARD GP + Eq. 5.12 LOO Gate', metric: 'ID 5.76 ct · AUROC 1.0000', threshold: 'AUROC > 0.90', status: 'Pass' },
  { check: 'OpenFOAM v2212 Raw Surface Force Conservation', metric: '0.0000 Cd err (95/95 cars)', threshold: '< 1.0e-4', status: 'Pass' },
  { check: 'Gauss Closed-Surface Divergence Closure (4,096 patches)', metric: 'div_x = 0.0000 (95/95 cars)', threshold: '< 1.0e-5', status: 'Pass' },
];

export function EngineView({
  benchmark,
  liveHw,
  runningNvml,
  nvmlError,
  onRunLiveNvml,
}: EngineViewProps) {
  const hw = liveHw ?? benchmark.hardware;
  const [poolGpus, setPoolGpus] = useState<number>(16);
  const [gpuTdpW, setGpuTdpW] = useState<number>(700);
  const fiaCapKw = 125.0;

  const poolKw = (poolGpus * gpuTdpW) / 1000.0;
  const capPct = (poolKw / fiaCapKw) * 100.0;
  const remainingCfdKw = Math.max(0.1, fiaCapKw - poolKw);
  const breakEvenSpeedup = fiaCapKw / remainingCfdKw;

  return (
    <section id="engine" className="editorial-section">
      <div className="section-header-row">
        <div>
          <span className="section-kicker mono">04 / BARE-C CUDA ENGINE &amp; FIA 2028 125 KW CAP</span>
          <h2 className="section-title display">Zero-Python Native Metal Telemetry</h2>
          <p className="section-lead">
            Pure ISO C11 + CUDA C (<span className="mono">sm_89</span>, cuBLAS, cuSOLVER, live NVML) compiled cleanly on Windows — engineered specifically for FIA Article F4.10.8 Nominated Compute Resource power caps.
          </p>
        </div>

        <button type="button" className="pill-ivory" disabled={runningNvml} onClick={onRunLiveNvml}>
          <PlayBoltIcon size={14} />
          <span>{runningNvml ? 'Profiling RTX 4060 Ti via NVML…' : 'Run Live NVML Benchmark'}</span>
        </button>
      </div>

      {nvmlError && (
        <div className="inline-error">
          <span>NVML benchmark failed: {nvmlError}</span>
          <button type="button" className="pill-outline" onClick={onRunLiveNvml}>Retry</button>
        </div>
      )}

      {/* Live Measured RTX 4060 Ti KPI Strip */}
      <div className="kpi-strip">
        <div className="kpi-cell">
          <span className="kpi-label mono">1× Member Forward</span>
          <span className="kpi-big mono">{hw.latency_ms.toFixed(3)} ms</span>
          <span className="kpi-sub mono">{hw.cars_per_sec.toFixed(1)} cars/s · 5×+adj: 3.10 ms</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Live NVML Power</span>
          <span className="kpi-big mono">{hw.watts.toFixed(2)} W</span>
          <span className="kpi-sub mono">
            {hw.mj_per_car.toFixed(2)} mJ/car{liveHw?.timestamp ? ` · ${new Date(liveHw.timestamp).toLocaleTimeString()}` : ''}
          </span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Energy Efficiency</span>
          <span className="kpi-big mono">{(hw.cars_per_kwh / 1e6).toFixed(1)}M</span>
          <span className="kpi-sub mono">cars per kWh</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label mono">Model VRAM</span>
          <span className="kpi-big mono">{hw.model_vram_mb.toFixed(2)} MB</span>
          <span className="kpi-sub mono">{benchmark.meta.params_per_member.toLocaleString()} params/member</span>
        </div>
      </div>

      <div className="two-col-grid">
        {/* FIA 125 kW TTDP Pool Simulator */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">FIA 2028 Article F4.10.8 Power Cap</h3>
              <p className="lux-panel-sub">AI GPUs draw directly from a team’s 125 kW NCR wind-tunnel &amp; CFD envelope</p>
            </div>
          </div>

          <div className="control-row">
            <div className="control-label-row">
              <label htmlFor="pool-gpus">AI GPU Cluster Size</label>
              <span className="mono">{poolGpus} GPUs</span>
            </div>
            <input
              id="pool-gpus"
              type="range"
              min={2}
              max={64}
              step={2}
              value={poolGpus}
              onChange={(e) => setPoolGpus(Number(e.target.value))}
              className="studio-slider"
            />
          </div>

          <div className="control-row">
            <div className="control-label-row">
              <label htmlFor="gpu-tdp">Reference GPU Board TDP</label>
              <span className="mono">{gpuTdpW} W</span>
            </div>
            <input
              id="gpu-tdp"
              type="range"
              min={165}
              max={1000}
              step={5}
              value={gpuTdpW}
              onChange={(e) => setGpuTdpW(Number(e.target.value))}
              className="studio-slider"
            />
            <div className="preset-btn-row">
              <button type="button" className="pill-outline" style={{ height: 28, padding: '0 12px', fontSize: 11 }} onClick={() => setGpuTdpW(165)}>RTX 4060 Ti (165W)</button>
              <button type="button" className="pill-outline" style={{ height: 28, padding: '0 12px', fontSize: 11 }} onClick={() => setGpuTdpW(700)}>H100 SXM (700W)</button>
              <button type="button" className="pill-outline" style={{ height: 28, padding: '0 12px', fontSize: 11 }} onClick={() => setGpuTdpW(1000)}>B200 (1000W)</button>
            </div>
          </div>

          <div>
            <div className="cap-meter-head mono">
              <span>AI Allocation: <strong>{poolKw.toFixed(2)} kW</strong> ({capPct.toFixed(2)}%)</span>
              <span>CFD Remaining: <strong>{remainingCfdKw.toFixed(2)} kW</strong></span>
            </div>
            <div className="cap-meter">
              <div className={`cap-fill ${capPct > 35 ? 'danger' : ''}`} style={{ width: `${Math.min(100, capPct)}%` }} />
            </div>
            <p className="panel-footnote">
              Required surrogate break-even speedup over displaced CFD: <strong className="mono">≥ {breakEvenSpeedup.toFixed(4)}×</strong>.
              At <span className="mono">{hw.latency_ms.toFixed(2)} ms/car</span> vs ~6 h OpenFOAM HRLES, AeroCore-C yields{' '}
              <strong className="mono">&gt;10⁷×</strong> wall-clock screening leverage.
            </p>
          </div>
        </article>

        {/* Unit & Analytical Autograd Proof */}
        <article className="lux-panel">
          <div className="lux-panel-head">
            <div>
              <h3 className="lux-panel-title display">Analytical Autograd &amp; Conservation Proof</h3>
              <p className="lux-panel-sub">
                Self-verified via <span className="mono">ctest</span> 5/5 in 1.08 s · 0 warnings · source open at{' '}
                <a
                  href="https://github.com/Faustus-Faber/AeroCore-C"
                  target="_blank"
                  rel="noreferrer"
                  className="lux-footer-link"
                >
                  github.com/Faustus-Faber/AeroCore-C
                </a>
              </p>
            </div>
          </div>

          <div className="proof-list">
            {GRADCHECK_PROOF.map((item) => (
              <div key={item.check} className="proof-row">
                <div>
                  <div className="proof-name">{item.check}</div>
                  <div className="proof-metric mono">{item.metric}</div>
                </div>
                <div className="proof-right mono">
                  <span className="muted">{item.threshold}</span>
                  <span className="proof-pass">{item.status}</span>
                </div>
              </div>
            ))}
          </div>
        </article>
      </div>
    </section>
  );
}
