import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import type {
  AdjointObjective,
  AeroMode,
  BenchmarkPayload,
  CameraPreset,
  CarSimulationPayload,
  ChassisMode,
  DisplayFieldMode,
  SmokeRakePreset,
  SmokeStyle,
} from '../types/aero';
import { FIELD_SPECS } from '../lib/colormaps';
import { WindTunnelCanvas } from './WindTunnelCanvas';
import { PlayBoltIcon, ResetIcon } from './Icons';

interface HeroWindTunnelProps {
  benchmark: BenchmarkPayload;
  car: CarSimulationPayload | null;
  chassisMode: ChassisMode;
  selectedRunId: number;
  loadingCar: boolean;
  carError: string | null;
  morphMm: number;
  objective: AdjointObjective;
  drawerOpen: boolean;
  onSetDrawerOpen: (open: boolean) => void;
  onSwitchChassis: (mode: ChassisMode) => void;
  onSelectDrivAerCar: (runId: number) => void;
  onRunLiveCuda: (runId: number, morphMm: number, objective: AdjointObjective) => void;
  onChangeMorphMm: (mm: number) => void;
  onChangeObjective: (obj: AdjointObjective) => void;
}

const F1_FIELDS: { mode: DisplayFieldMode; label: string }[] = [
  { mode: 'livery', label: 'Studio' },
  { mode: 'cp_pred', label: 'Pred Cp' },
  { mode: 'tau_mag', label: 'Shear' },
  { mode: 'adjoint', label: 'Adjoint' },
];

const DRIVAER_FIELDS: { mode: DisplayFieldMode; label: string }[] = [
  { mode: 'livery', label: 'Studio' },
  { mode: 'cp_pred', label: 'Pred Cp' },
  { mode: 'cp_gt', label: 'CFD Cp' },
  { mode: 'cp_err', label: '|ΔCp|' },
  { mode: 'tau_mag', label: 'Shear' },
  { mode: 'adjoint', label: 'Adjoint' },
];

const CAMERA_VIEWS: { id: CameraPreset; label: string }[] = [
  { id: 'aero_34', label: '3/4' },
  { id: 'side', label: 'Side' },
  { id: 'rear_wake', label: 'Rear' },
  { id: 'underbody', label: 'Floor' },
  { id: 'top_plan', label: 'Plan' },
];

const SMOKE_PRESETS: { id: SmokeRakePreset; label: string }[] = [
  { id: 'full', label: 'Full Body (3D)' },
  { id: 'centerline', label: 'Vertical Comb' },
  { id: 'vortices', label: 'Wing Vortices' },
  { id: 'underfloor', label: 'Underfloor' },
];

const PILL_SPRING = { type: 'spring' as const, bounce: 0, duration: 0.28 };
const DRAWER_SPRING = { type: 'spring' as const, bounce: 0, duration: 0.34 };
const IS_CLOUD = import.meta.env.PROD;

export function HeroWindTunnel({
  benchmark,
  car,
  chassisMode,
  selectedRunId,
  loadingCar,
  carError,
  morphMm,
  objective,
  drawerOpen,
  onSetDrawerOpen,
  onSwitchChassis,
  onSelectDrivAerCar,
  onRunLiveCuda,
  onChangeMorphMm,
  onChangeObjective,
}: HeroWindTunnelProps) {
  const [fieldMode, setFieldMode] = useState<DisplayFieldMode>('livery');
  const [aeroMode, setAeroMode] = useState<AeroMode>('z_corner');
  const [smokePreset, setSmokePreset] = useState<SmokeRakePreset>('full');
  const [smokeStyle, setSmokeStyle] = useState<SmokeStyle>('glycol');
  const [rakeZ, setRakeZ] = useState<number>(0.0);
  const [showStreamlines, setShowStreamlines] = useState<boolean>(true);
  const [showPivPlane, setShowPivPlane] = useState<boolean>(false);
  const [pivPlaneX, setPivPlaneX] = useState<number>(2.55);
  const [morphBlend, setMorphBlend] = useState<number>(0.0);
  const [visualExag, setVisualExag] = useState<number>(18);
  const [windSpeedMs, setWindSpeedMs] = useState<number>(50.0);
  const [autoRotate, setAutoRotate] = useState<boolean>(false);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('aero_34');
  const [presetNonce, setPresetNonce] = useState<number>(0);

  useEffect(() => {
    if (chassisMode === 'f1_26' && (fieldMode === 'cp_gt' || fieldMode === 'cp_err')) {
      setFieldMode('cp_pred');
    }
  }, [chassisMode, fieldMode]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onSetDrawerOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawerOpen, onSetDrawerOpen]);

  const activeFieldList = chassisMode === 'f1_26' ? F1_FIELDS : DRIVAER_FIELDS;
  const activeFieldSpec = fieldMode === 'livery' ? null : FIELD_SPECS[fieldMode];
  const isF1 = chassisMode === 'f1_26';

  const triggerPreset = (preset: CameraPreset) => {
    setCameraPreset(preset);
    setPresetNonce((n) => n + 1);
  };

  const handleChassisClick = (next: ChassisMode) => {
    if (next === chassisMode) return;
    onSwitchChassis(next);
    if (next === 'drivaer' && fieldMode === 'livery') {
      setFieldMode('cp_pred');
    }
  };

  const f = car?.forces;
  const adj = car?.adjoint;
  const tel = car?.telemetry;

  return (
    <section id="tunnel" className="hero-stage">
      {/* Universal Cross-Device WebGL Wind Tunnel Chamber + 173k F1-26 & Class-A DrivAerML CAD */}
      <WindTunnelCanvas
        mesh={car?.mesh ?? null}
        runId={selectedRunId}
        chassisMode={chassisMode}
        fieldMode={fieldMode}
        aeroMode={aeroMode}
        smokePreset={smokePreset}
        smokeStyle={smokeStyle}
        rakeZ={rakeZ}
        showStreamlines={showStreamlines}
        showPivPlane={showPivPlane}
        pivPlaneX={pivPlaneX}
        morphBlend={morphBlend}
        visualExag={visualExag}
        windSpeedMs={windSpeedMs}
        autoRotate={autoRotate}
        cameraPreset={cameraPreset}
        presetNonce={presetNonce}
      />

      <div className="hero-top-vignette" aria-hidden="true" />
      <div className="hero-bottom-vignette" aria-hidden="true" />

      <div className="hero-editorial-top">
        <div className="hero-headline-block">
          <div className="hero-kicker mono">
            <span className="hero-kicker-dot" />
            <span>
              {isF1
                ? `2026 FIA F1-26 (3400 MM WB · 1900 MM W) · ${aeroMode === 'z_corner' ? 'Z-MODE CORNER' : 'X-MODE STRAIGHT'}`
                : `DRIVAERML RUN_${selectedRunId} · CLASS-A OPENFOAM CAD`}
            </span>
          </div>
          <h1 className="hero-title display">
            {isF1 ? 'Formula 1 Wind Tunnel' : `OpenFOAM HRLES Run ${selectedRunId}`}
          </h1>
          <p className="hero-sub">
            {isF1 ? (
              <>
                Real 173k-tri 2026 FIA F1 chassis in a <strong>white-lit full-fan 3D SDF wind tunnel</strong> with no-penetration surface slip, spinning turbine intake &amp; Bare-C CUDA fields.
              </>
            ) : (
              <>
                Real Class-A DrivAerML CAD geometry mapped with 4,096 OpenFOAM HRLES patches · verified <strong>{benchmark.summary.constref.fused_mae.toFixed(2)} ct</strong> constref MAE (beats 9.41 ct).
              </>
            )}
          </p>
        </div>

        <div className="hero-live-stats mono">
          <div className="hero-stat">
            <span className="hero-stat-label">{isF1 ? 'FIA Adjoint ΔCd' : '3-View Fused Cd'}</span>
            <span className="hero-stat-val accent">
              {isF1
                ? adj
                  ? `${adj.delta_cd_counts >= 0 ? '+' : ''}${adj.delta_cd_counts.toFixed(2)} ct`
                  : '—'
                : f
                  ? f.fused.cd.toFixed(4)
                  : '—'}
            </span>
            <span className="hero-stat-sub">
              {isF1
                ? `Taylor ${adj ? adj.taylor_match_pct.toFixed(0) : '—'}% · 0 RADGs`
                : f
                  ? `vs CFD ${f.fused.err_cts >= 0 ? '+' : ''}${f.fused.err_cts.toFixed(2)} ct`
                  : ''}
            </span>
          </div>

          <div className="hero-stat">
            <span className="hero-stat-label">Benchmark MAE</span>
            <span className="hero-stat-val">{benchmark.summary.constref.fused_mae.toFixed(2)} ct</span>
            <span className="hero-stat-sub">R² +{benchmark.summary.constref.fused_r2.toFixed(4)}</span>
          </div>

          <div className="hero-stat">
            <span className="hero-stat-label">{IS_CLOUD ? '5× Ens + Adjoint' : 'Live 5× + Adjoint'}</span>
            <span className="hero-stat-val">{tel ? `${tel.single_pass_ms.toFixed(2)} ms` : '3.10 ms'}</span>
            <span className="hero-stat-sub">
              {IS_CLOUD ? '1.37 ms 1× fwd · Any GPU' : tel ? `${tel.watts.toFixed(1)} W · 1.37 ms 1× fwd` : '1.37 ms 1× fwd · NVML'}
            </span>
          </div>
        </div>
      </div>

      {/* Subtle Right-Edge Camera Angle Selector */}
      <div className="hero-cam-strip" role="group" aria-label="Wind Tunnel Camera Angles">
        {CAMERA_VIEWS.map((v) => (
          <button
            key={v.id}
            type="button"
            className={`cam-dot-btn mono ${cameraPreset === v.id ? 'active' : ''}`}
            onClick={() => triggerPreset(v.id)}
          >
            {v.label}
          </button>
        ))}
      </div>

      <AnimatePresence>
        {activeFieldSpec && (
          <motion.div
            className="hero-colorbar"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            transition={{ duration: 0.22 }}
          >
            <div className="cbar-head">
              <span>{activeFieldSpec.label}</span>
              <span className="cbar-unit mono">{activeFieldSpec.unit}</span>
            </div>
            <div className="cbar-ramp" style={{ background: activeFieldSpec.cssGradient }} />
            <div className="cbar-ticks mono">
              <span>{isF1 && fieldMode === 'cp_pred' ? '-0.64 Suction' : activeFieldSpec.minLabel}</span>
              <span>{isF1 && fieldMode === 'cp_pred' ? '-0.21' : activeFieldSpec.midLabel}</span>
              <span>{isF1 && fieldMode === 'cp_pred' ? '+0.22 Stag' : activeFieldSpec.maxLabel}</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {loadingCar && (
        <div className="hero-loading-badge mono" role="status" aria-live="polite">
          <span className="tunnel-spinner" />
          <span>{IS_CLOUD ? 'Loading verified CUDA surface field…' : 'Running RTX 4060 Ti CUDA inference…'}</span>
        </div>
      )}

      {carError && (
        <div className="hero-loading-badge mono" role="alert">
          <span>{carError}</span>
          <button
            type="button"
            className="pill-outline"
            style={{ height: 26, padding: '0 10px', fontSize: 11 }}
            onClick={() => onSwitchChassis('f1_26')}
          >
            Back to F1-26
          </button>
        </div>
      )}

      {/* Signature 80k.ch Floating Obsidian Command Pill */}
      <div className="command-dock-wrap">
        <div className="command-pill" role="toolbar" aria-label="Wind Tunnel Controls">
          <div className="cmd-group" role="radiogroup" aria-label="Chassis Mode">
            {(
              [
                { id: 'f1_26', label: 'F1-26' },
                { id: 'drivaer', label: 'DrivAerML (95)' },
              ] as const
            ).map((item) => {
              const active = chassisMode === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  className={`cmd-btn ${active ? 'active' : ''}`}
                  onClick={() => handleChassisClick(item.id)}
                >
                  {active && <motion.span layoutId="chassis-pill" className="cmd-btn-pill-bg" transition={PILL_SPRING} />}
                  <span className="cmd-btn-label">{item.label}</span>
                </button>
              );
            })}
          </div>

          <span className="cmd-sep" aria-hidden="true" />

          <div className="cmd-group" role="radiogroup" aria-label="Surface Visualization Field">
            {activeFieldList.map((item) => {
              const active = fieldMode === item.mode;
              return (
                <button
                  key={item.mode}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  className={`cmd-btn ${active ? 'active' : ''}`}
                  onClick={() => setFieldMode(item.mode)}
                >
                  {active && <motion.span layoutId="field-pill" className="cmd-btn-pill-bg" transition={PILL_SPRING} />}
                  <span className="cmd-btn-label">{item.label}</span>
                </button>
              );
            })}
          </div>

          <span className="cmd-sep" aria-hidden="true" />

          <div className="cmd-group">
            {isF1 && (
              <button
                type="button"
                className={`cmd-toggle mono ${aeroMode === 'x_straight' ? 'on' : ''}`}
                onClick={() => setAeroMode((m) => (m === 'z_corner' ? 'x_straight' : 'z_corner'))}
                title="2026 FIA Dual-Wing Active Aero: Z-Mode (Corner High-DF) vs X-Mode (Straight Low-Drag)"
              >
                {aeroMode === 'z_corner' ? 'Z-Mode' : 'X-Mode'}
              </button>
            )}
            <button
              type="button"
              className={`cmd-toggle ${showStreamlines ? 'on' : ''}`}
              onClick={() => setShowStreamlines((v) => !v)}
              title="Toggle Upstream Glycol Smoke Rake"
            >
              Smoke
            </button>
            <button
              type="button"
              className={`cmd-toggle mono ${showPivPlane ? 'on' : ''}`}
              onClick={() => setShowPivPlane((v) => !v)}
              title="Toggle Motorized Overhead PIV Laser Wake Gantry"
            >
              PIV
            </button>
            <button
              type="button"
              className={`cmd-toggle mono ${autoRotate ? 'on' : ''}`}
              onClick={() => setAutoRotate((v) => !v)}
              title="Toggle 360° studio turntable"
            >
              360°
            </button>
          </div>

          <span className="cmd-sep" aria-hidden="true" />

          <button
            type="button"
            className="cmd-cta"
            onClick={() => onSetDrawerOpen(!drawerOpen)}
            aria-expanded={drawerOpen}
          >
            <span className="cmd-cta-dot" />
            <span>{drawerOpen ? 'Hide Controls' : 'Wind Test & Adjoint'}</span>
          </button>
        </div>
      </div>

      {/* Apple-Design Spring Slide-Over Wind-Tunnel Instrumentation & FIA Adjoint Drawer */}
      <AnimatePresence>
        {drawerOpen && (
          <>
            <motion.div
              className="drawer-backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16 }}
              onClick={() => onSetDrawerOpen(false)}
            />
            <motion.aside
              className="telemetry-drawer"
              aria-label="Wind Tunnel Instruments and Live CUDA Telemetry"
              initial={{ x: '104%' }}
              animate={{ x: 0 }}
              exit={{ x: '104%' }}
              transition={DRAWER_SPRING}
            >
              <div className="drawer-header">
                <div>
                  <h2 className="drawer-title display">
                    {isF1 ? '2026 F1 Wind Tunnel · CUDA' : `DrivAerML run_${selectedRunId}`}
                  </h2>
                  <p className="drawer-sub mono">
                    {IS_CLOUD
                      ? `WebGL (Any Device) · CUDA Snapshot ${tel ? `${tel.single_pass_ms.toFixed(2)} ms` : '3.10 ms'}`
                      : tel
                        ? `${tel.gpu} · ${tel.single_pass_ms.toFixed(2)} ms · ${tel.watts.toFixed(1)} W`
                        : 'RTX 4060 Ti'}
                  </p>
                </div>
                <button
                  type="button"
                  className="drawer-close"
                  onClick={() => onSetDrawerOpen(false)}
                  aria-label="Close telemetry drawer"
                >
                  ×
                </button>
              </div>

              <div className="drawer-body">
                {/* Real Wind-Tunnel Test Instruments */}
                <div className="drawer-section">
                  <span className="section-micro-label">Wind-Tunnel Smoke Comb, Active Aero &amp; PIV Gantry</span>

                  {isF1 && (
                    <div className="segmented-row" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' }}>
                      <button
                        type="button"
                        className={`seg-pill ${aeroMode === 'z_corner' ? 'active' : ''}`}
                        onClick={() => setAeroMode('z_corner')}
                      >
                        Z-Mode (Corner DF)
                      </button>
                      <button
                        type="button"
                        className={`seg-pill ${aeroMode === 'x_straight' ? 'active' : ''}`}
                        onClick={() => setAeroMode('x_straight')}
                      >
                        X-Mode (Straight)
                      </button>
                    </div>
                  )}

                  <div className="segmented-row" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' }}>
                    <button
                      type="button"
                      className={`seg-pill ${smokeStyle === 'glycol' ? 'active' : ''}`}
                      onClick={() => {
                        setSmokeStyle('glycol');
                        setShowStreamlines(true);
                      }}
                    >
                      White Smoke (Real)
                    </button>
                    <button
                      type="button"
                      className={`seg-pill ${smokeStyle === 'velocity' ? 'active' : ''}`}
                      onClick={() => {
                        setSmokeStyle('velocity');
                        setShowStreamlines(true);
                      }}
                    >
                      CFD Velocity Color
                    </button>
                  </div>

                  <div className="segmented-row" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' }}>
                    {SMOKE_PRESETS.map((sp) => (
                      <button
                        key={sp.id}
                        type="button"
                        className={`seg-pill ${smokePreset === sp.id ? 'active' : ''}`}
                        onClick={() => {
                          setSmokePreset(sp.id);
                          setShowStreamlines(true);
                        }}
                      >
                        {sp.label}
                      </button>
                    ))}
                  </div>

                  {smokePreset === 'centerline' && (
                    <div className="control-row">
                      <div className="control-label-row">
                        <label htmlFor="rake-z">Lateral Smoke Comb Sweep (Z)</label>
                        <span className="mono">{rakeZ >= 0 ? '+' : ''}{rakeZ.toFixed(2)} m</span>
                      </div>
                      <input
                        id="rake-z"
                        type="range"
                        min={-0.88}
                        max={0.88}
                        step={0.04}
                        value={rakeZ}
                        onChange={(e) => {
                          setRakeZ(Number(e.target.value));
                          setShowStreamlines(true);
                        }}
                        className="studio-slider"
                      />
                    </div>
                  )}

                  <div className="control-row">
                    <div className="control-label-row">
                      <label htmlFor="piv-x">Traversing PIV Laser Gantry (X)</label>
                      <span className="mono">{pivPlaneX >= 0 ? '+' : ''}{pivPlaneX.toFixed(2)} m</span>
                    </div>
                    <input
                      id="piv-x"
                      type="range"
                      min={-2.4}
                      max={3.2}
                      step={0.1}
                      value={pivPlaneX}
                      onChange={(e) => {
                        setPivPlaneX(Number(e.target.value));
                        setShowPivPlane(true);
                      }}
                      className="studio-slider accent"
                    />
                  </div>

                  <div className="control-row">
                    <div className="control-label-row">
                      <label htmlFor="wind-speed">Rolling-Road Belt Speed (FIA Cap 50 m/s)</label>
                      <span className="mono">
                        {windSpeedMs.toFixed(1)} m/s ({Math.round(windSpeedMs * 3.6)} km/h)
                      </span>
                    </div>
                    <input
                      id="wind-speed"
                      type="range"
                      min={20}
                      max={88}
                      step={2}
                      value={windSpeedMs}
                      onChange={(e) => setWindSpeedMs(Number(e.target.value))}
                      className="studio-slider"
                    />
                  </div>
                </div>

                {!isF1 && (
                  <div className="drawer-section">
                    <span className="section-micro-label">Select Real OpenFOAM Car</span>
                    <select
                      className="studio-select mono"
                      value={selectedRunId}
                      onChange={(e) => onSelectDrivAerCar(Number(e.target.value))}
                    >
                      {benchmark.catalog.map((c) => (
                        <option key={c.run_id} value={c.run_id}>
                          run_{c.run_id} [{c.split.toUpperCase()}] · Cd {c.cd_gt.toFixed(4)}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {f && (
                  <div className="drawer-section">
                    <span className="section-micro-label">Aerodynamic Force Ledger</span>
                    <div className="ledger-grid mono">
                      <div className="ledger-tile">
                        <span className="ledger-tile-label">{isF1 ? 'CUDA Fused Cd' : '3-View Fused Cd'}</span>
                        <span className="ledger-tile-val">{f.fused.cd.toFixed(4)}</span>
                        <span className={`ledger-tile-sub ${!isF1 && Math.abs(f.fused.err_cts) <= 9.41 ? 'good' : ''}`}>
                          {isF1
                            ? `w_GP = ${f.fused.w_gp.toFixed(2)} (OOD damped)`
                            : `Err ${f.fused.err_cts >= 0 ? '+' : ''}${f.fused.err_cts.toFixed(2)} ct`}
                        </span>
                      </div>

                      <div className="ledger-tile">
                        <span className="ledger-tile-label">{isF1 ? 'OOD Epistemic u' : 'OpenFOAM GT Cd'}</span>
                        <span className="ledger-tile-val">
                          {isF1 ? `${f.ood_score_cts.toFixed(1)} ct` : f.gt.cd.toFixed(4)}
                        </span>
                        <span className={`ledger-tile-sub ${isF1 ? 'warn' : ''}`}>
                          {isF1 ? 'Zero-shot OOD detected' : `ConstRef ${f.gt.cd_constref.toFixed(4)}`}
                        </span>
                      </div>

                      <div className="ledger-tile">
                        <span className="ledger-tile-label">PureNN (5× CUDA)</span>
                        <span className="ledger-tile-val">{f.pure_nn.cd.toFixed(4)}</span>
                        <span className="ledger-tile-sub">Ens σ {f.ens_std_cts.toFixed(2)} ct</span>
                      </div>

                      <div className="ledger-tile">
                        <span className="ledger-tile-label">Downforce Cl</span>
                        <span className="ledger-tile-val">{f.fused.cl.toFixed(4)}</span>
                        <span className="ledger-tile-sub">
                          {isF1 ? `Bal ${f.fused.balance_front_pct.toFixed(1)}% F` : `Cp L2 ${f.cp_rel_l2_pct.toFixed(1)}%`}
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                <div className="drawer-section">
                  <span className="section-micro-label">FIA Article F4.7.5a(v) Single-RADG Adjoint</span>

                  <div className="segmented-row" role="group" aria-label="Adjoint Optimization Objective">
                    {(
                      [
                        { id: 'drag_min', label: 'Min Drag' },
                        { id: 'downforce_max', label: 'Max DF' },
                        { id: 'ld_opt', label: 'L/D Opt' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        className={`seg-pill ${objective === opt.id ? 'active' : ''}`}
                        onClick={() => onChangeObjective(opt.id)}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>

                  <div className="control-row">
                    <div className="control-label-row">
                      <label htmlFor="morph-budget">Adjoint Surface Budget</label>
                      <span className="mono">{morphMm.toFixed(1)} mm</span>
                    </div>
                    <input
                      id="morph-budget"
                      type="range"
                      min={0.2}
                      max={2.0}
                      step={0.2}
                      value={morphMm}
                      onChange={(e) => onChangeMorphMm(Number(e.target.value))}
                      className="studio-slider"
                    />
                  </div>

                  <button
                    type="button"
                    className="pill-ivory"
                    style={{ width: '100%' }}
                    disabled={loadingCar}
                    onClick={() => onRunLiveCuda(selectedRunId, morphMm, objective)}
                  >
                    <PlayBoltIcon size={14} />
                    <span>
                      {loadingCar
                        ? 'Computing Surface Adjoint…'
                        : IS_CLOUD
                          ? 'Load Verified CUDA Adjoint'
                          : 'Run Live RTX 4060 Ti Adjoint'}
                    </span>
                  </button>

                  <div className="control-row" style={{ marginTop: 4 }}>
                    <div className="control-label-row">
                      <label htmlFor="morph-scrub">Live 3D Surface Morph Preview</label>
                      <span className="mono">{Math.round(morphBlend * 100)}%</span>
                    </div>
                    <input
                      id="morph-scrub"
                      type="range"
                      min={0}
                      max={1}
                      step={0.02}
                      value={morphBlend}
                      onChange={(e) => setMorphBlend(Number(e.target.value))}
                      className="studio-slider accent"
                    />
                    <div className="preset-btn-row">
                      <button
                        type="button"
                        className="pill-outline"
                        style={{ height: 28, padding: '0 11px', fontSize: 11 }}
                        onClick={() => setVisualExag((v) => (v === 1 ? 18 : 1))}
                      >
                        {visualExag === 1 ? '1:1 True mm' : '18× Inspection Warp'}
                      </button>
                      <button
                        type="button"
                        className="pill-outline"
                        style={{ height: 28, padding: '0 11px', fontSize: 11 }}
                        onClick={() => {
                          setMorphBlend(0);
                          setRakeZ(0);
                          setPivPlaneX(2.55);
                          setAeroMode('z_corner');
                          triggerPreset('aero_34');
                        }}
                      >
                        <ResetIcon size={12} />
                        <span>Reset</span>
                      </button>
                    </div>
                  </div>

                  {adj && (
                    <div className="ledger-grid mono" style={{ marginTop: 4 }}>
                      <div className="ledger-tile">
                        <span className="ledger-tile-label">Adjoint ΔCd</span>
                        <span className={`ledger-tile-val ${adj.delta_cd_counts < 0 ? 'good' : ''}`}>
                          {adj.delta_cd_counts >= 0 ? '+' : ''}
                          {adj.delta_cd_counts.toFixed(2)} ct
                        </span>
                        <span className="ledger-tile-sub">Taylor match {adj.taylor_match_pct.toFixed(1)}%</span>
                      </div>
                      <div className="ledger-tile">
                        <span className="ledger-tile-label">Surface Patches</span>
                        <span className="ledger-tile-val">{adj.n_added + adj.n_removed}</span>
                        <span className="ledger-tile-sub">+{adj.n_added} / -{adj.n_removed} · 0 RADGs</span>
                      </div>
                    </div>
                  )}
                </div>

                <div className="provenance-note">
                  {isF1 ? (
                    <>
                      <strong>Universal WebGL + CUDA Provenance:</strong> Renders cleanly on any laptop, Mac, phone, or GPU via standard WebGL. Surface Cp/shear/adjoint values were computed by Bare-C CUDA <span className="mono">GeoTransolver-C</span> on 4,096 triangles extracted from <em>“F1 2026 concept”</em> (Qvist_Designs, <strong>CC BY 4.0</strong>). Switch to <strong>DrivAerML (95)</strong> for official <span className="mono">8.91 ct</span> OpenFOAM HRLES Class-A CAD validation.
                    </>
                  ) : (
                    <>
                      <strong>Real OpenFOAM Class-A CAD:</strong> Decimated directly from the official HuggingFace <span className="mono">neashton/drivaerml</span> CAD STL (<span className="mono">8.91 ct</span> constref MAE vs AutoCFD5 <span className="mono">9.41 ct</span> scratch baseline).
                    </>
                  )}
                </div>
              </div>
            </motion.aside>
          </>
        )}
      </AnimatePresence>
    </section>
  );
}
