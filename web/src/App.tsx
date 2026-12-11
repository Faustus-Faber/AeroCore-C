import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AdjointObjective,
  BenchmarkPayload,
  CarSimulationPayload,
  ChassisMode,
  HardwareTelemetry,
  ThemeMode,
} from './types/aero';
import { fetchBenchmark, fetchCarSimulation, runLiveNvmlBenchmark } from './lib/api';
import { HeroWindTunnel } from './components/HeroWindTunnel';
import { FleetShowcase } from './components/FleetShowcase';
import { BenchmarksView } from './components/BenchmarksView';
import { OodView } from './components/OodView';
import { EngineView } from './components/EngineView';
import { SunMoonIcon } from './components/Icons';

const NAV_LINKS = [
  { id: 'tunnel', label: 'Wind Tunnel' },
  { id: 'fleet', label: 'Aero Fleet' },
  { id: 'benchmarks', label: 'Verification' },
  { id: 'ood', label: 'OOD & UQ' },
  { id: 'engine', label: 'Engine 125 kW' },
] as const;

export function App() {
  const [theme, setTheme] = useState<ThemeMode>('dark');
  const [activeNav, setActiveNav] = useState<string>('tunnel');
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);

  const [benchmark, setBenchmark] = useState<BenchmarkPayload | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);

  // Default to Flagship 2026 Formula 1 Single-Seater (run_501, live RTX 4060 Ti CUDA)!
  const [chassisMode, setChassisMode] = useState<ChassisMode>('f1_26');
  const [selectedRunId, setSelectedRunId] = useState<number>(501);
  const [lastDrivAerRunId, setLastDrivAerRunId] = useState<number>(350);
  const [morphMm, setMorphMm] = useState<number>(2.0);
  const [objective, setObjective] = useState<AdjointObjective>('drag_min');

  const [car, setCar] = useState<CarSimulationPayload | null>(null);
  const [loadingCar, setLoadingCar] = useState<boolean>(false);
  const [carError, setCarError] = useState<string | null>(null);

  const [liveHw, setLiveHw] = useState<HardwareTelemetry | null>(null);
  const [runningNvml, setRunningNvml] = useState<boolean>(false);
  const [nvmlError, setNvmlError] = useState<string | null>(null);

  const carAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  // Subtle scrollspy for the quiet architectural nav bar
  useEffect(() => {
    const ids = NAV_LINKS.map((n) => n.id);
    const onScroll = () => {
      const y = window.scrollY + 140;
      let cur = 'tunnel';
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el && el.offsetTop <= y) cur = id;
      }
      setActiveNav(cur);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const loadInitial = useCallback(() => {
    setBenchError(null);
    setCarError(null);
    setLoadingCar(true);
    const ac = new AbortController();
    carAbortRef.current?.abort();
    carAbortRef.current = ac;

    void Promise.all([
      fetchBenchmark(ac.signal)
        .then((b) => setBenchmark(b))
        .catch((err: unknown) => {
          if (!ac.signal.aborted) setBenchError(err instanceof Error ? err.message : String(err));
        }),
      fetchCarSimulation(501, 2.0, 'drag_min', false, ac.signal)
        .then((c) => setCar(c))
        .catch((err: unknown) => {
          if (!ac.signal.aborted) setCarError(err instanceof Error ? err.message : String(err));
        })
        .finally(() => {
          if (!ac.signal.aborted) setLoadingCar(false);
        }),
    ]);

    return () => ac.abort();
  }, []);

  useEffect(() => loadInitial(), [loadInitial]);

  const loadCar = useCallback(
    (runId: number, mm: number, obj: AdjointObjective, live: boolean) => {
      carAbortRef.current?.abort();
      const ac = new AbortController();
      carAbortRef.current = ac;

      setSelectedRunId(runId);
      setLoadingCar(true);
      setCarError(null);

      void fetchCarSimulation(runId, mm, obj, live, ac.signal)
        .then((data) => {
          if (!ac.signal.aborted) setCar(data);
        })
        .catch((err: unknown) => {
          if (!ac.signal.aborted) setCarError(err instanceof Error ? err.message : String(err));
        })
        .finally(() => {
          if (!ac.signal.aborted) setLoadingCar(false);
        });
    },
    [],
  );

  const handleSwitchChassis = useCallback(
    (next: ChassisMode) => {
      setChassisMode(next);
      if (next === 'f1_26') {
        loadCar(501, morphMm, objective, false);
      } else {
        loadCar(lastDrivAerRunId, morphMm, objective, false);
      }
    },
    [lastDrivAerRunId, loadCar, morphMm, objective],
  );

  const handleInspectF1 = useCallback(() => {
    setChassisMode('f1_26');
    loadCar(501, morphMm, objective, false);
  }, [loadCar, morphMm, objective]);

  const handleInspectDrivAer = useCallback(
    (runId: number) => {
      setChassisMode('drivaer');
      setLastDrivAerRunId(runId);
      loadCar(runId, morphMm, objective, false);
    },
    [loadCar, morphMm, objective],
  );

  const handleRunLiveCuda = useCallback(
    (runId: number, mm: number, obj: AdjointObjective) => {
      loadCar(runId, mm, obj, true);
    },
    [loadCar],
  );

  const handleRunLiveNvml = useCallback(() => {
    setRunningNvml(true);
    setNvmlError(null);
    void runLiveNvmlBenchmark()
      .then((hw) => setLiveHw(hw))
      .catch((err: unknown) => setNvmlError(err instanceof Error ? err.message : String(err)))
      .finally(() => setRunningNvml(false));
  }, []);

  return (
    <div className="site-frame">
      {/* Whisper-Quiet 68px Architectural Header */}
      <header className="lux-header">
        <div className="lux-header-inner">
          <a href="#tunnel" className="lux-brand">
            <span className="lux-brand-mark" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 22 22" fill="none">
                <path d="M3 16.5L11 4.5L19 16.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                <path d="M7.5 16.5L14.5 7.2" stroke="#C83226" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
            </span>
            <span className="lux-brand-word display">AEROCORE</span>
          </a>

          <nav className="lux-nav" aria-label="Primary Navigation">
            {NAV_LINKS.map((link) => (
              <a
                key={link.id}
                href={`#${link.id}`}
                className={`lux-nav-link ${activeNav === link.id ? 'active' : ''}`}
              >
                {link.label}
              </a>
            ))}
          </nav>

          <div className="lux-header-actions">
            <a
              href="https://github.com/Faustus-Faber/AeroCore-C"
              target="_blank"
              rel="noreferrer"
              className="pill-outline"
              style={{ textDecoration: 'none' }}
              title="Inspect Bare-C CUDA source, CMake tests & 50-car prediction ledger on GitHub"
            >
              <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
              </svg>
              <span>GitHub</span>
            </a>
            <button
              type="button"
              className="pill-icon-only"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              aria-label={theme === 'dark' ? 'Switch to Chalk Light mode' : 'Switch to Obsidian Dark mode'}
              title={theme === 'dark' ? 'Chalk Light' : 'Obsidian Dark'}
            >
              <SunMoonIcon dark={theme === 'dark'} size={15} />
            </button>
            <button
              type="button"
              className="pill-ivory"
              onClick={() => {
                setDrawerOpen(true);
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
            >
              Live Telemetry
            </button>
          </div>
        </div>
      </header>

      {/* Full-Height Swiss Architectural Margin-Rail Column */}
      <main className="editorial-rail">
        {benchError && !benchmark ? (
          <div className="state-center">
            <h1 className="display">Unable to connect to AeroCore-C CUDA bridge</h1>
            <p className="muted">{benchError}</p>
            <button type="button" className="pill-ivory" onClick={loadInitial}>
              Retry Connection
            </button>
          </div>
        ) : !benchmark ? (
          <div className="state-center">
            <div className="tunnel-spinner" />
            <p className="mono muted">Loading 95 real OpenFOAM HRLES cars &amp; 3D Wind Tunnel…</p>
          </div>
        ) : (
          <>
            <HeroWindTunnel
              benchmark={benchmark}
              car={car}
              chassisMode={chassisMode}
              selectedRunId={selectedRunId}
              loadingCar={loadingCar}
              carError={carError}
              morphMm={morphMm}
              objective={objective}
              drawerOpen={drawerOpen}
              onSetDrawerOpen={setDrawerOpen}
              onSwitchChassis={handleSwitchChassis}
              onSelectDrivAerCar={handleInspectDrivAer}
              onRunLiveCuda={handleRunLiveCuda}
              onChangeMorphMm={setMorphMm}
              onChangeObjective={setObjective}
            />

            <FleetShowcase
              benchmark={benchmark}
              activeRunId={selectedRunId}
              onInspectF1={handleInspectF1}
              onInspectDrivAer={handleInspectDrivAer}
            />

            <BenchmarksView benchmark={benchmark} onInspectCar={handleInspectDrivAer} />

            <OodView benchmark={benchmark} onInspectCar={handleInspectDrivAer} />

            <EngineView
              benchmark={benchmark}
              liveHw={liveHw}
              runningNvml={runningNvml}
              nvmlError={nvmlError}
              onRunLiveNvml={handleRunLiveNvml}
            />

            <footer className="lux-footer mono">
              <div className="lux-footer-author">
                <span>
                  Developed by{' '}
                  <a
                    href="https://github.com/Faustus-Faber"
                    target="_blank"
                    rel="noreferrer"
                    className="lux-footer-link"
                  >
                    Farhan Zarif (@Faustus-Faber)
                  </a>
                </span>
                <span className="muted">·</span>
                <a
                  href="https://github.com/Faustus-Faber/AeroCore-C"
                  target="_blank"
                  rel="noreferrer"
                  className="lux-footer-link"
                >
                  github.com/Faustus-Faber/AeroCore-C
                </a>
                <span className="muted">·</span>
                <a href="/data/benchmark.json" target="_blank" rel="noreferrer" className="lux-footer-link">
                  Raw Audit JSON
                </a>
              </div>
              <span>F1-26 MESH: QVIST_DESIGNS (CC BY 4.0) · BARE ISO C11 + CUDA SM_89 · ZERO PYTHON</span>
            </footer>
          </>
        )}
      </main>
    </div>
  );
}
