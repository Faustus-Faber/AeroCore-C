import { useRef, useState } from 'react';
import type { BenchmarkPayload } from '../types/aero';

interface FleetShowcaseProps {
  benchmark: BenchmarkPayload;
  activeRunId: number;
  onInspectF1: () => void;
  onInspectDrivAer: (runId: number) => void;
}

// High-craft architectural studio profile illustrations that break cleanly above card top borders (80k.ch signature!)
function F1CardIllustration({ id }: { id: string }) {
  return (
    <svg viewBox="0 0 340 132" width="100%" height="100%" aria-hidden="true">
      <defs>
        <linearGradient id={`f1Body-${id}`} x1="0" y1="0" x2="1" y2="0.4">
          <stop offset="0%" stopColor="#32373E" />
          <stop offset="45%" stopColor="#1E2228" />
          <stop offset="100%" stopColor="#121518" />
        </linearGradient>
        <linearGradient id={`f1Highlight-${id}`} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="#F4F5F2" stopOpacity="0.05" />
          <stop offset="48%" stopColor="#F4F5F2" stopOpacity="0.46" />
          <stop offset="100%" stopColor="#F4F5F2" stopOpacity="0.06" />
        </linearGradient>
        <radialGradient id={`shadow-${id}`} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#000000" stopOpacity="0.72" />
          <stop offset="100%" stopColor="#000000" stopOpacity="0" />
        </radialGradient>
      </defs>
      {/* Grounded soft obsidian contact shadow */}
      <ellipse cx="170" cy="116" rx="146" ry="10" fill={`url(#shadow-${id})`} />
      {/* Venturi carbon floor & rear diffuser */}
      <path d="M98 103 L266 103 L296 89 L292 98 L94 107 Z" fill="#111417" stroke="rgba(255,255,255,0.12)" strokeWidth="0.7" />
      {/* Sculpted 2026 F1 Monocoque, Nosecone, Roll-Hoop Airbox & Engine Cover */}
      <path
        d="M22 97 L58 87 L106 75 L154 71 L182 54 L208 51 L248 63 L288 79 L288 94 L242 99 L112 101 L42 101 Z"
        fill={`url(#f1Body-${id})`}
        stroke="rgba(255,255,255,0.18)"
        strokeWidth="0.9"
      />
      {/* Top studio softbox clearcoat catchlight along nose & engine spine */}
      <path d="M36 93 L108 75 L154 71 L183 55 L208 52 L254 66" fill="none" stroke={`url(#f1Highlight-${id})`} strokeWidth="2.1" strokeLinecap="round" />
      {/* Signature single racing-crimson spine pin & wing edge */}
      <path d="M56 89 L146 74 L248 69" fill="none" stroke="#C83226" strokeWidth="1.8" strokeLinecap="round" />
      {/* Broadcast T-Cam */}
      <path d="M189 53 L189 43 M182 43 L196 43" stroke="#C8CDD4" strokeWidth="2" strokeLinecap="round" />
      {/* Titanium Halo + Helmet */}
      <circle cx="163" cy="67" r="7.5" fill="#E8EAE6" />
      <path d="M158 65 L166 65 L167 68 L158 68 Z" fill="#101318" />
      <path d="M138 73 Q162 56 184 63" fill="none" stroke="#535A64" strokeWidth="3.2" strokeLinecap="round" />
      {/* Multi-element Front Wing */}
      <path d="M14 103 L52 98 L48 106 L12 108 Z" fill="#1B1F24" stroke="#C83226" strokeWidth="0.9" />
      {/* Dual-Plane Rear Wing + DRS Flap */}
      <path d="M276 50 L314 45 L318 68 L286 78 Z" fill="#181C21" stroke="rgba(255,255,255,0.22)" strokeWidth="0.8" />
      <path d="M286 50 L315 44" stroke="#C83226" strokeWidth="2.2" strokeLinecap="round" />
      {/* Front & Rear 18-inch F1 Slick Tires with subtle Crimson Sidewall Ring */}
      {[
        { cx: 78, cy: 92, r: 22 },
        { cx: 256, cy: 91, r: 23 },
      ].map((w) => (
        <g key={w.cx}>
          <circle cx={w.cx} cy={w.cy} r={w.r} fill="#141619" stroke="rgba(255,255,255,0.16)" strokeWidth="1" />
          <circle cx={w.cx} cy={w.cy} r={w.r - 5} fill="none" stroke="#C83226" strokeWidth="1.6" strokeDasharray="18 8" />
          <circle cx={w.cx} cy={w.cy} r={w.r - 9} fill="#20242B" stroke="rgba(255,255,255,0.22)" strokeWidth="0.8" />
          <circle cx={w.cx} cy={w.cy} r={3.2} fill="#C83226" />
        </g>
      ))}
    </svg>
  );
}

function DrivAerCardIllustration({ id, accentCp = false }: { id: string; accentCp?: boolean }) {
  return (
    <svg viewBox="0 0 340 132" width="100%" height="100%" aria-hidden="true">
      <defs>
        <linearGradient id={`daBody-${id}`} x1="0" y1="0" x2="1" y2="0.2">
          {accentCp ? (
            <>
              <stop offset="0%" stopColor="#C83226" stopOpacity="0.90" />
              <stop offset="28%" stopColor="#6D7A86" />
              <stop offset="62%" stopColor="#2663A8" />
              <stop offset="100%" stopColor="#1D2632" />
            </>
          ) : (
            <>
              <stop offset="0%" stopColor="#3B4148" />
              <stop offset="48%" stopColor="#23282E" />
              <stop offset="100%" stopColor="#15181C" />
            </>
          )}
        </linearGradient>
        <radialGradient id={`daShadow-${id}`} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#000000" stopOpacity="0.72" />
          <stop offset="100%" stopColor="#000000" stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx="170" cy="115" rx="142" ry="10" fill={`url(#daShadow-${id})`} />
      {/* Sculpted DrivAerML Fastback Wind-Tunnel Body */}
      <path
        d="M28 96 Q24 80 42 73 L96 66 Q134 40 184 39 Q230 39 272 64 L304 68 Q314 78 308 96 L282 101 L52 101 Z"
        fill={`url(#daBody-${id})`}
        stroke="rgba(255,255,255,0.20)"
        strokeWidth="0.95"
      />
      {/* Greenhouse window recess */}
      <path
        d="M112 65 Q142 46 184 46 Q216 46 248 64 Z"
        fill="#0F1317"
        stroke="rgba(255,255,255,0.16)"
        strokeWidth="0.8"
      />
      {/* Overhead studio softbox roofline highlight */}
      <path
        d="M44 73 L98 66 Q136 42 184 41 Q228 41 270 64"
        fill="none"
        stroke="rgba(244,245,242,0.45)"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      {/* Wheels */}
      {[84, 250].map((cx) => (
        <g key={cx}>
          <circle cx={cx} cy={95} r={20} fill="#121417" stroke="rgba(255,255,255,0.16)" strokeWidth="1" />
          <circle cx={cx} cy={95} r={12.5} fill="#21262D" stroke="rgba(255,255,255,0.22)" strokeWidth="0.8" />
          <circle cx={cx} cy={95} r={3.5} fill="#8D9290" />
        </g>
      ))}
    </svg>
  );
}

export function FleetShowcase({
  benchmark,
  activeRunId,
  onInspectF1,
  onInspectDrivAer,
}: FleetShowcaseProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [showAllCatalog, setShowAllCatalog] = useState<boolean>(false);

  const findTestCar = (id: number) => benchmark.test_cars.find((c) => c.run_id === id);

  const scrollTrack = (dir: -1 | 1) => {
    trackRef.current?.scrollBy({ left: dir * 394, behavior: 'smooth' });
  };

  // Curated showcase fleet: Flagship F1-26 + 5 real verified OpenFOAM HRLES DrivAerML cars
  const curated = [
    {
      key: 'f1_26',
      runId: 501,
      isF1: true,
      tag: '2026 FIA F1 · 173k-Tri + SDF + CUDA',
      tagCrimson: true,
      name: 'F1-26 Active Aero',
      sub: '3400 mm wheelbase · Z/X-Mode wings · universal WebGL + CUDA adjoint fields',
      specs: [
        { k: 'FIA Adjoint ΔCd', v: '-0.52 ct' },
        { k: 'CUDA Inference', v: '3.11 ms' },
        { k: 'OOD Novelty Flag', v: '78.9 ct' },
        { k: 'Extra RADGs', v: '0 (Exempt)' },
      ],
    },
    ...[
      { id: 350, tag: 'AutoCFD5 Test · Top Accuracy', sub: 'Lowest constref residual on unseen OpenFOAM test set', accentCp: true },
      { id: 11, tag: 'AutoCFD5 Test · FIA Adjoint', sub: 'Real 4,096-patch DrivAerML fastback reference showcase', accentCp: false },
      { id: 428, tag: 'AutoCFD5 Test · Low-Drag', sub: 'Streamlined rear diffuser & low-wake boundary regime', accentCp: true },
      { id: 19, tag: 'AutoCFD5 Test · Fastback', sub: 'Balanced front-rear pressure & wall-shear fidelity', accentCp: false },
      { id: 337, tag: 'OOD Split · Rear Separation', sub: 'Shifted backlight wake detachment regime (AUROC 0.90)', accentCp: true },
    ].map((item) => {
      const row = findTestCar(item.id);
      const errCts = row ? (row.cd_fus_cr - row.cd_gt_cr) * 1000 : 0;
      return {
        key: `run_${item.id}`,
        runId: item.id,
        isF1: false,
        tag: item.tag,
        tagCrimson: false,
        name: `DrivAerML run_${item.id}`,
        sub: item.sub,
        accentCp: item.accentCp,
        specs: [
          { k: 'ConstRef Cd', v: row ? row.cd_fus_cr.toFixed(4) : '—' },
          { k: 'vs OpenFOAM GT', v: row ? `${errCts >= 0 ? '+' : ''}${errCts.toFixed(2)} ct` : '—' },
          { k: 'Surface Cp L2', v: row ? `${row.cp_l2.toFixed(1)}%` : '—' },
          { k: 'Uncertainty u', v: row ? `${row.ood_u.toFixed(2)} ct` : '—' },
        ],
      };
    }),
  ];

  return (
    <section id="fleet" className="editorial-section">
      <div className="section-header-row">
        <div>
          <span className="section-kicker mono">01 / AERO FLEET SHOWCASE</span>
          <h2 className="section-title display">Featured Wind-Tunnel Chassis</h2>
          <p className="section-lead">
            Inspect our sculpted 2026 Formula 1 concept or switch straight into any of the{' '}
            <strong>{benchmark.meta.n_total_real} real OpenFOAM HRLES cars</strong> verified against AutoCFD5.
          </p>
        </div>

        <div className="fleet-controls">
          <button
            type="button"
            className="pill-outline"
            onClick={() => setShowAllCatalog((v) => !v)}
          >
            {showAllCatalog ? 'Hide 95-Car Index' : `Browse All ${benchmark.meta.n_total_real} Cars`}
          </button>
          <button
            type="button"
            className="carousel-arrow"
            onClick={() => scrollTrack(-1)}
            aria-label="Scroll fleet left"
          >
            ←
          </button>
          <button
            type="button"
            className="carousel-arrow"
            onClick={() => scrollTrack(1)}
            aria-label="Scroll fleet right"
          >
            →
          </button>
        </div>
      </div>

      {/* Horizontal Break-Out Carousel (Vehicles physically overlap card top edge!) */}
      <div className="fleet-track" ref={trackRef}>
        {curated.map((item) => {
          const isActive = activeRunId === item.runId;
          return (
            <article key={item.key} className={`fleet-card ${isActive ? 'active' : ''}`}>
              <div className="fleet-card-visual">
                {item.isF1 ? (
                  <F1CardIllustration id={item.key} />
                ) : (
                  <DrivAerCardIllustration id={item.key} accentCp={'accentCp' in item && Boolean(item.accentCp)} />
                )}
              </div>

              <div className="fleet-card-head">
                <div className="fleet-card-tag-row">
                  <span className={`fleet-card-tag mono ${item.tagCrimson ? 'crimson' : ''}`}>{item.tag}</span>
                  <span className="fleet-360-badge mono">360°</span>
                </div>
                <h3 className="fleet-card-name display">{item.name}</h3>
                <p className="fleet-card-sub">{item.sub}</p>
              </div>

              <div className="fleet-specs mono">
                {item.specs.map((s) => (
                  <div key={s.k} className="fleet-spec-item">
                    <span className="fleet-spec-k">{s.k}</span>
                    <span className="fleet-spec-v">{s.v}</span>
                  </div>
                ))}
              </div>

              <div className="fleet-card-actions">
                <button
                  type="button"
                  className="pill-ivory"
                  onClick={() => {
                    if (item.isF1) onInspectF1();
                    else onInspectDrivAer(item.runId);
                    window.scrollTo({ top: 0, behavior: 'smooth' });
                  }}
                >
                  {isActive ? 'Active in Wind Tunnel' : 'Inspect in 3D'}
                </button>
              </div>
            </article>
          );
        })}
      </div>

      {/* Expandable All-95 Real OpenFOAM Cars Selector */}
      {showAllCatalog && (
        <div className="catalog-strip">
          <div className="catalog-strip-head">
            <span className="section-micro-label">
              Complete 95-Car Real OpenFOAM HRLES Index (11 Train · 34 Val · 50 Test)
            </span>
            <span className="mono muted" style={{ fontSize: 11.5 }}>
              Click any run to inspect its verified OpenFOAM aerodynamic ledger &amp; 3D wind-tunnel model
            </span>
          </div>
          <div className="catalog-chips mono">
            {benchmark.catalog.map((c) => (
              <button
                key={c.run_id}
                type="button"
                className={`catalog-chip ${activeRunId === c.run_id ? 'active' : ''}`}
                onClick={() => {
                  onInspectDrivAer(c.run_id);
                  window.scrollTo({ top: 0, behavior: 'smooth' });
                }}
              >
                run_{c.run_id} · {c.split}
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
