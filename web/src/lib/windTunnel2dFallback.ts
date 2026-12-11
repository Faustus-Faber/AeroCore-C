import type {
  AeroMode,
  CarMeshData,
  ChassisMode,
  DisplayFieldMode,
  SmokeRakePreset,
  SmokeStyle,
} from '../types/aero';
import { FIELD_SPECS, sampleColormap } from './colormaps';
import { evaluateWindVelocity, type AeroSdfVolume } from './windTunnelPhysics';

// High-Craft Zero-GPU HTML5 2D Canvas Wind-Tunnel Fallback Engine:
// Automatically runs whenever WebGL 2 is unavailable (disabled hardware acceleration,
// old GPU drivers, RDP/VM, strict privacy browsers, mobile in-app WebViews, or headless browsers).
// Uses our EXACT 3D SDF evaluateWindVelocity() physics, live spinning 12-blade turbine fan,
// cool-white LED tunnel lighting, active Z/X-Mode wings, and real 4,096-patch CUDA Cp/Shear/Adjoint data!

export interface Fallback2DState {
  chassisMode: ChassisMode;
  fieldMode: DisplayFieldMode;
  aeroMode: AeroMode;
  smokePreset: SmokeRakePreset;
  smokeStyle: SmokeStyle;
  rakeZ: number;
  showStreamlines: boolean;
  showPivPlane: boolean;
  pivPlaneX: number;
  morphBlend: number;
  windSpeedMs: number;
  mesh: CarMeshData | null;
}

interface Stream2D {
  pts: [number, number, number, number][]; // [x, y, speed, wake]
  phase: number;
}

const _v1 = new Float32Array(5);
const _v2 = new Float32Array(5);
const _v3 = new Float32Array(5);
const _v4 = new Float32Array(5);

export function compute2DFallbackStreams(
  sdf: AeroSdfVolume | null,
  chassisMode: ChassisMode,
  aeroMode: AeroMode,
  preset: SmokeRakePreset,
): Stream2D[] {
  const x0 = -5.94;
  const ys: { y: number; z: number }[] = [];

  if (preset === 'underfloor') {
    for (let i = 0; i < 12; i++) {
      ys.push({ y: 0.06 + i * 0.022, z: (i % 3 - 1) * 0.32 });
    }
  } else if (preset === 'vortices') {
    const heights = [0.16, 0.24, 0.34, 0.50, 0.72, 0.84, 0.94, 1.25, 1.65];
    for (const y of heights) {
      ys.push({ y, z: 0.62 });
      ys.push({ y, z: 0.0 });
    }
  } else if (preset === 'centerline') {
    for (let i = 0; i < 20; i++) {
      ys.push({ y: 0.07 + (i / 19) * 2.55, z: 0.0 });
    }
  } else {
    // Full-fan 36 silky streamlines spanning from floor (0.07 m) all the way to top crown (2.80 m) of the giant fan!
    const nRows = 28;
    for (let i = 0; i < nRows; i++) {
      const y = 0.07 + (i / (nRows - 1)) * 2.74;
      ys.push({ y, z: 0.0 });
      // Add off-center sidepod/wheel streamlines in body height zone for rich 3D parallax feel!
      if (y < 1.05 && i % 2 === 0) {
        ys.push({ y: y + 0.03, z: 0.64 });
      }
    }
  }

  const STEPS = 112;
  const DS = 0.102;
  const out: Stream2D[] = [];

  for (let idx = 0; idx < ys.length; idx++) {
    let x = x0;
    let y = ys[idx]!.y;
    let z = ys[idx]!.z;
    const pts: [number, number, number, number][] = [];

    for (let s = 0; s < STEPS; s++) {
      evaluateWindVelocity(sdf, chassisMode, aeroMode, x, y, z, _v1);
      const sp = _v1[3]!;
      const wk = _v1[4]!;
      const i1 = 1.0 / (sp + 1e-5);
      const dx1 = _v1[0]! * i1, dy1 = _v1[1]! * i1, dz1 = _v1[2]! * i1;

      evaluateWindVelocity(sdf, chassisMode, aeroMode, x + 0.5 * DS * dx1, Math.max(0.03, y + 0.5 * DS * dy1), z + 0.5 * DS * dz1, _v2);
      const i2 = 1.0 / (_v2[3]! + 1e-5);
      const dx2 = _v2[0]! * i2, dy2 = _v2[1]! * i2, dz2 = _v2[2]! * i2;

      evaluateWindVelocity(sdf, chassisMode, aeroMode, x + 0.5 * DS * dx2, Math.max(0.03, y + 0.5 * DS * dy2), z + 0.5 * DS * dz2, _v3);
      const i3 = 1.0 / (_v3[3]! + 1e-5);
      const dx3 = _v3[0]! * i3, dy3 = _v3[1]! * i3, dz3 = _v3[2]! * i3;

      evaluateWindVelocity(sdf, chassisMode, aeroMode, x + DS * dx3, Math.max(0.03, y + DS * dy3), z + DS * dz3, _v4);
      const i4 = 1.0 / (_v4[3]! + 1e-5);
      const dx4 = _v4[0]! * i4, dy4 = _v4[1]! * i4, dz4 = _v4[2]! * i4;

      pts.push([x, y, sp, wk]);

      x += (DS / 6) * (dx1 + 2 * dx2 + 2 * dx3 + dx4);
      y = Math.max(0.03, y + (DS / 6) * (dy1 + 2 * dy2 + 2 * dy3 + dy4));
      z += (DS / 6) * (dz1 + 2 * dz2 + 2 * dz3 + dz4);
    }
    out.push({ pts, phase: (idx * 0.173) % 1.0 });
  }
  return out;
}

function velocityRgb(speed: number): string {
  const sNorm = Math.max(0, Math.min(1, (speed - 0.58) / 0.82));
  let r: number, g: number, b: number;
  if (sNorm < 0.28) {
    const t = sNorm / 0.28;
    r = 235 + (240 - 235) * t;
    g = 56 + (158 - 56) * t;
    b = 122 + (46 - 122) * t;
  } else if (sNorm < 0.56) {
    const t = (sNorm - 0.28) / 0.28;
    r = 240 + (194 - 240) * t;
    g = 158 + (214 - 158) * t;
    b = 46 + (56 - 46) * t;
  } else if (sNorm < 0.80) {
    const t = (sNorm - 0.56) / 0.24;
    r = 194 + (46 - 194) * t;
    g = 214 + (209 - 214) * t;
    b = 56 + (143 - 56) * t;
  } else {
    const t = (sNorm - 0.80) / 0.20;
    r = 46 + (41 - 46) * t;
    g = 209 + (194 - 209) * t;
    b = 143 + (240 - 143) * t;
  }
  return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
}

export function renderWindTunnel2DFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  state: Fallback2DState,
  streams: Stream2D[],
  simTime: number,
  fanAngle: number,
  wheelAngle: number,
) {
  ctx.save();
  ctx.clearRect(0, 0, w, h);

  // World-to-screen mapping: world X in [-7.1 .. +4.6], world Y in [-0.2 .. +3.6]
  const isPortrait = w < h * 0.9;
  const xMin = isPortrait ? -4.2 : -7.2;
  const xMax = isPortrait ? 3.5 : 4.6;
  const worldSpanX = xMax - xMin;
  const scale = w / worldSpanX;
  const floorScreenY = isPortrait ? h * 0.67 : h * 0.77;
  const toX = (wx: number) => (wx - xMin) * scale;
  const toY = (wy: number) => floorScreenY - wy * scale;

  // 1. Deep Obsidian Studio Outer Background
  ctx.fillStyle = '#0e1110';
  ctx.fillRect(0, 0, w, h);

  // 2. Cool-White Top-Lit Slotted Acoustic Back Wall (matching the 3D tunnel!)
  const ceilY = toY(3.45);
  const wallTopY = Math.max(0, ceilY);
  const wallH = Math.max(10, floorScreenY - wallTopY);

  const wallGrad = ctx.createLinearGradient(0, wallTopY, 0, floorScreenY);
  wallGrad.addColorStop(0, '#4f5d6b');
  wallGrad.addColorStop(0.28, '#2b343d');
  wallGrad.addColorStop(0.75, '#171d23');
  wallGrad.addColorStop(1, '#12161a');
  ctx.fillStyle = wallGrad;
  ctx.fillRect(0, wallTopY, w, wallH);

  // Diagonal acoustic wind-tunnel baffle louvers catching the cool-white top LED wash
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, wallTopY, w, wallH);
  ctx.clip();
  ctx.strokeStyle = 'rgba(220, 236, 255, 0.075)';
  ctx.lineWidth = Math.max(4, scale * 0.08);
  const stepPx = Math.max(16, scale * 0.28);
  for (let px = -wallH; px < w + wallH; px += stepPx) {
    ctx.beginPath();
    ctx.moveTo(px, wallTopY);
    ctx.lineTo(px + wallH * 0.85, floorScreenY);
    ctx.stroke();
  }

  // Dark anodized structural portal columns
  ctx.fillStyle = 'rgba(18, 22, 26, 0.72)';
  for (const cx of [-6.8, -3.8, -0.6, 2.6, 5.4]) {
    const sx = toX(cx);
    ctx.fillRect(sx - 6, wallTopY, 12, wallH);
  }

  // Metric station calibration ticks (-4M .. +4M)
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillStyle = 'rgba(228, 240, 255, 0.34)';
  ctx.textAlign = 'center';
  for (let m = -4; m <= 4; m += 2) {
    const sx = toX(m);
    ctx.fillText(m === 0 ? '0.0M' : `${m > 0 ? '+' : ''}${m}M`, sx, toY(1.42));
  }
  ctx.restore();

  // Bright Cool-White Overhead Linear Wind-Tunnel LED Bar + Halo Glow
  const ledGlow = ctx.createLinearGradient(0, wallTopY - 8, 0, wallTopY + 56);
  ledGlow.addColorStop(0, 'rgba(244, 250, 255, 0.85)');
  ledGlow.addColorStop(0.25, 'rgba(216, 236, 255, 0.34)');
  ledGlow.addColorStop(1, 'rgba(216, 236, 255, 0)');
  ctx.fillStyle = ledGlow;
  ctx.fillRect(0, wallTopY - 4, w, 60);

  ctx.fillStyle = '#f8fbff';
  ctx.fillRect(0, wallTopY, w, 5);

  // 3. Moving Brushed-Steel Rolling-Road Floor Deck
  const floorGrad = ctx.createLinearGradient(0, floorScreenY, 0, h);
  floorGrad.addColorStop(0, '#363f47');
  floorGrad.addColorStop(0.18, '#1e2429');
  floorGrad.addColorStop(0.55, '#121619');
  floorGrad.addColorStop(1, '#0e1110');
  ctx.fillStyle = floorGrad;
  ctx.fillRect(0, floorScreenY, w, h - floorScreenY);

  // Rolling-road steel belt rail & moving ticks
  ctx.strokeStyle = 'rgba(220, 235, 250, 0.42)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(toX(-5.9), floorScreenY + 1);
  ctx.lineTo(toX(4.8), floorScreenY + 1);
  ctx.stroke();

  const beltPhase = (simTime * 4.8) % 0.5;
  ctx.strokeStyle = 'rgba(225, 238, 250, 0.22)';
  ctx.lineWidth = 1;
  for (let bx = -5.8 + beltPhase; bx < 4.8; bx += 0.5) {
    const sx = toX(bx);
    ctx.beginPath();
    ctx.moveTo(sx, floorScreenY + 2);
    ctx.lineTo(sx - 10, floorScreenY + 22);
    ctx.stroke();
  }

  // 4. Giant Spinning 12-Blade Upstream Turbine Fan (at x = -6.45 m, R = 1.68 m)
  const fanCx = toX(-6.35);
  const fanCy = toY(1.46);
  const fanRx = scale * 0.62;
  const fanRy = scale * 1.66;

  ctx.save();
  // Outer turbine shroud cylinder silhouette
  ctx.fillStyle = '#1b2227';
  ctx.beginPath();
  ctx.ellipse(fanCx, fanCy, fanRx + 8, fanRy + 8, 0, 0, Math.PI * 2);
  ctx.fill();

  // Clip inside elliptical turbine exit mouth
  ctx.beginPath();
  ctx.ellipse(fanCx, fanCy, fanRx, fanRy, 0, 0, Math.PI * 2);
  ctx.save();
  ctx.clip();

  ctx.fillStyle = '#090d0f';
  ctx.fillRect(fanCx - fanRx - 10, fanCy - fanRy - 10, fanRx * 2 + 20, fanRy * 2 + 20);

  // 12 spinning angled carbon blades projected cleanly into the elliptical turbine mouth
  for (let b = 0; b < 12; b++) {
    const a = fanAngle + (b / 12) * Math.PI * 2;
    const tipX = fanCx + Math.cos(a) * fanRx * 0.94;
    const tipY = fanCy + Math.sin(a) * fanRy * 0.94;
    const perpX = -Math.sin(a) * 6;
    const perpY = Math.cos(a) * 11;

    ctx.fillStyle = b % 2 === 0 ? '#323c44' : '#262e35';
    ctx.beginPath();
    ctx.moveTo(fanCx, fanCy);
    ctx.lineTo(tipX - perpX, tipY - perpY);
    ctx.lineTo(tipX + perpX, tipY + perpY);
    ctx.closePath();
    ctx.fill();

    // Crimson rotor tip safety stripe
    ctx.strokeStyle = '#c83226';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(fanCx + Math.cos(a) * fanRx * 0.84, fanCy + Math.sin(a) * fanRy * 0.84);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
  }

  // Machined metallic spinner nose cone & crimson cap
  ctx.fillStyle = '#8b98a3';
  ctx.beginPath();
  ctx.ellipse(fanCx + fanRx * 0.14, fanCy, fanRx * 0.24, fanRy * 0.20, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#c83226';
  ctx.beginPath();
  ctx.arc(fanCx + fanRx * 0.28, fanCy, 4.5, 0, Math.PI * 2);
  ctx.fill();

  // Translucent honeycomb mesh lines across fan face
  ctx.strokeStyle = 'rgba(204, 224, 232, 0.26)';
  ctx.lineWidth = 1;
  for (let gy = fanCy - fanRy; gy <= fanCy + fanRy; gy += 11) {
    ctx.beginPath();
    ctx.moveTo(fanCx - fanRx, gy);
    ctx.lineTo(fanCx + fanRx, gy);
    ctx.stroke();
  }
  ctx.restore();

  // Illuminated cool-white intake bellmouth rim
  ctx.strokeStyle = '#e5f2ff';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.ellipse(fanCx, fanCy, fanRx + 2, fanRy + 2, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // 5. Real Full-Fan 3D SDF Streamlines (White Smoke default OR CFD Velocity Color!)
  if (state.showStreamlines && streams.length > 0) {
    const isVel = state.smokeStyle === 'velocity';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (let sIdx = 0; sIdx < streams.length; sIdx++) {
      const st = streams[sIdx]!;
      const pts = st.pts;
      const n = pts.length;
      if (n < 2) continue;

      if (!isVel) {
        // Silky layered cool-white wind-tunnel mist with subtle animated pulse!
        const pulse = 0.56 + 0.22 * Math.sin(simTime * 5.2 + st.phase * Math.PI * 2);
        ctx.strokeStyle = `rgba(242, 248, 255, ${(0.34 * pulse).toFixed(3)})`;
        ctx.lineWidth = Math.max(1.5, scale * 0.022);
        ctx.beginPath();
        ctx.moveTo(toX(pts[0]![0]), toY(pts[0]![1]));
        for (let i = 1; i < n; i++) {
          ctx.lineTo(toX(pts[i]![0]), toY(pts[i]![1]));
        }
        ctx.stroke();

        // Bright moving laminar mist core highlight pulse
        const segLen = 14;
        const head = Math.floor(((simTime * 18 + st.phase * n) % n));
        const tail = Math.max(0, head - segLen);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.52)';
        ctx.lineWidth = Math.max(1.2, scale * 0.015);
        ctx.beginPath();
        ctx.moveTo(toX(pts[tail]![0]), toY(pts[tail]![1]));
        for (let i = tail + 1; i <= head && i < n; i++) {
          ctx.lineTo(toX(pts[i]![0]), toY(pts[i]![1]));
        }
        ctx.stroke();
      } else {
        // Segmented velocity-colored CFD streamline
        ctx.lineWidth = Math.max(1.4, scale * 0.019);
        ctx.globalAlpha = 0.68;
        for (let i = 1; i < n; i += 2) {
          const p0 = pts[i - 1]!;
          const p1 = pts[Math.min(n - 1, i + 1)]!;
          ctx.strokeStyle = velocityRgb(p0[2]);
          ctx.beginPath();
          ctx.moveTo(toX(p0[0]), toY(p0[1]));
          ctx.lineTo(toX(p1[0]), toY(p1[1]));
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;
      }
    }
  }

  // 6. Grounded Contact Shadow Directly Under Vehicle
  ctx.fillStyle = 'rgba(0, 0, 0, 0.65)';
  ctx.beginPath();
  ctx.ellipse(toX(-0.1), floorScreenY + 4, scale * 2.55, 8, 0, 0, Math.PI * 2);
  ctx.fill();

  // 7. Draw High-Craft Vehicle Silhouette (2026 F1-26 OR DrivAerML Fastback) + Real CUDA Field Projection!
  const drawBodyCfdPatches = (clipFn: () => void) => {
    if (state.fieldMode === 'livery' || !state.mesh) return;
    const spec = FIELD_SPECS[state.fieldMode];
    if (!spec) return;
    const m = state.mesh;
    const rgb: [number, number, number] = [0, 0, 0];

    let xmin = Infinity, xmax = -Infinity, zmin = Infinity;
    for (let i = 0; i < m.n; i++) {
      if (m.px[i]! < xmin) xmin = m.px[i]!;
      if (m.px[i]! > xmax) xmax = m.px[i]!;
      if (m.pz[i]! < zmin) zmin = m.pz[i]!;
    }
    const cx = 0.5 * (xmin + xmax);
    const fMin = state.chassisMode === 'f1_26' && state.fieldMode === 'cp_pred' ? -0.64 : spec.min;
    const fMax = state.chassisMode === 'f1_26' && state.fieldMode === 'cp_pred' ? 0.22 : spec.max;

    ctx.save();
    clipFn();
    const rDot = Math.max(9.0, scale * 0.16);
    for (let i = 0; i < m.n; i += 6) {
      const wx = state.chassisMode === 'f1_26' ? m.px[i]! - 2.45 : m.px[i]! - cx;
      const wy = state.chassisMode === 'f1_26' ? m.pz[i]! + 0.32 : m.pz[i]! - zmin;
      let val = 0;
      if (state.fieldMode === 'cp_pred') {
        const b = m.cp_pred[i] ?? 0;
        const mo = m.cp_morphed[i] ?? b;
        val = b + (mo - b) * state.morphBlend;
      } else if (state.fieldMode === 'cp_gt') {
        val = m.cp_gt[i] ?? 0;
      } else if (state.fieldMode === 'cp_err') {
        val = Math.abs((m.cp_pred[i] ?? 0) - (m.cp_gt[i] ?? 0));
      } else if (state.fieldMode === 'tau_mag') {
        val = m.tau_mag[i] ?? 0;
      } else {
        val = m.disp_mm[i] ?? 0;
      }
      sampleColormap(spec.stops, val, fMin, fMax, rgb);
      const sx = toX(wx);
      const sy = toY(wy);
      const g = ctx.createRadialGradient(sx, sy, 0, sx, sy, rDot);
      const colStr = `${Math.round(rgb[0] * 255)},${Math.round(rgb[1] * 255)},${Math.round(rgb[2] * 255)}`;
      g.addColorStop(0, `rgba(${colStr}, 0.55)`);
      g.addColorStop(1, `rgba(${colStr}, 0)`);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(sx, sy, rDot, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  };

  if (state.chassisMode === 'f1_26') {
    const xMode = state.aeroMode === 'x_straight';
    const traceF1Body = () => {
      ctx.beginPath();
      ctx.moveTo(toX(-2.86), toY(0.18)); // Nose tip
      ctx.lineTo(toX(-1.90), toY(0.45));
      ctx.lineTo(toX(-0.92), toY(0.60)); // Cockpit rim
      ctx.lineTo(toX(-0.20), toY(0.62));
      ctx.lineTo(toX(0.24), toY(1.00));  // Roll hoop airbox
      ctx.lineTo(toX(0.66), toY(0.96));  // Engine cover spine
      ctx.lineTo(toX(1.68), toY(0.60));
      ctx.lineTo(toX(2.15), toY(0.46));  // Rear crash structure
      ctx.lineTo(toX(2.12), toY(0.14));  // Diffuser
      ctx.lineTo(toX(-1.15), toY(0.10)); // Floor edge
      ctx.lineTo(toX(-2.65), toY(0.10));
      ctx.closePath();
    };

    // Sculpted silver-white 2026 F1 chassis gradient
    const bodyGrad = ctx.createLinearGradient(0, toY(1.05), 0, toY(0.08));
    bodyGrad.addColorStop(0, '#eef3f7');
    bodyGrad.addColorStop(0.5, '#c8d1d8');
    bodyGrad.addColorStop(1, '#505860');
    traceF1Body();
    ctx.fillStyle = bodyGrad;
    ctx.fill();
    drawBodyCfdPatches(traceF1Body);
    traceF1Body();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Carbon Venturi floor & bargeboard
    ctx.fillStyle = '#1b2024';
    ctx.beginPath();
    ctx.moveTo(toX(-1.25), toY(0.12));
    ctx.lineTo(toX(1.95), toY(0.12));
    ctx.lineTo(toX(2.22), toY(0.26));
    ctx.lineTo(toX(2.18), toY(0.07));
    ctx.lineTo(toX(-1.30), toY(0.07));
    ctx.closePath();
    ctx.fill();

    // Titanium Halo + T-Cam
    ctx.strokeStyle = '#31383f';
    ctx.lineWidth = Math.max(3, scale * 0.055);
    ctx.beginPath();
    ctx.moveTo(toX(-0.98), toY(0.58));
    ctx.quadraticCurveTo(toX(-0.42), toY(0.84), toX(0.06), toY(0.74));
    ctx.stroke();

    ctx.strokeStyle = '#d4dce2';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(toX(0.32), toY(0.99));
    ctx.lineTo(toX(0.32), toY(1.11));
    ctx.moveTo(toX(0.20), toY(1.11));
    ctx.lineTo(toX(0.44), toY(1.11));
    ctx.stroke();

    // Active Front Wing (crimson flap flattens in X-Mode!)
    ctx.fillStyle = '#c83226';
    ctx.beginPath();
    ctx.moveTo(toX(-2.95), toY(0.10));
    ctx.lineTo(toX(-2.36), toY(xMode ? 0.18 : 0.29));
    ctx.lineTo(toX(-2.30), toY(0.11));
    ctx.closePath();
    ctx.fill();

    // Active Rear Wing + DRS Upper Flap (opens flat in X-Mode!)
    ctx.fillStyle = '#1c2126';
    ctx.beginPath();
    ctx.moveTo(toX(1.96), toY(0.58));
    ctx.lineTo(toX(2.44), toY(0.58));
    ctx.lineTo(toX(2.48), toY(0.90));
    ctx.lineTo(toX(2.04), toY(0.86));
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = '#c83226';
    ctx.lineWidth = Math.max(3, scale * 0.05);
    ctx.beginPath();
    ctx.moveTo(toX(2.06), toY(xMode ? 0.86 : 0.80));
    ctx.lineTo(toX(2.46), toY(xMode ? 0.87 : 0.93));
    ctx.stroke();

    // Spinning 18-inch F1 Slick Tires with Crimson Sidewall Ring!
    for (const wx of [-1.67, 1.55]) {
      const cxW = toX(wx);
      const cyW = toY(0.35);
      const rW = scale * 0.35;
      ctx.fillStyle = '#191c1f';
      ctx.beginPath();
      ctx.arc(cxW, cyW, rW, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#d82e24';
      ctx.lineWidth = Math.max(2.5, rW * 0.13);
      ctx.beginPath();
      ctx.arc(cxW, cyW, rW * 0.72, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#4e565e';
      ctx.beginPath();
      ctx.arc(cxW, cyW, rW * 0.56, 0, Math.PI * 2);
      ctx.fill();

      // Rotating spoke tick so motion is immediately obvious!
      ctx.strokeStyle = 'rgba(240, 245, 250, 0.35)';
      ctx.lineWidth = 2;
      for (let spk = 0; spk < 5; spk++) {
        const a = wheelAngle + (spk / 5) * Math.PI * 2;
        ctx.beginPath();
        ctx.moveTo(cxW, cyW);
        ctx.lineTo(cxW + Math.cos(a) * rW * 0.50, cyW + Math.sin(a) * rW * 0.50);
        ctx.stroke();
      }
    }
  } else {
    // DrivAerML Class-A Fastback Sedan Silhouette
    const traceDaBody = () => {
      ctx.beginPath();
      ctx.moveTo(toX(-2.28), toY(0.26));
      ctx.quadraticCurveTo(toX(-2.32), toY(0.62), toX(-1.95), toY(0.76));
      ctx.lineTo(toX(-1.05), toY(0.90)); // Hood
      ctx.quadraticCurveTo(toX(-0.35), toY(1.40), toX(0.35), toY(1.42)); // Windshield -> Roof
      ctx.quadraticCurveTo(toX(1.30), toY(1.40), toX(2.05), toY(0.96));  // Fastback slope
      ctx.lineTo(toX(2.30), toY(0.84));
      ctx.quadraticCurveTo(toX(2.36), toY(0.42), toX(2.15), toY(0.24));
      ctx.lineTo(toX(-2.15), toY(0.22));
      ctx.closePath();
    };

    const bodyGrad = ctx.createLinearGradient(0, toY(1.44), 0, toY(0.18));
    bodyGrad.addColorStop(0, '#eef3f7');
    bodyGrad.addColorStop(0.55, '#bec8d1');
    bodyGrad.addColorStop(1, '#58626c');
    traceDaBody();
    ctx.fillStyle = bodyGrad;
    ctx.fill();
    drawBodyCfdPatches(traceDaBody);
    traceDaBody();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Spinning 5-spoke dark billet wheels
    for (const wx of [-1.40, 1.38]) {
      const cxW = toX(wx);
      const cyW = toY(0.33);
      const rW = scale * 0.33;
      ctx.fillStyle = '#15181b';
      ctx.beginPath();
      ctx.arc(cxW, cyW, rW, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = 'rgba(180,192,204,0.45)';
      ctx.lineWidth = 2;
      for (let spk = 0; spk < 5; spk++) {
        const a = wheelAngle + (spk / 5) * Math.PI * 2;
        ctx.beginPath();
        ctx.moveTo(cxW, cyW);
        ctx.lineTo(cxW + Math.cos(a) * rW * 0.62, cyW + Math.sin(a) * rW * 0.62);
        ctx.stroke();
      }
    }
  }

  // 8. Live Traversing PIV Laser Wake Plane Indicator (when PIV toggled ON)
  if (state.showPivPlane) {
    const px = toX(state.pivPlaneX);
    const pivGrad = ctx.createLinearGradient(px - 22, 0, px + 22, 0);
    pivGrad.addColorStop(0, 'rgba(78, 196, 165, 0)');
    pivGrad.addColorStop(0.5, 'rgba(78, 196, 165, 0.38)');
    pivGrad.addColorStop(1, 'rgba(78, 196, 165, 0)');
    ctx.fillStyle = pivGrad;
    ctx.fillRect(px - 22, toY(1.62), 44, scale * 1.60);

    ctx.strokeStyle = '#4ec4a5';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(px, wallTopY + 5);
    ctx.lineTo(px, floorScreenY);
    ctx.stroke();
  }

  ctx.restore();
}
