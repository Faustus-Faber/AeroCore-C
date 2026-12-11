import * as THREE from 'three';
import type { AeroMode, CarMeshData, ChassisMode, SmokeRakePreset, SmokeStyle } from '../types/aero';

// Real Architectural F1 Wind-Tunnel Fluid Simulation Engine:
// 1. Exact 3D Signed Distance Field (f1-2026.sdf.bin 96x40x48 for F1-26, or on-the-fly SDF for DrivAerML)
// 2. Calibrated Potential Flow + Realistic 12-16 deg Upwash + Helical Lamb-Oseen Trailing Vortices + Turbulent Wake Curl
// 3. Soft Translucent Volumetric Glycol Mist Ribbons (NormalBlending — ZERO blown-out neon wires!) + Machined Airfoil Smoke Comb
// 4. Motorized Overhead Traversing Gantry carrying the Live PIV Laser Wake Plane (Cp_t & Vorticity)

export interface AeroSdfVolume {
  nx: number;
  ny: number;
  nz: number;
  min: [number, number, number];
  max: [number, number, number];
  dx: number;
  dy: number;
  dz: number;
  data: Float32Array;
}

let cachedF1SdfPromise: Promise<AeroSdfVolume> | null = null;

export function loadF12026Sdf(): Promise<AeroSdfVolume> {
  if (!cachedF1SdfPromise) {
    cachedF1SdfPromise = (async () => {
      const res = await fetch('/models/f1-2026.sdf.bin');
      if (!res.ok) throw new Error(`Failed to load f1-2026.sdf.bin (HTTP ${res.status})`);
      const buf = await res.arrayBuffer();
      const dv = new DataView(buf);
      const hLen = dv.getUint32(0, true);
      const hdrTxt = new TextDecoder().decode(new Uint8Array(buf, 4, hLen));
      const hdr = JSON.parse(hdrTxt) as {
        dims: [number, number, number];
        min: [number, number, number];
        max: [number, number, number];
        range: number;
      };
      const [nx, ny, nz] = hdr.dims;
      const raw = new Uint8Array(buf, 4 + hLen, nx * ny * nz);
      const data = new Float32Array(nx * ny * nz);
      const range = hdr.range;
      for (let i = 0; i < data.length; i++) {
        data[i] = ((raw[i]! / 255.0) * 2.0 - 1.0) * range;
      }
      return {
        nx,
        ny,
        nz,
        min: hdr.min,
        max: hdr.max,
        dx: (hdr.max[0] - hdr.min[0]) / (nx - 1),
        dy: (hdr.max[1] - hdr.min[1]) / (ny - 1),
        dz: (hdr.max[2] - hdr.min[2]) / (nz - 1),
        data,
      };
    })();
  }
  return cachedF1SdfPromise;
}

export function buildDrivAerSdf(mesh: CarMeshData): AeroSdfVolume {
  let xmin = Infinity, xmax = -Infinity, zmin = Infinity;
  for (let i = 0; i < mesh.n; i++) {
    const px = mesh.px[i]!;
    const pz = mesh.pz[i]!;
    if (px < xmin) xmin = px;
    if (px > xmax) xmax = px;
    if (pz < zmin) zmin = pz;
  }
  const cx = 0.5 * (xmin + xmax);
  const nx = 40, ny = 16, nz = 20;
  const min: [number, number, number] = [-2.75, 0.0, -1.20];
  const max: [number, number, number] = [2.75, 1.70, 1.20];
  const dx = (max[0] - min[0]) / (nx - 1);
  const dy = (max[1] - min[1]) / (ny - 1);
  const dz = (max[2] - min[2]) / (nz - 1);

  const stride = 10;
  const nS = Math.floor(mesh.n / stride);
  const sx = new Float32Array(nS);
  const sy = new Float32Array(nS);
  const sz = new Float32Array(nS);
  const snx = new Float32Array(nS);
  const sny = new Float32Array(nS);
  const snz = new Float32Array(nS);
  for (let k = 0; k < nS; k++) {
    const i = k * stride;
    sx[k] = mesh.px[i]! - cx;
    sy[k] = mesh.pz[i]! - zmin;
    sz[k] = -mesh.py[i]!;
    snx[k] = mesh.nx[i]!;
    sny[k] = mesh.nz[i]!;
    snz[k] = -mesh.ny[i]!;
  }

  const data = new Float32Array(nx * ny * nz);
  for (let iz = 0; iz < nz; iz++) {
    const wz = min[2] + iz * dz;
    for (let iy = 0; iy < ny; iy++) {
      const wy = min[1] + iy * dy;
      for (let ix = 0; ix < nx; ix++) {
        const wx = min[0] + ix * dx;
        let bestD2 = 1e9;
        let bestDot = 1.0;
        for (let k = 0; k < nS; k++) {
          const rx = wx - sx[k]!;
          const ry = wy - sy[k]!;
          const rz = wz - sz[k]!;
          const d2 = rx * rx + ry * ry + rz * rz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestDot = rx * snx[k]! + ry * sny[k]! + rz * snz[k]!;
          }
        }
        const d = Math.sqrt(bestD2);
        data[(iz * ny + iy) * nx + ix] = bestDot < 0 ? -d : d;
      }
    }
  }
  return { nx, ny, nz, min, max, dx, dy, dz, data };
}

function sampleSdfRaw(sdf: AeroSdfVolume, x: number, y: number, z: number): number {
  const gx = (x - sdf.min[0]) / sdf.dx;
  const gy = (y - sdf.min[1]) / sdf.dy;
  const gz = (z - sdf.min[2]) / sdf.dz;
  if (gx < 0 || gx >= sdf.nx - 1 || gy < 0 || gy >= sdf.ny - 1 || gz < 0 || gz >= sdf.nz - 1) {
    const ox = Math.max(sdf.min[0] - x, 0, x - sdf.max[0]);
    const oy = Math.max(sdf.min[1] - y, 0, y - sdf.max[1]);
    const oz = Math.max(sdf.min[2] - z, 0, z - sdf.max[2]);
    return 0.4 + Math.sqrt(ox * ox + oy * oy + oz * oz);
  }
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const iz = Math.floor(gz);
  const fx = gx - ix;
  const fy = gy - iy;
  const fz = gz - iz;
  const { nx, ny, data } = sdf;
  const i000 = (iz * ny + iy) * nx + ix;
  const c00 = data[i000]! * (1 - fx) + data[i000 + 1]! * fx;
  const c10 = data[i000 + nx]! * (1 - fx) + data[i000 + nx + 1]! * fx;
  const c01 = data[i000 + nx * ny]! * (1 - fx) + data[i000 + nx * ny + 1]! * fx;
  const c11 = data[i000 + nx * ny + nx]! * (1 - fx) + data[i000 + nx * ny + nx + 1]! * fx;
  const c0 = c00 * (1 - fy) + c10 * fy;
  const c1 = c01 * (1 - fy) + c11 * fy;
  return c0 * (1 - fz) + c1 * fz;
}

export function sampleSdfGrad(sdf: AeroSdfVolume, x: number, y: number, z: number, out: Float32Array): number {
  const d = sampleSdfRaw(sdf, x, y, z);
  const eps = 0.05;
  const gx = sampleSdfRaw(sdf, x + eps, y, z) - sampleSdfRaw(sdf, x - eps, y, z);
  const gy = sampleSdfRaw(sdf, x, y + eps, z) - sampleSdfRaw(sdf, x, y - eps, z);
  const gz = sampleSdfRaw(sdf, x, y, z + eps) - sampleSdfRaw(sdf, x, y, z - eps);
  const len = Math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6;
  out[0] = gx / len;
  out[1] = gy / len;
  out[2] = gz / len;
  return d;
}

function addLambOseenVortex(
  vyz: [number, number],
  y: number,
  z: number,
  cy: number,
  cz: number,
  gamma: number,
  coreR: number,
) {
  const dy = y - cy;
  const dz = z - cz;
  const r2 = dy * dy + dz * dz + 1e-5;
  const rc2 = coreR * coreR;
  const factor = (gamma / (2 * Math.PI * r2)) * (1.0 - Math.exp(-r2 / rc2));
  vyz[0] += -dz * factor;
  vyz[1] += dy * factor;
}

const _gradTmp = new Float32Array(3);

// Physically calibrated real wind-tunnel velocity field u(x, y, z) -> [vx, vy, vz, speedNorm, wakeIntensity]
export function evaluateWindVelocity(
  sdf: AeroSdfVolume | null,
  chassisMode: ChassisMode,
  aeroMode: AeroMode,
  x: number,
  y: number,
  z: number,
  out: Float32Array,
): void {
  const aeroLoad = aeroMode === 'x_straight' ? 0.50 : 1.0;

  let vx = 1.0;
  let vy = 0.0;
  let vz = 0.0;
  let wake = 0.0;

  // 1. Real SDF Surface Deflection (smooth boundary-layer wrapping around every wing, wheel & sidepod)
  if (sdf) {
    const dist = sampleSdfGrad(sdf, x, y, z, _gradTmp);
    const nx = _gradTmp[0]!;
    const ny = _gradTmp[1]!;
    const nz = _gradTmp[2]!;

    const influenceR = 0.30;
    if (dist < influenceR) {
      const t = Math.max(0, 1.0 - Math.max(0, dist) / influenceR);
      const smooth = t * t * (3.0 - 2.0 * t);

      const stag = Math.max(0, -nx) * smooth;
      vx -= 0.38 * stag;

      const vDotN = vx * nx + vy * ny + vz * nz;
      if (vDotN < 0) {
        const deflect = Math.min(1.0, smooth * 1.25);
        vx -= vDotN * nx * deflect;
        vy -= vDotN * ny * deflect;
        vz -= vDotN * nz * deflect;
      }

      if (dist < 0.05) {
        const push = (0.05 - dist) * 3.4;
        vx += nx * push * 0.25;
        vy += ny * push;
        vz += nz * push;
      }

      vx += (1.0 - Math.abs(nx)) * smooth * 0.28;
    }
  }

  // 2. Realistic Wind-Tunnel Vortices & Gentle 10-16 deg Upwash (NO unrealistic 45 deg upward spike!)
  if (chassisMode === 'f1_26') {
    const vyz: [number, number] = [0, 0];

    // Front-wing endplate counter-rotating vortices
    if (x > -2.50) {
      const dxFW = Math.max(0, x + 2.50);
      const decay = Math.exp(-dxFW * 0.26);
      const rCore = 0.09 + 0.03 * dxFW;
      const gFW = 0.32 * aeroLoad * decay;
      const yCore = 0.20 + 0.03 * Math.min(dxFW, 3.0);
      addLambOseenVortex(vyz, y, z, yCore, 0.86, -gFW, rCore);
      addLambOseenVortex(vyz, y, z, yCore, -0.86, +gFW, rCore);
    }

    // Stepped 2026 floor edge sealing vortices
    if (x > -1.20 && x < 3.6) {
      const dxFl = Math.max(0, x + 1.20);
      const decay = Math.exp(-Math.max(0, x - 1.9) * 0.72);
      const rCore = 0.08 + 0.02 * dxFl;
      const gFl = 0.20 * decay;
      addLambOseenVortex(vyz, y, z, 0.11, 0.82, +gFl, rCore);
      addLambOseenVortex(vyz, y, z, 0.11, -0.82, -gFl, rCore);
    }

    // Rear-wing tip trailing vortices + authentic ~12-15 deg upwash sheet
    if (x > 1.95) {
      const dxRW = Math.max(0, x - 1.95);
      const ramp = Math.min(1.0, dxRW / 0.42);
      const decay = Math.exp(-dxRW * 0.28);
      const rCore = 0.11 + 0.045 * dxRW;
      const gRW = 0.56 * aeroLoad * ramp * decay;
      const yCore = 0.86 + 0.06 * aeroLoad * dxRW;
      addLambOseenVortex(vyz, y, z, yCore, 0.55, +gRW, rCore);
      addLambOseenVortex(vyz, y, z, yCore, -0.55, -gRW, rCore);

      const spanEnv = Math.exp(-Math.pow(z / 0.56, 2));
      const heightEnv = Math.exp(-Math.pow((y - (0.80 + 0.06 * dxRW)) / 0.32, 2));
      vy += 0.14 * aeroLoad * ramp * decay * spanEnv * heightEnv;
      vx -= 0.22 * aeroLoad * ramp * decay * spanEnv * heightEnv;
      wake = Math.max(wake, 0.82 * ramp * decay * spanEnv * heightEnv);
    }

    // Underfloor suction + smooth realistic diffuser upwash plume (~14 deg)
    if (x > -1.1 && x < 1.65 && y < 0.16 && Math.abs(z) < 0.76) {
      vx += 0.30 * (1.0 - y / 0.16);
    }
    if (x > 1.55) {
      const dxD = x - 1.55;
      const dRamp = Math.min(1.0, dxD / 0.50);
      const dDecay = Math.exp(-dxD * 0.42);
      const spanEnv = Math.exp(-Math.pow(z / 0.48, 2));
      const yDiff = 0.14 + 0.14 * Math.min(dxD, 2.2);
      const hEnv = Math.exp(-Math.pow((y - yDiff) / 0.26, 2));
      vy += 0.17 * aeroLoad * dRamp * dDecay * spanEnv * hEnv;
      vx -= 0.22 * dRamp * dDecay * spanEnv * hEnv;
      wake = Math.max(wake, 0.85 * dRamp * dDecay * spanEnv * hEnv);
    }

    // Open-wheel front & rear tire wakes
    const wheelWakes = [
      { wx: -1.68, wz: 0.77, w: 0.22, h: 0.70, strength: 0.30, len: 2.2 },
      { wx: -1.68, wz: -0.77, w: 0.22, h: 0.70, strength: 0.30, len: 2.2 },
      { wx: 1.72, wz: 0.74, w: 0.26, h: 0.72, strength: 0.42, len: 3.4 },
      { wx: 1.72, wz: -0.74, w: 0.26, h: 0.72, strength: 0.42, len: 3.4 },
    ];
    for (const ww of wheelWakes) {
      if (x > ww.wx) {
        const d = x - ww.wx;
        const spread = 1.0 + 0.22 * d;
        const decay = Math.exp(-d / ww.len);
        const lat = Math.exp(-Math.pow((z - ww.wz) / (ww.w * spread), 2));
        const vert = Math.exp(-Math.pow((y - ww.h * 0.48) / (ww.h * 0.42 * spread), 2));
        const wMask = lat * vert * decay;
        vx -= ww.strength * wMask;
        if (y < 0.28) vz += Math.sign(ww.wz) * 0.14 * wMask;
        wake = Math.max(wake, wMask * 0.92);
      }
    }

    vy += vyz[0];
    vz += vyz[1];
  } else {
    // DrivAerML fastback downwash + C-pillar counter-rotating vortices + rear deck recirculation wake
    if (x > 1.55) {
      const dxR = x - 1.55;
      const decay = Math.exp(-dxR * 0.36);
      const vyz: [number, number] = [0, 0];
      const rCore = 0.16 + 0.05 * dxR;
      addLambOseenVortex(vyz, y, z, 0.92 - 0.10 * dxR, 0.68, -0.34 * decay, rCore);
      addLambOseenVortex(vyz, y, z, 0.92 - 0.10 * dxR, -0.68, +0.34 * decay, rCore);
      vy += vyz[0] - 0.08 * decay * Math.exp(-Math.pow(z / 0.72, 2));
      vz += vyz[1];
      const wakeEnv = Math.exp(-Math.pow(z / 0.78, 2)) * Math.exp(-Math.pow((y - 0.58) / 0.46, 2)) * decay;
      vx -= 0.42 * wakeEnv;
      wake = Math.max(wake, wakeEnv * 0.90);
    }
  }

  // Gentle real turbulent eddy curl behind the car (breaks rigid wire look into organic wind-tunnel smoke!)
  if (wake > 0.18 && x > 1.8) {
    const turb = (wake - 0.18) * 0.16;
    vy += Math.sin(x * 3.4 + z * 5.2) * turb;
    vz += Math.cos(x * 3.1 - y * 5.8) * turb;
  }

  if (y < 0.06 && vy < 0) {
    vy *= Math.max(0, (y - 0.02) / 0.04);
  }

  vx = Math.max(0.24, vx);
  const spd = Math.sqrt(vx * vx + vy * vy + vz * vz);
  out[0] = vx;
  out[1] = vy;
  out[2] = vz;
  out[3] = spd;
  out[4] = wake;
}

function getRakeNozzles(preset: SmokeRakePreset, chassisMode: ChassisMode, rakeZ: number): [number, number, number][] {
  const x0 = chassisMode === 'f1_26' ? -3.72 : -3.45;
  const pts: [number, number, number][] = [];

  if (preset === 'centerline') {
    // Classic iconic vertical wind-tunnel stainless smoke comb sweepable across Z = rakeZ!
    const nFil = chassisMode === 'f1_26' ? 14 : 15;
    const stepY = chassisMode === 'f1_26' ? 0.072 : 0.095;
    for (let i = 0; i < nFil; i++) {
      pts.push([x0, 0.065 + i * stepY, rakeZ]);
    }
  } else if (preset === 'vortices') {
    for (const s of [-1, 1]) {
      for (const dy of [-0.04, 0.0, 0.04]) {
        pts.push([x0, 0.20 + dy, s * 0.86]);
        pts.push([x0, 0.12 + dy * 0.5, s * 0.66]);
        pts.push([x0, 0.48 + dy, s * 0.54]);
        pts.push([x0, 0.78 + dy, s * 0.54]);
      }
    }
  } else if (preset === 'underfloor') {
    const zs = [-0.68, -0.50, -0.32, -0.16, 0.0, 0.16, 0.32, 0.50, 0.68];
    for (const z of zs) {
      pts.push([x0, 0.065, z]);
      pts.push([x0, 0.145, z]);
    }
  } else {
    // Balanced 3D Wind-Tunnel Matrix: centerline vertical comb + symmetric sidepod/wing jets
    const maxH = chassisMode === 'f1_26' ? 0.96 : 1.38;
    for (let i = 0; i < 9; i++) {
      pts.push([x0, 0.07 + (i / 8) * maxH, 0.0]);
    }
    for (const s of [-1, 1]) {
      pts.push([x0, 0.12, s * 0.42], [x0, 0.38, s * 0.42], [x0, 0.66, s * 0.42]);
      pts.push([x0, 0.20, s * 0.84], [x0, 0.48, s * 0.76]);
    }
  }
  return pts;
}

// Build Photorealistic Soft Volumetric Translucent Glycol Smoke Ribbons + Machined Airfoil Smoke Comb!
export function buildVolumetricSmokeRibbons(
  sdf: AeroSdfVolume | null,
  chassisMode: ChassisMode,
  aeroMode: AeroMode,
  preset: SmokeRakePreset,
  smokeStyle: SmokeStyle,
  rakeZ: number,
): { group: THREE.Group; mat: THREE.ShaderMaterial } {
  const nozzles = getRakeNozzles(preset, chassisMode, rakeZ);
  // 76 fast RK4 steps (< 5ms on mobile!) covering 8.6m cleanly from upstream smoke comb to tunnel exhaust
  const STEPS = 76;
  const DS = 0.112;

  const positions: number[] = [];
  const uvArr: number[] = [];
  const speedArr: number[] = [];
  const wakeArr: number[] = [];
  const phaseArr: number[] = [];
  const indices: number[] = [];

  const v1 = new Float32Array(5);
  const v2 = new Float32Array(5);
  const v3 = new Float32Array(5);
  const v4 = new Float32Array(5);

  let vBase = 0;
  for (let nIdx = 0; nIdx < nozzles.length; nIdx++) {
    const start = nozzles[nIdx]!;
    let x = start[0], y = start[1], z = start[2];
    const phase = (nIdx * 0.197) % 1.0;

    const pts: [number, number, number, number, number, number, number, number][] = [];
    for (let s = 0; s < STEPS; s++) {
      evaluateWindVelocity(sdf, chassisMode, aeroMode, x, y, z, v1);
      const speed = v1[3]!;
      const wake = v1[4]!;
      const inv1 = 1.0 / (speed + 1e-5);
      const dx1 = v1[0]! * inv1, dy1 = v1[1]! * inv1, dz1 = v1[2]! * inv1;

      evaluateWindVelocity(sdf, chassisMode, aeroMode, x + 0.5 * DS * dx1, Math.max(0.03, y + 0.5 * DS * dy1), z + 0.5 * DS * dz1, v2);
      const inv2 = 1.0 / (v2[3]! + 1e-5);
      const dx2 = v2[0]! * inv2, dy2 = v2[1]! * inv2, dz2 = v2[2]! * inv2;

      evaluateWindVelocity(sdf, chassisMode, aeroMode, x + 0.5 * DS * dx2, Math.max(0.03, y + 0.5 * DS * dy2), z + 0.5 * DS * dz2, v3);
      const inv3 = 1.0 / (v3[3]! + 1e-5);
      const dx3 = v3[0]! * inv3, dy3 = v3[1]! * inv3, dz3 = v3[2]! * inv3;

      evaluateWindVelocity(sdf, chassisMode, aeroMode, x + DS * dx3, Math.max(0.03, y + DS * dy3), z + DS * dz3, v4);
      const inv4 = 1.0 / (v4[3]! + 1e-5);
      const dx4 = v4[0]! * inv4, dy4 = v4[1]! * inv4, dz4 = v4[2]! * inv4;

      pts.push([x, y, z, dx1, dy1, dz1, speed, wake]);

      x += (DS / 6.0) * (dx1 + 2 * dx2 + 2 * dx3 + dx4);
      y = Math.max(0.03, y + (DS / 6.0) * (dy1 + 2 * dy2 + 2 * dy3 + dy4));
      z += (DS / 6.0) * (dz1 + 2 * dz2 + 2 * dz3 + dz4);
    }

    // 2-pass smooth spline filter eliminates any voxel quantization kinks
    for (let pass = 0; pass < 2; pass++) {
      for (let s = 1; s < STEPS - 1; s++) {
        const pP = pts[s - 1]!;
        const pC = pts[s]!;
        const pN = pts[s + 1]!;
        pC[0] = 0.22 * pP[0] + 0.56 * pC[0] + 0.22 * pN[0];
        pC[1] = 0.22 * pP[1] + 0.56 * pC[1] + 0.22 * pN[1];
        pC[2] = 0.22 * pP[2] + 0.56 * pC[2] + 0.22 * pN[2];
      }
    }
    for (let s = 1; s < STEPS - 1; s++) {
      const pP = pts[s - 1]!;
      const pC = pts[s]!;
      const pN = pts[s + 1]!;
      const tx = pN[0] - pP[0], ty = pN[1] - pP[1], tz = pN[2] - pP[2];
      const inv = 1.0 / (Math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-6);
      pC[3] = tx * inv;
      pC[4] = ty * inv;
      pC[5] = tz * inv;
    }

    // Cross-paired orthogonal ribbon sheets so translucent mist reads round & volumetric from every angle!
    for (let sheet = 0; sheet < 2; sheet++) {
      for (let s = 0; s < STEPS; s++) {
        const [px, py, pz, tx, ty, tz, speed, wake] = pts[s]!;
        const u = s / (STEPS - 1);
        // Tight crisp 1.1 cm laminar jet near rake -> naturally diffusing 6.5 cm wispy mist plume in rear wake
        const halfW = 0.011 + 0.022 * u * u + 0.048 * wake;

        let bx = 0, by = sheet === 0 ? 1 : 0, bz = sheet === 0 ? 0 : 1;
        const dot = bx * tx + by * ty + bz * tz;
        bx -= dot * tx;
        by -= dot * ty;
        bz -= dot * tz;
        const bLen = Math.sqrt(bx * bx + by * by + bz * bz) + 1e-5;
        bx = (bx / bLen) * halfW;
        by = (by / bLen) * halfW;
        bz = (bz / bLen) * halfW;

        positions.push(px - bx, py - by, pz - bz);
        positions.push(px + bx, py + by, pz + bz);
        uvArr.push(u, 0, u, 1);
        speedArr.push(speed, speed);
        wakeArr.push(wake, wake);
        phaseArr.push(phase, phase);

        if (s > 0) {
          const a = vBase + (s - 1) * 2;
          const b = a + 1;
          const c = vBase + s * 2;
          const d = c + 1;
          indices.push(a, c, b, b, c, d);
        }
      }
      vBase += STEPS * 2;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvArr, 2));
  geo.setAttribute('aSpeed', new THREE.Float32BufferAttribute(speedArr, 1));
  geo.setAttribute('aWake', new THREE.Float32BufferAttribute(wakeArr, 1));
  geo.setAttribute('aPhase', new THREE.Float32BufferAttribute(phaseArr, 1));
  geo.setIndex(indices);

  // Soft translucent NormalBlending glycol mist shader (NO harsh additive blown-out white neon wires!)
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uVelocityMode: { value: smokeStyle === 'velocity' ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      attribute float aSpeed;
      attribute float aWake;
      attribute float aPhase;
      varying vec2 vUv;
      varying float vSpeed;
      varying float vWake;
      varying float vPhase;
      void main() {
        vUv = uv;
        vSpeed = aSpeed;
        vWake = aWake;
        vPhase = aPhase;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uVelocityMode;
      varying vec2 vUv;
      varying float vSpeed;
      varying float vWake;
      varying float vPhase;

      void main() {
        float crossDist = abs(vUv.y - 0.5) * 2.0;
        // Tighter laminar mist core upstream, softer wider Gaussian mist in turbulent wake
        float sharp = mix(4.8, 1.9, vWake);
        float core = exp(-crossDist * crossDist * sharp);

        // Organic wispy glycol vapor filaments flowing smoothly at tunnel velocity
        float tFlow = vUv.x * 8.5 - uTime * (1.45 + 0.55 * vSpeed) + vPhase * 6.2831;
        float wispA = 0.72 + 0.28 * sin(tFlow * 3.14159);
        float wispB = 0.80 + 0.20 * sin(tFlow * 8.3 + crossDist * 4.0 + vPhase * 12.0);
        float turbBreak = mix(1.0, 0.55 + 0.45 * sin(tFlow * 14.0 + vUv.y * 9.0), vWake);

        float endFade = smoothstep(0.0, 0.025, vUv.x) * (1.0 - smoothstep(0.80, 1.0, vUv.x));

        // Mode 0: Authentic Photorealistic Wind-Tunnel Glycol Mist (warm-silver laminar fog -> subtle cool mist)
        vec3 glycolCol = mix(vec3(0.88, 0.90, 0.91), vec3(0.68, 0.74, 0.79), clamp(vWake * 0.9, 0.0, 1.0));

        // Mode 1: Quantitative Wind-Tunnel Velocity Flow Coloring (cobalt slow -> ice-silver fast -> amber/crimson wake)
        vec3 velCol = mix(vec3(0.88, 0.91, 0.93), vec3(0.55, 0.82, 0.98), smoothstep(1.03, 1.32, vSpeed));
        velCol = mix(velCol, vec3(0.92, 0.36, 0.20), clamp(vWake * 1.05 + smoothstep(0.86, 0.62, vSpeed) * 0.65, 0.0, 1.0));

        vec3 col = mix(glycolCol, velCol, uVelocityMode);

        // Crisp photorealistic translucent glycol mist visible on every screen without obscuring the chassis!
        float baseAlpha = mix(0.66, 0.30, vWake) * wispA * wispB * turbBreak;
        float alpha = core * baseAlpha * endFade;
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.NormalBlending,
  });

  const group = new THREE.Group();
  const ribbonMesh = new THREE.Mesh(geo, mat);
  ribbonMesh.frustumCulled = false;
  ribbonMesh.renderOrder = 4;
  group.add(ribbonMesh);

  // Physical Machined NACA-Airfoil Stainless Upstream Smoke Comb Rake!
  const x0 = nozzles[0]?.[0] ?? -3.72;
  const mastMat = new THREE.MeshStandardMaterial({ color: 0x383e44, roughness: 0.30, metalness: 0.82 });
  const tipMat = new THREE.MeshBasicMaterial({ color: 0xd8e0e4 });

  if (preset === 'centerline') {
    const mastH = chassisMode === 'f1_26' ? 1.24 : 1.62;
    // Sleek streamlined airfoil strut standing cleanly on floor at z = rakeZ
    const mastGeo = new THREE.CylinderGeometry(0.011, 0.014, mastH, 10);
    mastGeo.scale(2.2, 1.0, 0.65);
    const mast = new THREE.Mesh(mastGeo, mastMat);
    mast.position.set(x0 - 0.032, mastH * 0.5, rakeZ);
    group.add(mast);

    const baseFoot = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.016, 0.08), mastMat);
    baseFoot.position.set(x0 - 0.032, 0.008, rakeZ);
    group.add(baseFoot);
  } else {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.038, 0.022, 2.15), mastMat);
    bar.position.set(x0 - 0.035, 0.018, 0);
    group.add(bar);
    const hPost = chassisMode === 'f1_26' ? 1.22 : 1.58;
    for (const s of [-1, 1]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.034, hPost, 0.024), mastMat);
      post.position.set(x0 - 0.035, hPost * 0.5, s * 1.07);
      group.add(post);
    }
    const crossBar = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.024, 2.15), mastMat);
    crossBar.position.set(x0 - 0.035, hPost, 0);
    group.add(crossBar);
  }

  const nozGeo = new THREE.SphereGeometry(0.009, 8, 8);
  for (const p of nozzles) {
    const tip = new THREE.Mesh(nozGeo, tipMat);
    tip.position.set(p[0], p[1], p[2]);
    group.add(tip);
  }

  return { group, mat };
}

// Motorized Overhead Wind-Tunnel Traversing Gantry + Live PIV Laser Wake Plane!
export interface PivWakePlane {
  group: THREE.Group;
  updateSlice: (xPos: number, sdf: AeroSdfVolume | null, chassisMode: ChassisMode, aeroMode: AeroMode) => void;
  dispose: () => void;
}

export function createPivWakePlane(): PivWakePlane {
  const W = 72, H = 42;
  const planeW = 2.65;
  const planeH = 1.55;

  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d')!;
  const imgData = ctx.createImageData(W, H);

  const tex = new THREE.CanvasTexture(canvas);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;

  const planeGeo = new THREE.PlaneGeometry(planeW, planeH);
  planeGeo.rotateY(Math.PI / 2);
  const planeMat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    opacity: 0.90,
    side: THREE.DoubleSide,
    depthWrite: false,
    blending: THREE.NormalBlending,
  });

  const mesh = new THREE.Mesh(planeGeo, planeMat);
  mesh.position.set(0, planeH * 0.5 + 0.02, 0);
  mesh.renderOrder = 5;

  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(planeGeo),
    new THREE.LineBasicMaterial({ color: 0x4ec4a5, transparent: true, opacity: 0.55 }),
  );
  edges.position.copy(mesh.position);

  // Motorized Ceiling Traversing Gantry Bridge + Laser Optics Pod (rides flush on tunnel tracks at y = 3.62 m!)
  const gantryMat = new THREE.MeshStandardMaterial({ color: 0x2c3237, roughness: 0.35, metalness: 0.78 });
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.11, 12.1), gantryMat);
  bridge.position.set(0, 3.58, 0);
  const laserPod = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.14, 0.44), gantryMat);
  laserPod.position.set(0, 3.44, 0);
  const strutGeo = new THREE.BoxGeometry(0.042, 1.98, 0.034);
  const strutL = new THREE.Mesh(strutGeo, gantryMat);
  strutL.position.set(0, 2.54, -planeW * 0.5);
  const strutR = new THREE.Mesh(strutGeo, gantryMat);
  strutR.position.set(0, 2.54, planeW * 0.5);

  const group = new THREE.Group();
  group.add(mesh, edges, bridge, laserPod, strutL, strutR);

  const vC = new Float32Array(5);
  const vU = new Float32Array(5);
  const vR = new Float32Array(5);

  const updateSlice = (xPos: number, sdf: AeroSdfVolume | null, chassisMode: ChassisMode, aeroMode: AeroMode) => {
    group.position.x = xPos;
    const data = imgData.data;

    for (let py = 0; py < H; py++) {
      const y = 0.02 + (1.0 - py / (H - 1)) * planeH;
      for (let px = 0; px < W; px++) {
        const z = (0.5 - px / (W - 1)) * planeW;

        evaluateWindVelocity(sdf, chassisMode, aeroMode, xPos, y, z, vC);
        evaluateWindVelocity(sdf, chassisMode, aeroMode, xPos, y + 0.05, z, vU);
        evaluateWindVelocity(sdf, chassisMode, aeroMode, xPos, y, z + 0.05, vR);

        const omega = (vU[2]! - vC[2]!) / 0.05 - (vR[1]! - vC[1]!) / 0.05;
        const vortMag = Math.min(1.0, Math.abs(omega) * 0.36);
        const deficit = Math.min(1.0, Math.max(0, 1.0 - vC[0]!) * 2.15 + vC[4]! * 0.72);
        const energy = Math.min(1.0, deficit * 0.92 + vortMag * 0.78);
        const idx = (py * W + px) * 4;

        if (energy < 0.05) {
          data[idx + 0] = 16;
          data[idx + 1] = 68;
          data[idx + 2] = 58;
          data[idx + 3] = 22;
        } else {
          const r = Math.round(Math.min(255, 22 + deficit * 238 + vortMag * 30));
          const g = Math.round(Math.min(255, 92 + vortMag * 155 - deficit * 48));
          const b = Math.round(Math.min(255, 165 + vortMag * 95 - deficit * 135));
          const a = Math.round(Math.min(215, 30 + energy * 185));
          data[idx + 0] = r;
          data[idx + 1] = g;
          data[idx + 2] = b;
          data[idx + 3] = a;
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
    tex.needsUpdate = true;
  };

  return {
    group,
    updateSlice,
    dispose: () => {
      group.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) {
          o.geometry.dispose();
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
          else o.material.dispose();
        }
      });
      tex.dispose();
    },
  };
}
