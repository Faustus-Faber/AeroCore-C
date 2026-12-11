import type { FieldMode } from '../types/aero';

export interface ColorStop {
  t: number;
  rgb: [number, number, number];
}

// Perceptually uniform scientific CFD colormaps (NO neon rainbow or purple-glow slop!)
// 1. Pressure Cp: Deep Aerodynamic Cobalt (suction) -> Wind-Tunnel Clay Slate Neutral -> Stagnation Vermilion
// Restrained mid-tone luminance ensures studio softbox specular reflections sculpt 3D body creases cleanly!
const CP_STOPS: ColorStop[] = [
  { t: 0.00, rgb: [0.07, 0.23, 0.56] },
  { t: 0.28, rgb: [0.16, 0.46, 0.76] },
  { t: 0.52, rgb: [0.58, 0.63, 0.68] },
  { t: 0.76, rgb: [0.88, 0.48, 0.20] },
  { t: 1.00, rgb: [0.80, 0.15, 0.10] },
];

// 2. |Cp Error|: Studio Clay Neutral -> Warm Amber -> High-Error Vermilion
const ERR_STOPS: ColorStop[] = [
  { t: 0.00, rgb: [0.56, 0.60, 0.65] },
  { t: 0.35, rgb: [0.90, 0.70, 0.28] },
  { t: 0.70, rgb: [0.86, 0.34, 0.12] },
  { t: 1.00, rgb: [0.64, 0.08, 0.09] },
];

// 3. Wall Shear |tau_w|: Separation Deep Slate -> Teal Attached -> Warm Ochre High-Shear
const TAU_STOPS: ColorStop[] = [
  { t: 0.00, rgb: [0.12, 0.16, 0.21] },
  { t: 0.32, rgb: [0.10, 0.44, 0.47] },
  { t: 0.68, rgb: [0.78, 0.62, 0.25] },
  { t: 1.00, rgb: [0.92, 0.84, 0.64] },
];

// 4. Willem Toet FIA Adjoint Surface Diff: Inward Cut (Cobalt) -> Wind-Tunnel Clay -> Outward Add (Vermilion)
const ADJOINT_STOPS: ColorStop[] = [
  { t: 0.00, rgb: [0.08, 0.36, 0.78] },
  { t: 0.32, rgb: [0.34, 0.58, 0.84] },
  { t: 0.50, rgb: [0.56, 0.60, 0.65] },
  { t: 0.68, rgb: [0.88, 0.46, 0.30] },
  { t: 1.00, rgb: [0.84, 0.18, 0.10] },
];

export interface FieldSpec {
  mode: FieldMode;
  label: string;
  shortLabel: string;
  unit: string;
  min: number;
  max: number;
  minLabel: string;
  midLabel: string;
  maxLabel: string;
  stops: ColorStop[];
  cssGradient: string;
}

function stopsToCss(stops: ColorStop[]): string {
  const parts = stops.map(
    (s) =>
      `rgb(${Math.round(s.rgb[0] * 255)}, ${Math.round(s.rgb[1] * 255)}, ${Math.round(s.rgb[2] * 255)}) ${Math.round(s.t * 100)}%`,
  );
  return `linear-gradient(90deg, ${parts.join(', ')})`;
}

export const FIELD_SPECS: Record<FieldMode, FieldSpec> = {
  cp_pred: {
    mode: 'cp_pred',
    label: 'Predicted Cp',
    shortLabel: 'Pred Cp',
    unit: 'Cp',
    min: -1.1,
    max: 0.85,
    minLabel: '-1.10 Suction',
    midLabel: '0.00',
    maxLabel: '+0.85 Stag',
    stops: CP_STOPS,
    cssGradient: stopsToCss(CP_STOPS),
  },
  cp_gt: {
    mode: 'cp_gt',
    label: 'OpenFOAM CFD Cp',
    shortLabel: 'CFD Cp',
    unit: 'Cp',
    min: -1.1,
    max: 0.85,
    minLabel: '-1.10 Suction',
    midLabel: '0.00',
    maxLabel: '+0.85 Stag',
    stops: CP_STOPS,
    cssGradient: stopsToCss(CP_STOPS),
  },
  cp_err: {
    mode: 'cp_err',
    label: 'Residual |ΔCp|',
    shortLabel: '|ΔCp|',
    unit: '|ΔCp|',
    min: 0.0,
    max: 0.35,
    minLabel: '0.00',
    midLabel: '0.18',
    maxLabel: '0.35+',
    stops: ERR_STOPS,
    cssGradient: stopsToCss(ERR_STOPS),
  },
  tau_mag: {
    mode: 'tau_mag',
    label: 'Wall Shear |τw|',
    shortLabel: 'Shear |τw|',
    unit: 'Cf',
    min: 0.0,
    max: 0.0065,
    minLabel: '0.000 Sep',
    midLabel: '0.003',
    maxLabel: '0.0065 High',
    stops: TAU_STOPS,
    cssGradient: stopsToCss(TAU_STOPS),
  },
  adjoint: {
    mode: 'adjoint',
    label: 'Adjoint Morph',
    shortLabel: 'Adjoint',
    unit: 'mm',
    min: -2.0,
    max: 2.0,
    minLabel: '-2.0 mm Cut',
    midLabel: '0.0',
    maxLabel: '+2.0 mm Add',
    stops: ADJOINT_STOPS,
    cssGradient: stopsToCss(ADJOINT_STOPS),
  },
};

export function sampleColormap(
  stops: ColorStop[],
  value: number,
  min: number,
  max: number,
  out: [number, number, number],
): void {
  const tRaw = (value - min) / (max - min + 1e-12);
  const t = tRaw < 0 ? 0 : tRaw > 1 ? 1 : tRaw;
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i]!;
    const b = stops[i + 1]!;
    if (t >= a.t && t <= b.t) {
      const f = (t - a.t) / (b.t - a.t + 1e-12);
      out[0] = a.rgb[0] + (b.rgb[0] - a.rgb[0]) * f;
      out[1] = a.rgb[1] + (b.rgb[1] - a.rgb[1]) * f;
      out[2] = a.rgb[2] + (b.rgb[2] - a.rgb[2]) * f;
      return;
    }
  }
  const last = stops[stops.length - 1]!;
  out[0] = last.rgb[0];
  out[1] = last.rgb[1];
  out[2] = last.rgb[2];
}
