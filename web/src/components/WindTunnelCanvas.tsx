import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type {
  AeroMode,
  CameraPreset,
  CarMeshData,
  ChassisMode,
  DisplayFieldMode,
  SmokeRakePreset,
  SmokeStyle,
} from '../types/aero';
import { applyF1GlbAppearance, loadF12026GlbRig, type F1GlbRig } from '../lib/f1GlbLoader';
import { applyDrivAerGlbAppearance, loadDrivAerGlbRig, type DrivAerGlbRig } from '../lib/drivaerGlbLoader';
import {
  buildDrivAerSdf,
  buildVolumetricSmokeRibbons,
  createPivWakePlane,
  loadF12026Sdf,
  type AeroSdfVolume,
  type PivWakePlane,
} from '../lib/windTunnelPhysics';
import { compute2DFallbackStreams, renderWindTunnel2DFrame } from '../lib/windTunnel2dFallback';

interface WindTunnelCanvasProps {
  mesh: CarMeshData | null;
  runId: number;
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
  visualExag: number;
  windSpeedMs: number;
  autoRotate: boolean;
  cameraPreset: CameraPreset;
  presetNonce: number;
}

const CAMERA_PRESETS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  aero_34:   { pos: [2.85,  1.94, 8.95], target: [-1.25, 0.92, 0.0] },
  side:      { pos: [-1.15, 1.32, 12.20], target: [-1.15, 0.92, 0.0] },
  rear_wake: { pos: [5.55,  1.76, 3.85], target: [-0.75, 0.82, 0.0] },
  underbody: { pos: [-3.85, 0.50, 3.45], target: [-0.25, 0.28, 0.0] },
  top_plan:  { pos: [-1.05, 12.40, 0.65], target: [-1.05, 0.25, 0.0] },
};

function computeResponsiveFov(width: number, height: number): number {
  const aspect = Math.max(0.42, width / Math.max(1, height));
  return aspect < 1.0 ? Math.min(58, 34 / Math.pow(aspect, 0.56)) : 34;
}

function getScaledPresetPose(preset: CameraPreset, width: number, height: number): { pos: THREE.Vector3; target: THREE.Vector3 } {
  const p = CAMERA_PRESETS[preset];
  const target = new THREE.Vector3(...p.target);
  const pos = new THREE.Vector3(...p.pos);
  const aspect = width / Math.max(1, height);
  // Center cleanly on the full car + upstream fan on narrow portrait phones so neither nose nor rear wing crops!
  if (aspect < 0.85) {
    if (preset === 'aero_34') {
      target.set(-0.65, 0.78, 0.0);
      pos.set(2.35, 1.88, 8.85);
    }
    const scale = 1.0 + (0.85 - Math.max(0.42, aspect)) * 1.48;
    pos.sub(target).multiplyScalar(scale).add(target);
  }
  return { pos, target };
}

function isSoftwareOrLowTierGpu(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (!dbg) return false;
    const raw = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '').toLowerCase();
    return /swiftshader|llvmpipe|software|basic render|mesa offscreen|angle.*warp/.test(raw);
  } catch {
    return false;
  }
}

// Device-safe Procedural Studio Environment (gracefully returns null on mobile/WebGL1 devices without half-float FBO!)
function tryCreateStudioEnvironment(renderer: THREE.WebGLRenderer): THREE.Texture | null {
  try {
    const gl = renderer.getContext();
    const isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
    const hasHalfFloat = isWebGL2
      ? Boolean(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))
      : Boolean(gl.getExtension('OES_texture_half_float') && gl.getExtension('EXT_color_buffer_half_float'));
    if (!hasHalfFloat) return null;

    const pmrem = new THREE.PMREMGenerator(renderer);
    pmrem.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x0c0f0e);

    const topStripMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.6, 3.6, 3.5) });
    for (const z of [-2.4, 2.4]) {
      const strip = new THREE.Mesh(new THREE.PlaneGeometry(14, 1.25), topStripMat);
      strip.position.set(0, 6.2, z);
      strip.rotation.x = Math.PI / 2;
      envScene.add(strip);
    }
    const keyPanel = new THREE.Mesh(
      new THREE.PlaneGeometry(7.2, 3.4),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(2.9, 2.85, 2.75) }),
    );
    keyPanel.position.set(-7.2, 3.2, 5.2);
    keyPanel.lookAt(0, 0.5, 0);
    envScene.add(keyPanel);

    const rimPanel = new THREE.Mesh(
      new THREE.PlaneGeometry(7.8, 2.6),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(2.2, 2.4, 2.7) }),
    );
    rimPanel.position.set(7.2, 2.8, -5.2);
    rimPanel.lookAt(0, 0.5, 0);
    envScene.add(rimPanel);

    const rt = pmrem.fromScene(envScene, 0.035);
    pmrem.dispose();
    envScene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        (obj.material as THREE.Material).dispose();
      }
    });
    return rt.texture;
  } catch {
    return null;
  }
}

// Real Architectural Formula 1 Wind-Tunnel Test Section Chamber:
// Moving brushed-steel rolling belt + boundary-layer suction slot + anodized structural test-section ribs +
// overhead recessed linear LED softbox ceiling bays + upstream contraction honeycomb flow-straightener!
function buildRealWindTunnelChamber(): {
  group: THREE.Group;
  ceilingGroup: THREE.Group;
  fanRotor: THREE.Group;
  beltMat: THREE.ShaderMaterial;
} {
  const group = new THREE.Group();
  const ceilingGroup = new THREE.Group();

  // 1. Moving Brushed-Steel Rolling-Road Floor & Cool-White Overhead LED Pool Reflection
  const floorGeo = new THREE.PlaneGeometry(28, 16);
  floorGeo.rotateX(-Math.PI / 2);

  const beltMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uWind: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorld;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorld = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uWind;
      varying vec3 vWorld;

      void main() {
        float dist = length((vWorld.xz - vec2(-0.8, 0.0)) * vec2(0.085, 0.16));
        float radialFade = 1.0 - smoothstep(0.55, 1.25, dist);

        // Rolling-road steel belt geometry: X in [-5.80, +5.20], Z in [-1.52, +1.52]
        float inBeltX = step(-5.80, vWorld.x) * step(vWorld.x, 5.20);
        float inBeltZ = step(abs(vWorld.z), 1.52);
        float inBelt = inBeltX * inBeltZ;

        // Moving brushed steel belt texture & speed-matched longitudinal laser ticks
        float beltX = vWorld.x - uTime * uWind * 4.8;
        float grain = 0.5 + 0.5 * sin(beltX * 26.0 + sin(vWorld.z * 58.0) * 1.4);
        float tickX = smoothstep(0.975, 1.0, fract(beltX * 2.0)) + smoothstep(0.025, 0.0, fract(beltX * 2.0));
        float deckGridX = smoothstep(0.985, 1.0, fract(vWorld.x * 1.0));
        float deckGridZ = smoothstep(0.985, 1.0, fract(vWorld.z * 1.0));

        // Boundary-layer suction slot directly downstream of the giant fan exit (X in [-5.96, -5.80])
        float suctionSlot = step(-5.96, vWorld.x) * step(vWorld.x, -5.80) * inBeltZ;
        float slotLouvers = step(0.45, fract(vWorld.x * 28.0));

        // Flush stainless steel guide rails along rolling belt perimeter + subtle centerline
        float railLine = smoothstep(0.026, 0.0, abs(abs(vWorld.z) - 1.52)) * inBeltX;
        float centerLine = smoothstep(0.011, 0.0, abs(vWorld.z)) * inBelt;

        // Soft grounded car contact shadow directly under vehicle footprint
        float foot = length(vWorld.xz * vec2(0.38, 0.94));
        float contactShadow = mix(0.18, 1.0, smoothstep(0.42, 1.18, foot));

        // Crisp cool-white overhead LED wind-tunnel ceiling reflection pool across the brushed-steel belt!
        float ledPool = exp(-vWorld.z * vWorld.z * 0.28) * smoothstep(-6.8, -4.2, vWorld.x) * (1.0 - smoothstep(3.8, 6.4, vWorld.x)) * 0.16;

        vec3 obsidianBg = vec3(0.0549, 0.0667, 0.0627); // #0E1110 outer fade
        vec3 steelBelt = vec3(0.16, 0.185, 0.205) + vec3(0.014 * grain) + vec3(ledPool * 0.94, ledPool * 0.98, ledPool * 1.05);
        vec3 outerDeck = vec3(0.095, 0.112, 0.125) + vec3(0.025 * (deckGridX + deckGridZ)) + vec3(ledPool * 0.45);

        vec3 col = mix(outerDeck, steelBelt, inBelt) * contactShadow;
        col = mix(col, vec3(0.04, 0.048, 0.055) + vec3(0.05 * slotLouvers), suctionSlot);
        col += vec3(0.92, 0.96, 1.00) * tickX * 0.07 * inBelt * contactShadow;
        col += vec3(0.72, 0.78, 0.84) * railLine * 0.55;
        col += vec3(0.78, 0.22, 0.18) * centerLine * 0.22;

        col = mix(obsidianBg, col, radialFade);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const floor = new THREE.Mesh(floorGeo, beltMat);
  floor.position.y = -0.004;
  group.add(floor);

  // 2. Crisp Cool-White-Lit Architectural Wind-Tunnel Chamber (Inspired by Modern Motorsport & Acrylic LED Wind Tunnels!)
  const ribMat = new THREE.MeshStandardMaterial({ color: 0x2a3136, roughness: 0.40, metalness: 0.65 });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0x4b565e, roughness: 0.30, metalness: 0.78 });
  const ledMat = new THREE.MeshBasicMaterial({ color: 0xf7fbff });
  const ledGlowMat = new THREE.MeshBasicMaterial({ color: 0xdcecff, transparent: true, opacity: 0.34, depthWrite: false, side: THREE.DoubleSide });

  const tunnelHalfW = 6.20;
  const tunnelH = 3.68;

  // Periodic architectural portal frames spanning full lengthened chamber (X = -7.0 .. +6.0)
  for (const xPos of [-7.0, -3.8, -0.6, 2.6, 5.8]) {
    const farCol = new THREE.Mesh(new THREE.BoxGeometry(0.16, tunnelH, 0.22), ribMat);
    farCol.position.set(xPos, tunnelH * 0.5, -tunnelHalfW);
    group.add(farCol);

    if (xPos <= -6.9 || xPos >= 5.7) {
      const nearCol = new THREE.Mesh(new THREE.BoxGeometry(0.16, tunnelH, 0.22), ribMat);
      nearCol.position.set(xPos, tunnelH * 0.5, tunnelHalfW);
      group.add(nearCol);
    }

    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.16, tunnelHalfW * 2 + 0.24), ribMat);
    beam.position.set(xPos, tunnelH, 0);
    ceilingGroup.add(beam);
  }

  // Cool-White Top-Lit Slotted Acoustic Back Wall Shader (authentic bright white overhead LED falloff + diagonal baffle louvers like reference photo!)
  const farWallMat = new THREE.ShaderMaterial({
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorld;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorld = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorld;
      void main() {
        // Vertical cool-white light wash spilling down from the bright linear overhead LED bar
        float topWash = pow(clamp(vUv.y, 0.0, 1.0), 1.45);
        float centerX = smoothstep(0.0, 0.20, vUv.x) * (1.0 - smoothstep(0.80, 1.0, vUv.x));
        float ledIntensity = topWash * (0.45 + 0.55 * centerX);

        // Crisp subtle diagonal wind-tunnel acoustic baffle ribs catching the cool-white top light (just like reference!)
        float diag = 0.5 + 0.5 * sin((vWorld.x * 9.5 + vWorld.y * 8.5) * 1.65);
        float ribHighlight = smoothstep(0.35, 0.85, diag) * 0.11 * topWash;

        // Horizontal datum calibration grooves
        float hSlot = smoothstep(0.96, 1.0, fract(vWorld.y * 2.0)) * 0.04;

        // Clean cool studio slate-white gradient (keeps bright car & white smoke crisp with high-end contrast!)
        vec3 wallDark = vec3(0.075, 0.090, 0.105);
        vec3 wallLit  = vec3(0.32, 0.37, 0.43);
        vec3 col = mix(wallDark, wallLit, ledIntensity) + vec3(ribHighlight * 0.94, ribHighlight * 0.98, ribHighlight * 1.06) + vec3(hSlot);

        // Edge fade at far upstream/downstream ends so tunnel dissolves cleanly into studio background
        float edgeFade = smoothstep(0.0, 0.10, vUv.x) * (1.0 - smoothstep(0.90, 1.0, vUv.x));
        col = mix(vec3(0.0549, 0.0667, 0.0627), col, edgeFade);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const farWall = new THREE.Mesh(new THREE.PlaneGeometry(16.0, tunnelH), farWallMat);
  farWall.position.set(-0.5, tunnelH * 0.5, -(tunnelHalfW + 0.06));
  group.add(farWall);

  // Subtle etched tunnel station calibration band along the far acoustic wall (-4M .. +4M)
  const scaleCanvas = document.createElement('canvas');
  scaleCanvas.width = 1024;
  scaleCanvas.height = 128;
  const sc = scaleCanvas.getContext('2d')!;
  sc.clearRect(0, 0, 1024, 128);
  sc.strokeStyle = 'rgba(235, 244, 255, 0.34)';
  sc.fillStyle = 'rgba(235, 244, 255, 0.48)';
  sc.font = '500 22px monospace';
  sc.textAlign = 'center';
  for (let m = -4; m <= 4; m++) {
    const px = 512 + m * 102;
    sc.lineWidth = m === 0 ? 2.5 : 1.2;
    sc.beginPath();
    sc.moveTo(px, m % 2 === 0 ? 64 : 84);
    sc.lineTo(px, 114);
    sc.stroke();
    if (m % 2 === 0) {
      const label = m === 0 ? '0.0M' : `${m > 0 ? '+' : ''}${m}M`;
      sc.fillText(label, px, 48);
    }
  }
  const scaleTex = new THREE.CanvasTexture(scaleCanvas);
  const scaleBand = new THREE.Mesh(
    new THREE.PlaneGeometry(10.0, 0.55),
    new THREE.MeshBasicMaterial({ map: scaleTex, transparent: true, opacity: 0.60, depthWrite: false }),
  );
  scaleBand.position.set(0, 1.32, -(tunnelHalfW - 0.09));
  group.add(scaleBand);

  // Longitudinal upper ceiling gantry rails
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(13.6, 0.08, 0.12), trimMat);
    rail.position.set(-0.5, tunnelH - 0.16, side * (tunnelHalfW - 0.18));
    ceilingGroup.add(rail);
  }

  // Bright Crisp Cool-White Overhead Linear Wind-Tunnel LED Light Bars + Soft Halo Bloom Strips (reference photo look!)
  for (const zLed of [-2.4, 0.0, 2.4]) {
    const housing = new THREE.Mesh(new THREE.BoxGeometry(12.2, 0.07, 0.32), ribMat);
    housing.position.set(-0.5, tunnelH - 0.04, zLed);
    ceilingGroup.add(housing);
    const diffuser = new THREE.Mesh(new THREE.PlaneGeometry(11.8, 0.22), ledMat);
    diffuser.position.set(-0.5, tunnelH - 0.08, zLed);
    diffuser.rotation.x = Math.PI / 2;
    ceilingGroup.add(diffuser);
    const glowHalo = new THREE.Mesh(new THREE.PlaneGeometry(12.0, 0.58), ledGlowMat);
    glowHalo.position.set(-0.5, tunnelH - 0.10, zLed);
    glowHalo.rotation.x = Math.PI / 2;
    ceilingGroup.add(glowHalo);
  }
  // Dedicated crisp white wall-washer LED tube directly along the top of the far acoustic wall (casts the iconic top light bar!)
  const wallLedBar = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 13.0, 12), ledMat);
  wallLedBar.rotation.z = Math.PI / 2;
  wallLedBar.position.set(-0.5, tunnelH - 0.18, -(tunnelHalfW - 0.24));
  ceilingGroup.add(wallLedBar);

  group.add(ceilingGroup);

  // 3. Giant 3.36 m Industrial Formula 1 Wind-Tunnel Turbine Fan + Hexagonal Honeycomb Flow-Straightener (set cleanly back at x = -6.45 m!)
  // Generous 3.0 m laminar settling zone between fan exit (x = -5.96 m) and F1 front wing (x = -2.94 m) so white smoke pours across the ENTIRE fan face!
  const fanGroup = new THREE.Group();
  const fanX = -6.45;
  const fanCenterY = 1.46;
  const fanR = 1.68;

  const shroudMat = new THREE.MeshStandardMaterial({ color: 0x262e34, roughness: 0.32, metalness: 0.78, side: THREE.DoubleSide });
  const flangeMat = new THREE.MeshStandardMaterial({ color: 0x4c5862, roughness: 0.24, metalness: 0.86 });
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0x333c44, roughness: 0.26, metalness: 0.68 });
  const tipStripMat = new THREE.MeshBasicMaterial({ color: 0xc83226 });
  const hubMat = new THREE.MeshStandardMaterial({ color: 0x8d9aa4, roughness: 0.20, metalness: 0.88 });
  const ledRingMat = new THREE.MeshBasicMaterial({ color: 0xf4faff });

  // Outer cylindrical turbine duct housing (aligned along X axis; bottom clears floor cleanly with zero blade clipping!)
  const ductGeo = new THREE.CylinderGeometry(fanR + 0.09, fanR + 0.13, 0.96, 48, 1, true);
  ductGeo.rotateZ(Math.PI / 2);
  const ductMesh = new THREE.Mesh(ductGeo, shroudMat);
  ductMesh.position.set(fanX, fanCenterY, 0);
  fanGroup.add(ductMesh);

  // Dark acoustic turbine plenum backing so spinning carbon blades silhouette cleanly
  const backDisk = new THREE.Mesh(
    new THREE.CircleGeometry(fanR + 0.08, 48),
    new THREE.MeshBasicMaterial({ color: 0x080b0b }),
  );
  backDisk.rotation.y = Math.PI / 2;
  backDisk.position.set(fanX - 0.46, fanCenterY, 0);
  fanGroup.add(backDisk);

  // Subtle backlit cyan-slate turbine ring inside the plenum behind the rotor
  const backGlowRing = new THREE.Mesh(
    new THREE.TorusGeometry(fanR * 0.84, 0.026, 10, 48),
    new THREE.MeshBasicMaterial({ color: 0x42827a, transparent: true, opacity: 0.65 }),
  );
  backGlowRing.rotation.y = Math.PI / 2;
  backGlowRing.position.set(fanX - 0.32, fanCenterY, 0);
  fanGroup.add(backGlowRing);

  // Machined front bellmouth exit lip & rear structural flange rings
  const frontLip = new THREE.Mesh(new THREE.TorusGeometry(fanR + 0.08, 0.085, 16, 48), flangeMat);
  frontLip.rotation.y = Math.PI / 2;
  frontLip.position.set(fanX + 0.46, fanCenterY, 0);
  fanGroup.add(frontLip);

  const rearLip = new THREE.Mesh(new THREE.TorusGeometry(fanR + 0.12, 0.075, 14, 48), shroudMat);
  rearLip.rotation.y = Math.PI / 2;
  rearLip.position.set(fanX - 0.44, fanCenterY, 0);
  fanGroup.add(rearLip);

  // Recessed illuminated LED halo ring inside the turbine mouth
  const frontLedRing = new THREE.Mesh(new THREE.TorusGeometry(fanR - 0.01, 0.020, 10, 48), ledRingMat);
  frontLedRing.rotation.y = Math.PI / 2;
  frontLedRing.position.set(fanX + 0.36, fanCenterY, 0);
  fanGroup.add(frontLedRing);

  // Side structural A-frame pedestals anchored strictly OUTSIDE the circular turbine shroud (0% blade interference!)
  for (const side of [-1, 1]) {
    const foot = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.14, 0.38), shroudMat);
    foot.position.set(fanX, 0.07, side * (fanR + 0.16));
    fanGroup.add(foot);

    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.76, fanCenterY * 0.92, 0.16), flangeMat);
    leg.position.set(fanX, fanCenterY * 0.48, side * (fanR + 0.12));
    fanGroup.add(leg);
  }
  // Thin flush floor sill strictly below the circular lip (y = 0..0.025)
  const sill = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.024, (fanR + 0.25) * 2), shroudMat);
  sill.position.set(fanX, 0.012, 0);
  fanGroup.add(sill);

  // 4 radial aerodynamic stator vanes supporting the central drive motor behind the rotor
  for (let i = 0; i < 4; i++) {
    const ang = (i * Math.PI) / 2 + Math.PI / 4;
    const vane = new THREE.Mesh(new THREE.BoxGeometry(0.14, fanR * 1.94, 0.038), flangeMat);
    vane.position.set(fanX - 0.20, fanCenterY, 0);
    vane.rotation.x = ang;
    fanGroup.add(vane);
  }

  // Rotating 12-Blade Pitched Carbon-Fiber Rotor Assembly + Machined Bullet Spinner Nose Cone!
  const fanRotor = new THREE.Group();
  fanRotor.position.set(fanX + 0.06, fanCenterY, 0);

  const hubCyl = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.34, 0.44, 24), hubMat);
  hubCyl.rotation.z = Math.PI / 2;
  fanRotor.add(hubCyl);

  const noseCone = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.44, 24), hubMat);
  noseCone.rotation.z = -Math.PI / 2;
  noseCone.position.set(0.42, 0, 0);
  fanRotor.add(noseCone);

  const capBolt = new THREE.Mesh(new THREE.SphereGeometry(0.058, 12, 12), tipStripMat);
  capBolt.position.set(0.62, 0, 0);
  fanRotor.add(capBolt);

  const nBlades = 12;
  const bladeLen = fanR - 0.35;
  const bladeGeo = new THREE.BoxGeometry(0.034, bladeLen, 0.27);
  const leadGeo = new THREE.BoxGeometry(0.038, bladeLen, 0.032);
  const tipGeo = new THREE.BoxGeometry(0.038, 0.075, 0.272);

  for (let b = 0; b < nBlades; b++) {
    const holder = new THREE.Group();
    holder.rotation.x = (b / nBlades) * Math.PI * 2;

    const pitchGroup = new THREE.Group();
    pitchGroup.position.set(0.06, 0.30 + bladeLen * 0.5, 0);
    // 32 deg aerodynamic blade pitch driving laminar airflow straight forward along +X!
    pitchGroup.rotation.y = 0.56;

    const blade = new THREE.Mesh(bladeGeo, bladeMat);
    const leadEdge = new THREE.Mesh(leadGeo, hubMat);
    leadEdge.position.set(0, 0, 0.125);
    const tipBand = new THREE.Mesh(tipGeo, tipStripMat);
    tipBand.position.set(0, bladeLen * 0.5 - 0.045, 0);

    pitchGroup.add(blade, leadEdge, tipBand);
    holder.add(pitchGroup);
    fanRotor.add(holder);
  }
  fanGroup.add(fanRotor);

  // Translucent Hexagonal Honeycomb Flow-Straightener Grille mounted flush across the turbine exit (x = -4.24 m)
  const hexCanvas = document.createElement('canvas');
  hexCanvas.width = 256;
  hexCanvas.height = 256;
  const hctx = hexCanvas.getContext('2d')!;
  hctx.clearRect(0, 0, 256, 256);
  hctx.strokeStyle = 'rgba(186, 204, 200, 0.56)';
  hctx.lineWidth = 2.0;
  const rHex = 10;
  const dxHex = rHex * 1.5;
  const dyHex = rHex * Math.sqrt(3);
  for (let row = -1; row < 18; row++) {
    for (let col = -1; col < 20; col++) {
      const cxH = col * dxHex;
      const cyH = row * dyHex + (col % 2 === 0 ? 0 : dyHex * 0.5);
      hctx.beginPath();
      for (let k = 0; k < 6; k++) {
        const a = (k * Math.PI) / 3;
        const px = cxH + rHex * Math.cos(a);
        const py = cyH + rHex * Math.sin(a);
        if (k === 0) hctx.moveTo(px, py);
        else hctx.lineTo(px, py);
      }
      hctx.closePath();
      hctx.stroke();
    }
  }
  const hexTex = new THREE.CanvasTexture(hexCanvas);
  hexTex.wrapS = THREE.RepeatWrapping;
  hexTex.wrapT = THREE.RepeatWrapping;
  hexTex.repeat.set(1.7, 1.7);

  const honeycombGrille = new THREE.Mesh(
    new THREE.CircleGeometry(fanR + 0.02, 48),
    new THREE.MeshBasicMaterial({ map: hexTex, transparent: true, opacity: 0.40, depthWrite: false, side: THREE.DoubleSide }),
  );
  honeycombGrille.rotation.y = Math.PI / 2;
  honeycombGrille.position.set(fanX + 0.47, fanCenterY, 0);
  fanGroup.add(honeycombGrille);

  // Sleek stainless concentric protective rings across exit grille
  for (const rWire of [0.58, 1.08]) {
    const wire = new THREE.Mesh(new THREE.TorusGeometry(rWire, 0.009, 8, 40), flangeMat);
    wire.rotation.y = Math.PI / 2;
    wire.position.set(fanX + 0.48, fanCenterY, 0);
    fanGroup.add(wire);
  }

  group.add(fanGroup);

  return { group, ceilingGroup, fanRotor, beltMat };
}

export function WindTunnelCanvas({
  mesh,
  runId,
  chassisMode,
  fieldMode,
  aeroMode,
  smokePreset,
  smokeStyle,
  rakeZ,
  showStreamlines,
  showPivPlane,
  pivPlaneX,
  morphBlend,
  visualExag,
  windSpeedMs,
  autoRotate,
  cameraPreset,
  presetNonce,
}: WindTunnelCanvasProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [fallback2DMode, setFallback2DMode] = useState<boolean>(false);

  const stateRef = useRef({
    chassisMode,
    runId,
    fieldMode,
    aeroMode,
    smokePreset,
    smokeStyle,
    rakeZ,
    showStreamlines,
    showPivPlane,
    pivPlaneX,
    morphBlend,
    visualExag,
    windSpeedMs,
    autoRotate,
    mesh,
  });
  stateRef.current = {
    chassisMode,
    runId,
    fieldMode,
    aeroMode,
    smokePreset,
    smokeStyle,
    rakeZ,
    showStreamlines,
    showPivPlane,
    pivPlaneX,
    morphBlend,
    visualExag,
    windSpeedMs,
    autoRotate,
    mesh,
  };

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const camGoalRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  const f1RigRef = useRef<F1GlbRig | null>(null);
  const f1SdfRef = useRef<AeroSdfVolume | null>(null);
  const daRigRef = useRef<DrivAerGlbRig | null>(null);
  const activeSdfRef = useRef<AeroSdfVolume | null>(null);
  const smokeRibbonsRef = useRef<{ group: THREE.Group; mat: THREE.ShaderMaterial } | null>(null);
  const pivPlaneRef = useRef<PivWakePlane | null>(null);

  const rebuildSmokeAndPiv = () => {
    const scene = sceneRef.current;
    if (!scene) return;
    const s = stateRef.current;
    const sdf = activeSdfRef.current;

    if (smokeRibbonsRef.current) {
      scene.remove(smokeRibbonsRef.current.group);
      smokeRibbonsRef.current.group.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
          else o.material.dispose();
        }
      });
      smokeRibbonsRef.current = null;
    }

    if (!sdf) return;

    const isMobileNow = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || window.innerWidth < 768;
    const ribbons = buildVolumetricSmokeRibbons(sdf, s.chassisMode, s.aeroMode, s.smokePreset, s.smokeStyle, s.rakeZ, isMobileNow);
    ribbons.group.visible = s.showStreamlines;
    scene.add(ribbons.group);
    smokeRibbonsRef.current = ribbons;

    if (pivPlaneRef.current) {
      pivPlaneRef.current.group.visible = s.showPivPlane;
      if (s.showPivPlane) {
        pivPlaneRef.current.updateSlice(s.pivPlaneX, sdf, s.chassisMode, s.aeroMode);
      }
    }
  };

  // 1. Initialize universal WebGL 2 renderer OR seamless Zero-GPU HTML5 2D Canvas fallback!
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;

    const force2D = new URLSearchParams(window.location.search).get('render') === '2d';
    const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || window.innerWidth < 768;

    let renderer: THREE.WebGLRenderer | null = null;
    if (!force2D && !fallback2DMode) {
      try {
        renderer = new THREE.WebGLRenderer({
          antialias: !isMobile,
          powerPreference: 'default',
          failIfMajorPerformanceCaveat: false,
        });
      } catch {
        renderer = null;
      }
    }

    // Automatic Zero-GPU HTML5 2D Canvas Fallback (works on 100% of browsers even with WebGL2 disabled / headless!)
    if (!renderer) {
      if (!fallback2DMode) setFallback2DMode(true);
      const canvas2d = document.createElement('canvas');
      canvas2d.style.width = '100%';
      canvas2d.style.height = '100%';
      canvas2d.style.display = 'block';
      host.appendChild(canvas2d);

      const ctx2d = canvas2d.getContext('2d');
      let dpr = Math.min(window.devicePixelRatio || 1, 2);
      const syncSize = () => {
        dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, host.clientWidth);
        const h = Math.max(1, host.clientHeight);
        canvas2d.width = Math.round(w * dpr);
        canvas2d.height = Math.round(h * dpr);
      };
      syncSize();
      const ro2d = new ResizeObserver(syncSize);
      ro2d.observe(host);

      let streams2d = compute2DFallbackStreams(null, stateRef.current.chassisMode, stateRef.current.aeroMode, stateRef.current.smokePreset);
      let lastKey = '';

      void loadF12026Sdf()
        .then((sdf) => {
          if (disposed) return;
          f1SdfRef.current = sdf;
          if (stateRef.current.chassisMode === 'f1_26') {
            activeSdfRef.current = sdf;
            lastKey = '';
          }
        })
        .catch(() => {
          // Potential-flow dome still renders cleanly even without SDF binary
        });

      const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      let raf2d = 0;
      let simT = 0;
      let fanA = 0;
      let wheelA = 0;
      let prevT = performance.now();

      const loop2d = (now: number) => {
        raf2d = requestAnimationFrame(loop2d);
        const dt = Math.min(0.05, (now - prevT) / 1000);
        prevT = now;

        const s = stateRef.current;
        const wf = reducedMotion ? 0 : s.windSpeedMs / 50.0;
        simT += dt * wf;
        if (!reducedMotion) {
          fanA -= dt * (s.showStreamlines ? 5.8 * wf : 0.65);
          wheelA += dt * (s.windSpeedMs / 0.36) * 0.28;
        }

        if (s.chassisMode === 'drivaer' && s.mesh && activeSdfRef.current !== buildDrivAerSdf(s.mesh)) {
          activeSdfRef.current = buildDrivAerSdf(s.mesh);
        } else if (s.chassisMode === 'f1_26' && f1SdfRef.current) {
          activeSdfRef.current = f1SdfRef.current;
        }

        const key = `${s.chassisMode}|${s.aeroMode}|${s.smokePreset}|${activeSdfRef.current ? 'sdf' : 'none'}|${s.runId}`;
        if (key !== lastKey) {
          lastKey = key;
          streams2d = compute2DFallbackStreams(activeSdfRef.current, s.chassisMode, s.aeroMode, s.smokePreset);
        }

        if (ctx2d) {
          ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
          renderWindTunnel2DFrame(ctx2d, host.clientWidth, host.clientHeight, s, streams2d, simT, fanA, wheelA);
        }
      };
      raf2d = requestAnimationFrame(loop2d);

      return () => {
        disposed = true;
        cancelAnimationFrame(raf2d);
        ro2d.disconnect();
        if (canvas2d.parentNode === host) host.removeChild(canvas2d);
      };
    }

    const activeRenderer = renderer;
    const lowTier = isMobile || isSoftwareOrLowTierGpu(activeRenderer);
    activeRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, lowTier ? 1.15 : 1.75));
    activeRenderer.setSize(Math.max(1, host.clientWidth), Math.max(1, host.clientHeight));
    activeRenderer.outputColorSpace = THREE.SRGBColorSpace;
    activeRenderer.toneMapping = THREE.ACESFilmicToneMapping;
    activeRenderer.toneMappingExposure = 1.14;
    host.appendChild(activeRenderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setFallback2DMode(true);
    };
    const onContextRestored = () => setFallback2DMode(false);
    activeRenderer.domElement.addEventListener('webglcontextlost', onContextLost, false);
    activeRenderer.domElement.addEventListener('webglcontextrestored', onContextRestored, false);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0e1110);
    scene.fog = new THREE.Fog(0x0e1110, 18.0, 36.0);
    sceneRef.current = scene;

    const initW = Math.max(1, host.clientWidth);
    const initH = Math.max(1, host.clientHeight);
    const camera = new THREE.PerspectiveCamera(computeResponsiveFov(initW, initH), initW / initH, 0.1, 60);
    const p0 = getScaledPresetPose('aero_34', initW, initH);
    camera.position.copy(p0.pos);
    cameraRef.current = camera;

    // Device-safe PMREM reflection map (gracefully skipped on phones, WebGL1 & software renderers without breaking render!)
    const envTex = lowTier ? null : tryCreateStudioEnvironment(activeRenderer);
    if (envTex) scene.environment = envTex;

    // Crisp Cool-White Wind-Tunnel Overhead Studio Lighting (bright daylight-white laboratory illumination!)
    scene.add(new THREE.HemisphereLight(0xf6faff, 0x242c34, envTex ? 0.95 : 1.35));

    const overheadKey = new THREE.DirectionalLight(0xffffff, envTex ? 2.9 : 3.4);
    overheadKey.position.set(-1.5, 8.2, 2.2);
    scene.add(overheadKey);

    const frontKey = new THREE.DirectionalLight(0xf4f9ff, envTex ? 2.1 : 2.5);
    frontKey.position.set(-6.8, 3.6, 5.2);
    scene.add(frontKey);

    const rearRim = new THREE.DirectionalLight(0xdcebff, envTex ? 1.8 : 2.2);
    rearRim.position.set(6.8, 3.2, -4.6);
    scene.add(rearRim);

    const controls = new OrbitControls(camera, activeRenderer.domElement);
    controls.target.copy(p0.target);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.minDistance = 2.4;
    controls.maxDistance = 16.5;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.update();
    controlsRef.current = controls;

    const cancelPresetGlide = () => {
      camGoalRef.current = null;
    };
    controls.addEventListener('start', cancelPresetGlide);

    // Mount Real Architectural Wind-Tunnel Chamber + Giant Spinning Turbine Fan + Moving Steel Belt!
    const { group: tunnelGroup, ceilingGroup, fanRotor, beltMat } = buildRealWindTunnelChamber();
    scene.add(tunnelGroup);

    const piv = createPivWakePlane();
    piv.group.visible = stateRef.current.showPivPlane;
    scene.add(piv.group);
    pivPlaneRef.current = piv;

    // Load 2026 F1 GLB + exact 3D SDF in parallel
    void Promise.all([loadF12026GlbRig(), loadF12026Sdf()])
      .then(([rig, sdf]) => {
        if (disposed) {
          rig.dispose();
          return;
        }
        const s = stateRef.current;
        f1RigRef.current = rig;
        f1SdfRef.current = sdf;
        rig.group.visible = s.chassisMode === 'f1_26';
        applyF1GlbAppearance(rig, s.mesh, s.fieldMode, s.morphBlend, s.visualExag, s.aeroMode);
        scene.add(rig.group);

        if (s.chassisMode === 'f1_26') {
          activeSdfRef.current = sdf;
          rebuildSmokeAndPiv();
        }
      })
      .catch((err) => {
        console.error('Failed to load 2026 F1 GLB/SDF:', err);
      });

    const ro = new ResizeObserver(() => {
      if (!host) return;
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      camera.fov = computeResponsiveFov(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      activeRenderer.setSize(w, h);
    });
    ro.observe(host);

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    let simTime = 0;
    let prevTs = performance.now();

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, (now - prevTs) / 1000);
      prevTs = now;

      const s = stateRef.current;
      const windFactor = reducedMotion ? 0 : s.windSpeedMs / 38.89;
      simTime += dt * windFactor;

      if (beltMat.uniforms.uTime && beltMat.uniforms.uWind) {
        beltMat.uniforms.uTime.value = simTime;
        beltMat.uniforms.uWind.value = s.showStreamlines ? windFactor : 0.22 * windFactor;
      }

      // Spin giant upstream wind-tunnel turbine rotor cleanly proportional to real wind speed!
      if (!reducedMotion) {
        const fanRate = s.showStreamlines ? 5.8 * (s.windSpeedMs / 50.0) : 0.65;
        fanRotor.rotation.x -= dt * fanRate;
      }

      if (f1RigRef.current && f1RigRef.current.group.visible && !reducedMotion) {
        const spin = (s.windSpeedMs / 0.36) * dt * 0.26;
        for (const w of f1RigRef.current.wheels) {
          w.rotation.z -= spin;
        }
      }

      if (smokeRibbonsRef.current) {
        smokeRibbonsRef.current.group.visible = s.showStreamlines;
        if (smokeRibbonsRef.current.mat.uniforms.uTime) {
          smokeRibbonsRef.current.mat.uniforms.uTime.value = simTime;
        }
        if (smokeRibbonsRef.current.mat.uniforms.uVelocityMode) {
          smokeRibbonsRef.current.mat.uniforms.uVelocityMode.value = s.smokeStyle === 'velocity' ? 1.0 : 0.0;
        }
      }

      if (camGoalRef.current) {
        const k = reducedMotion ? 1 : 1 - Math.exp(-dt * 7.2);
        camera.position.lerp(camGoalRef.current.pos, k);
        controls.target.lerp(camGoalRef.current.target, k);
        if (camera.position.distanceTo(camGoalRef.current.pos) < 0.015) {
          camGoalRef.current = null;
        }
      }

      controls.autoRotate = s.autoRotate && !reducedMotion && !camGoalRef.current;
      controls.autoRotateSpeed = 0.45;
      controls.update();
      // Cutaway ceiling automatically when looking from above (Plan top-down preset) so car stays 100% unobstructed!
      ceilingGroup.visible = camera.position.y < 3.25;
      activeRenderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('start', cancelPresetGlide);
      activeRenderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      activeRenderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      f1RigRef.current?.dispose();
      daRigRef.current?.dispose();
      piv.dispose();
      envTex?.dispose();
      activeRenderer.dispose();
      if (activeRenderer.domElement.parentNode === host) {
        host.removeChild(activeRenderer.domElement);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fallback2DMode]);

  // 2. Switch cleanly between 173k-tri F1-26 GLB and REAL Class-A OpenFOAM DrivAerML CAD GLBs (zero polka dots!)
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    let cancelled = false;

    if (chassisMode === 'f1_26') {
      if (daRigRef.current) daRigRef.current.group.visible = false;
      if (f1RigRef.current) {
        f1RigRef.current.group.visible = true;
        applyF1GlbAppearance(f1RigRef.current, mesh, fieldMode, morphBlend, visualExag, aeroMode);
      }
      activeSdfRef.current = f1SdfRef.current;
      rebuildSmokeAndPiv();
      return;
    }

    // DrivAerML Class-A CAD mode
    if (f1RigRef.current) f1RigRef.current.group.visible = false;

    const targetModelId = [350, 11, 428, 19, 337].includes(runId) ? runId : 350;
    const mountDrivAer = (rig: DrivAerGlbRig) => {
      if (cancelled) return;
      rig.group.visible = true;
      applyDrivAerGlbAppearance(rig, stateRef.current.mesh, stateRef.current.fieldMode, stateRef.current.morphBlend, stateRef.current.visualExag);
      if (stateRef.current.mesh) {
        activeSdfRef.current = buildDrivAerSdf(stateRef.current.mesh);
        rebuildSmokeAndPiv();
      }
    };

    if (daRigRef.current && daRigRef.current.runId === targetModelId) {
      mountDrivAer(daRigRef.current);
    } else {
      void loadDrivAerGlbRig(targetModelId)
        .then((rig) => {
          if (cancelled || !sceneRef.current) {
            rig.dispose();
            return;
          }
          if (daRigRef.current) {
            sceneRef.current.remove(daRigRef.current.group);
            daRigRef.current.dispose();
          }
          sceneRef.current.add(rig.group);
          daRigRef.current = rig;
          mountDrivAer(rig);
        })
        .catch((err) => {
          console.error('Failed to load DrivAerML Class-A GLB:', err);
        });
    }

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chassisMode, runId, mesh]);

  // 3. Recompute silky RK4 smoke ribbons whenever 2026 Active Aero, Smoke Preset, or Lateral Rake Sweep Z changes!
  useEffect(() => {
    rebuildSmokeAndPiv();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [aeroMode, smokePreset, rakeZ]);

  // 4. Update Motorized Traversing PIV Laser Wake Plane slice
  useEffect(() => {
    if (!pivPlaneRef.current) return;
    pivPlaneRef.current.group.visible = showPivPlane;
    if (showPivPlane) {
      pivPlaneRef.current.updateSlice(pivPlaneX, activeSdfRef.current, chassisMode, aeroMode);
    }
  }, [showPivPlane, pivPlaneX, chassisMode, aeroMode]);

  // 5. Fast live appearance / CUDA surface / Active Aero wing pitch updates
  useEffect(() => {
    if (chassisMode === 'f1_26' && f1RigRef.current) {
      applyF1GlbAppearance(f1RigRef.current, mesh, fieldMode, morphBlend, visualExag, aeroMode);
    } else if (chassisMode === 'drivaer' && daRigRef.current) {
      applyDrivAerGlbAppearance(daRigRef.current, mesh, fieldMode, morphBlend, visualExag);
    }
  }, [chassisMode, fieldMode, morphBlend, visualExag, aeroMode, mesh]);

  // 6. Interruptible camera preset glide (responsive to portrait mobile vs landscape desktop!)
  useEffect(() => {
    if (presetNonce === 0) return;
    const host = hostRef.current;
    const w = Math.max(1, host?.clientWidth ?? window.innerWidth);
    const h = Math.max(1, host?.clientHeight ?? window.innerHeight);
    camGoalRef.current = getScaledPresetPose(cameraPreset, w, h);
  }, [cameraPreset, presetNonce]);

  return (
    <div
      ref={hostRef}
      className="tunnel-canvas"
      aria-label={
        chassisMode === 'f1_26'
          ? 'Interactive 3D 2026 FIA Formula 1 Wind Tunnel'
          : 'Interactive 3D DrivAerML OpenFOAM HRLES Wind Tunnel'
      }
    >
      {fallback2DMode && (
        <div
          className="mono"
          role="status"
          style={{
            position: 'absolute',
            right: 20,
            bottom: 88,
            zIndex: 9,
            padding: '5px 11px',
            borderRadius: 999,
            background: 'rgba(14, 17, 16, 0.78)',
            border: '1px solid rgba(255,255,255,0.12)',
            fontSize: 10.5,
            color: 'rgba(244,245,242,0.72)',
            pointerEvents: 'none',
          }}
        >
          2D Aero Engine · Zero-GPU Fallback
        </div>
      )}
    </div>
  );
}
