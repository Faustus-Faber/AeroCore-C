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
  aero_34:   { pos: [-5.35, 1.56, 3.95], target: [-0.20, 0.42, 0.0] },
  side:      { pos: [-0.15, 0.94, 9.20], target: [-0.15, 0.48, 0.0] },
  rear_wake: { pos: [5.45,  1.56, 3.55], target: [0.15,  0.46, 0.0] },
  underbody: { pos: [-4.50, 0.46, 3.00], target: [-0.10, 0.24, 0.0] },
  top_plan:  { pos: [-0.15, 10.60, 0.65], target: [-0.15, 0.25, 0.0] },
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
  // Pull camera cleanly back on narrow portrait phones so the entire 5.6 m F1 car fits nose-to-tail!
  if (aspect < 0.85) {
    const scale = 1.0 + (0.85 - Math.max(0.42, aspect)) * 1.48;
    if (preset === 'aero_34') target.x -= 0.22;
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
  beltMat: THREE.ShaderMaterial;
} {
  const group = new THREE.Group();
  const ceilingGroup = new THREE.Group();

  // 1. Moving Brushed-Steel Rolling-Road Floor & Flush Track Rails
  const floorGeo = new THREE.PlaneGeometry(24, 14);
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
        float dist = length(vWorld.xz * vec2(0.11, 0.20));
        float radialFade = 1.0 - smoothstep(0.45, 1.15, dist);

        // Rolling-road steel belt geometry: X in [-3.40, +4.80], Z in [-1.38, +1.38]
        float inBeltX = step(-3.40, vWorld.x) * step(vWorld.x, 4.80);
        float inBeltZ = step(abs(vWorld.z), 1.38);
        float inBelt = inBeltX * inBeltZ;

        // Moving brushed steel belt texture & speed-matched longitudinal laser ticks
        float beltX = vWorld.x - uTime * uWind * 4.8;
        float grain = 0.5 + 0.5 * sin(beltX * 26.0 + sin(vWorld.z * 58.0) * 1.4);
        float tickX = smoothstep(0.975, 1.0, fract(beltX * 2.0)) + smoothstep(0.025, 0.0, fract(beltX * 2.0));
        float deckGridX = smoothstep(0.985, 1.0, fract(vWorld.x * 1.0));
        float deckGridZ = smoothstep(0.985, 1.0, fract(vWorld.z * 1.0));

        // Boundary-layer suction slot directly upstream of moving steel belt (X in [-3.56, -3.40])
        float suctionSlot = step(-3.56, vWorld.x) * step(vWorld.x, -3.40) * inBeltZ;
        float slotLouvers = step(0.45, fract(vWorld.x * 28.0));

        // Flush stainless steel guide rails along rolling belt perimeter + crimson laser centerline
        float railLine = smoothstep(0.026, 0.0, abs(abs(vWorld.z) - 1.38)) * inBeltX;
        float centerLine = smoothstep(0.012, 0.0, abs(vWorld.z)) * inBelt;

        // Soft car contact shadow directly under vehicle footprint
        float foot = length(vWorld.xz * vec2(0.38, 0.94));
        float contactShadow = mix(0.20, 1.0, smoothstep(0.42, 1.18, foot));

        // Subtle overhead wind-tunnel ceiling light pool reflection on brushed steel belt
        float studioPool = exp(-vWorld.z * vWorld.z * 0.45 - vWorld.x * vWorld.x * 0.06) * 0.068;

        vec3 obsidianBg = vec3(0.0549, 0.0667, 0.0627); // Exact #0E1110
        vec3 steelBelt = vec3(0.115, 0.128, 0.132) + vec3(0.012 * grain) + vec3(studioPool);
        vec3 outerDeck = vec3(0.072, 0.082, 0.080) + vec3(0.022 * (deckGridX + deckGridZ));

        vec3 col = mix(outerDeck, steelBelt, inBelt) * contactShadow;
        col = mix(col, vec3(0.032, 0.036, 0.038) + vec3(0.04 * slotLouvers), suctionSlot);
        col += vec3(0.86, 0.90, 0.92) * tickX * 0.055 * inBelt * contactShadow;
        col += vec3(0.55, 0.60, 0.62) * railLine * 0.48;
        col += vec3(0.78, 0.20, 0.15) * centerLine * 0.22;

        col = mix(obsidianBg, col, radialFade);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const floor = new THREE.Mesh(floorGeo, beltMat);
  floor.position.y = -0.004;
  group.add(floor);

  // 2. Architectural Dark-Anodized Wind-Tunnel Test Section (3/4 Open-Observation Gallery + Far Slotted Wall)
  const ribMat = new THREE.MeshStandardMaterial({ color: 0x1e2423, roughness: 0.44, metalness: 0.68 });
  const wallMat = new THREE.MeshStandardMaterial({ color: 0x121615, roughness: 0.74, metalness: 0.22 });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0x323a38, roughness: 0.34, metalness: 0.76 });
  const ledMat = new THREE.MeshBasicMaterial({ color: 0xbcc4c0 });

  const tunnelHalfW = 6.20;
  const tunnelH = 3.78;

  // Periodic architectural portal frames along tunnel test section (X = -5.4, -2.7, 0, +2.7, +5.4)
  for (const xPos of [-5.4, -2.7, 0.0, 2.7, 5.4]) {
    const farCol = new THREE.Mesh(new THREE.BoxGeometry(0.16, tunnelH, 0.22), ribMat);
    farCol.position.set(xPos, tunnelH * 0.5, -tunnelHalfW);
    group.add(farCol);

    if (Math.abs(xPos) >= 5.3) {
      const nearCol = new THREE.Mesh(new THREE.BoxGeometry(0.16, tunnelH, 0.22), ribMat);
      nearCol.position.set(xPos, tunnelH * 0.5, tunnelHalfW);
      group.add(nearCol);
    }

    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.18, tunnelHalfW * 2 + 0.24), ribMat);
    beam.position.set(xPos, tunnelH, 0);
    ceilingGroup.add(beam);
  }

  // Far-side acoustic slotted test-section wall with authentic motorsport optical calibration scale ticks
  const farWall = new THREE.Mesh(new THREE.PlaneGeometry(14.0, tunnelH), wallMat);
  farWall.position.set(0, tunnelH * 0.5, -(tunnelHalfW + 0.06));
  group.add(farWall);

  for (const yDatum of [0.50, 1.00, 1.50, 2.10]) {
    const datumRail = new THREE.Mesh(new THREE.BoxGeometry(12.2, 0.022, 0.03), trimMat);
    datumRail.position.set(0, yDatum, -(tunnelHalfW - 0.04));
    group.add(datumRail);
  }

  // Subtle etched tunnel station calibration band along the far acoustic wall (-4M .. +4M, crisp Swiss spacing)
  const scaleCanvas = document.createElement('canvas');
  scaleCanvas.width = 1024;
  scaleCanvas.height = 128;
  const sc = scaleCanvas.getContext('2d')!;
  sc.clearRect(0, 0, 1024, 128);
  sc.strokeStyle = 'rgba(210, 220, 216, 0.22)';
  sc.fillStyle = 'rgba(210, 220, 216, 0.34)';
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
    new THREE.MeshBasicMaterial({ map: scaleTex, transparent: true, opacity: 0.65, depthWrite: false }),
  );
  scaleBand.position.set(0, 1.32, -(tunnelHalfW - 0.09));
  group.add(scaleBand);

  // Longitudinal upper ceiling gantry rails (so the traversing PIV gantry rides flush on REAL tracks!)
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(11.6, 0.08, 0.12), trimMat);
    rail.position.set(0, tunnelH - 0.16, side * (tunnelHalfW - 0.18));
    ceilingGroup.add(rail);
  }

  // Three recessed linear wind-tunnel LED studio ceiling light bays (authentic motorsport wind-tunnel canopy!)
  for (const zLed of [-1.75, 0.0, 1.75]) {
    const housing = new THREE.Mesh(new THREE.BoxGeometry(9.6, 0.06, 0.28), ribMat);
    housing.position.set(0, tunnelH - 0.04, zLed);
    ceilingGroup.add(housing);
    const diffuser = new THREE.Mesh(new THREE.PlaneGeometry(9.2, 0.16), ledMat);
    diffuser.position.set(0, tunnelH - 0.075, zLed);
    diffuser.rotation.x = Math.PI / 2;
    ceilingGroup.add(diffuser);
  }
  group.add(ceilingGroup);

  // 3. Upstream Contraction Nozzle Collar & Honeycomb Flow-Straightener Intake Screen (x = -5.55 m)
  const screenCanvas = document.createElement('canvas');
  screenCanvas.width = 256;
  screenCanvas.height = 128;
  const sctx = screenCanvas.getContext('2d')!;
  sctx.fillStyle = '#0d1110';
  sctx.fillRect(0, 0, 256, 128);
  sctx.strokeStyle = 'rgba(130, 146, 142, 0.28)';
  sctx.lineWidth = 1.2;
  for (let gx = 0; gx <= 256; gx += 12) {
    sctx.beginPath();
    sctx.moveTo(gx, 0);
    sctx.lineTo(gx, 128);
    sctx.stroke();
  }
  for (let gy = 0; gy <= 128; gy += 12) {
    sctx.beginPath();
    sctx.moveTo(0, gy);
    sctx.lineTo(256, gy);
    sctx.stroke();
  }
  const screenTex = new THREE.CanvasTexture(screenCanvas);
  screenTex.wrapS = THREE.RepeatWrapping;
  screenTex.wrapT = THREE.RepeatWrapping;
  screenTex.repeat.set(4, 2);

  const nozzleScreen = new THREE.Mesh(
    new THREE.PlaneGeometry(tunnelHalfW * 2, tunnelH),
    new THREE.MeshBasicMaterial({ map: screenTex, transparent: true, opacity: 0.56 }),
  );
  nozzleScreen.rotation.y = Math.PI / 2;
  nozzleScreen.position.set(-5.55, tunnelH * 0.5, 0);
  group.add(nozzleScreen);

  return { group, ceilingGroup, beltMat };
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
  const [webglError, setWebglError] = useState<string | null>(null);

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

  // 1. Initialize universal cross-device WebGL renderer, real wind-tunnel chamber, studio lights & load F1-26 GLB + SDF
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;

    const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || window.innerWidth < 768;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isMobile,
        powerPreference: 'default',
        failIfMajorPerformanceCaveat: false,
      });
    } catch (err) {
      setWebglError(`WebGL could not initialize on this browser/device: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }

    const lowTier = isMobile || isSoftwareOrLowTierGpu(renderer);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, lowTier ? 1.15 : 1.75));
    renderer.setSize(Math.max(1, host.clientWidth), Math.max(1, host.clientHeight));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.14;
    host.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setWebglError('WebGL graphics context paused by device GPU. Tap Reload to restore the 3D Wind Tunnel.');
    };
    const onContextRestored = () => setWebglError(null);
    renderer.domElement.addEventListener('webglcontextlost', onContextLost, false);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored, false);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0e1110);
    scene.fog = new THREE.Fog(0x0e1110, 14.0, 28.0);
    sceneRef.current = scene;

    const initW = Math.max(1, host.clientWidth);
    const initH = Math.max(1, host.clientHeight);
    const camera = new THREE.PerspectiveCamera(computeResponsiveFov(initW, initH), initW / initH, 0.1, 60);
    const p0 = getScaledPresetPose('aero_34', initW, initH);
    camera.position.copy(p0.pos);
    cameraRef.current = camera;

    // Device-safe PMREM reflection map (gracefully skipped on phones, WebGL1 & software renderers without breaking render!)
    const envTex = lowTier ? null : tryCreateStudioEnvironment(renderer);
    if (envTex) scene.environment = envTex;

    // Strong 4-light architectural studio rig guarantees bright glossy cars even without PMREM envMap!
    scene.add(new THREE.HemisphereLight(0xf6f8f5, 0x161b19, envTex ? 0.65 : 1.05));

    const overheadKey = new THREE.DirectionalLight(0xfffdf8, envTex ? 2.4 : 2.9);
    overheadKey.position.set(-1.2, 7.5, 2.6);
    scene.add(overheadKey);

    const frontKey = new THREE.DirectionalLight(0xf2f6fa, envTex ? 1.65 : 2.1);
    frontKey.position.set(-6.5, 3.0, 4.6);
    scene.add(frontKey);

    const rearRim = new THREE.DirectionalLight(0xc2d2e4, envTex ? 1.5 : 1.9);
    rearRim.position.set(6.5, 2.8, -4.6);
    scene.add(rearRim);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(p0.target);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.minDistance = 2.2;
    controls.maxDistance = 13.5;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.update();
    controlsRef.current = controls;

    const cancelPresetGlide = () => {
      camGoalRef.current = null;
    };
    controls.addEventListener('start', cancelPresetGlide);

    // Mount Real Architectural Wind-Tunnel Chamber + Moving Steel Belt + Overhead Ceiling Bays!
    const { group: tunnelGroup, ceilingGroup, beltMat } = buildRealWindTunnelChamber();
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
        setWebglError(`Unable to load 3D F1-26 model: ${err instanceof Error ? err.message : String(err)}`);
      });

    const ro = new ResizeObserver(() => {
      if (!host) return;
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      camera.fov = computeResponsiveFov(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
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
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('start', cancelPresetGlide);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      f1RigRef.current?.dispose();
      daRigRef.current?.dispose();
      piv.dispose();
      envTex?.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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
      {webglError && (
        <div className="hero-loading-badge mono" role="alert">
          <span>{webglError}</span>
          <button
            type="button"
            className="pill-outline"
            style={{ height: 26, padding: '0 10px', fontSize: 11 }}
            onClick={() => window.location.reload()}
          >
            Reload
          </button>
        </div>
      )}
    </div>
  );
}
