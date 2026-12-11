import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type {
  AeroMode,
  CameraPreset,
  CarMeshData,
  ChassisMode,
  DisplayFieldMode,
  SmokeRakePreset,
} from '../types/aero';
import { FIELD_SPECS, sampleColormap } from '../lib/colormaps';
import { applyF1GlbAppearance, loadF12026GlbRig, type F1GlbRig } from '../lib/f1GlbLoader';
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
  chassisMode: ChassisMode;
  fieldMode: DisplayFieldMode;
  aeroMode: AeroMode;
  smokePreset: SmokeRakePreset;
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
  aero_34:   { pos: [-5.30, 1.62, 4.05], target: [-0.28, 0.36, 0.0] },
  side:      { pos: [-0.20, 0.82, 6.20], target: [-0.20, 0.42, 0.0] },
  rear_wake: { pos: [5.05,  1.52, 3.25], target: [0.15,  0.42, 0.0] },
  underbody: { pos: [-4.25, 0.45, 2.75], target: [-0.15, 0.22, 0.0] },
  top_plan:  { pos: [-0.20, 6.60, 0.70], target: [-0.18, 0.25, 0.0] },
};

// Procedural Automotive Wind-Tunnel Studio HDR Softbox Environment (PMREM)
function createStudioEnvironment(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b0d0d);

  // Twin overhead long wind-tunnel linear studio softbox strips
  const topStripMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(4.5, 4.5, 4.35) });
  for (const z of [-2.4, 2.4]) {
    const strip = new THREE.Mesh(new THREE.PlaneGeometry(15, 1.35), topStripMat);
    strip.position.set(0, 6.5, z);
    strip.rotation.x = Math.PI / 2;
    envScene.add(strip);
  }
  const centerFill = new THREE.Mesh(
    new THREE.PlaneGeometry(12, 2.4),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(2.1, 2.15, 2.2) }),
  );
  centerFill.position.set(0, 7.2, 0);
  centerFill.rotation.x = Math.PI / 2;
  envScene.add(centerFill);

  const keyPanel = new THREE.Mesh(
    new THREE.PlaneGeometry(7.8, 3.8),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(3.4, 3.3, 3.15) }),
  );
  keyPanel.position.set(-7.5, 3.4, 5.5);
  keyPanel.lookAt(0, 0.5, 0);
  envScene.add(keyPanel);

  const rimPanel = new THREE.Mesh(
    new THREE.PlaneGeometry(8.4, 2.8),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(2.6, 2.8, 3.1) }),
  );
  rimPanel.position.set(7.5, 2.8, -5.5);
  rimPanel.lookAt(0, 0.5, 0);
  envScene.add(rimPanel);

  const sideRailMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.0, 1.02, 1.05) });
  for (const s of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.PlaneGeometry(16, 0.55), sideRailMat);
    rail.position.set(0, 1.2, s * 8.5);
    rail.lookAt(0, 1.2, 0);
    envScene.add(rail);
  }

  const rt = pmrem.fromScene(envScene, 0.032);
  pmrem.dispose();
  envScene.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      (obj.material as THREE.Material).dispose();
    }
  });
  return rt.texture;
}

// Smooth studio-lit DrivAerML real 4,096-patch OpenFOAM surface renderer
// Tighter normal-aligned micro-domed surfels with soft outer feather eliminate jagged confetti edges!
function sampleSurfelColors(
  mesh: CarMeshData,
  fieldMode: DisplayFieldMode,
  aColorBase: Float32Array,
  aColorMorph: Float32Array,
) {
  const N = mesh.n;
  const spec = fieldMode === 'livery' ? null : FIELD_SPECS[fieldMode];
  const rgb: [number, number, number] = [0, 0, 0];

  for (let i = 0; i < N; i++) {
    if (!spec) {
      const nz = mesh.nz[i] ?? 0;
      const tone = 0.42 + 0.22 * Math.max(0, nz);
      aColorBase[3 * i + 0] = tone * 0.98;
      aColorBase[3 * i + 1] = tone * 1.0;
      aColorBase[3 * i + 2] = tone * 1.03;
      aColorMorph[3 * i + 0] = aColorBase[3 * i + 0]!;
      aColorMorph[3 * i + 1] = aColorBase[3 * i + 1]!;
      aColorMorph[3 * i + 2] = aColorBase[3 * i + 2]!;
      continue;
    }

    let valBase = 0;
    let valMorph = 0;
    if (fieldMode === 'cp_pred') {
      valBase = mesh.cp_pred[i] ?? 0;
      valMorph = mesh.cp_morphed[i] ?? valBase;
    } else if (fieldMode === 'cp_gt') {
      valBase = mesh.cp_gt[i] ?? 0;
      valMorph = valBase;
    } else if (fieldMode === 'cp_err') {
      valBase = Math.abs((mesh.cp_pred[i] ?? 0) - (mesh.cp_gt[i] ?? 0));
      valMorph = valBase;
    } else if (fieldMode === 'tau_mag') {
      valBase = mesh.tau_mag[i] ?? 0;
      valMorph = valBase;
    } else {
      valBase = mesh.disp_mm[i] ?? 0;
      valMorph = valBase;
    }

    sampleColormap(spec.stops, valBase, spec.min, spec.max, rgb);
    aColorBase[3 * i + 0] = rgb[0];
    aColorBase[3 * i + 1] = rgb[1];
    aColorBase[3 * i + 2] = rgb[2];

    sampleColormap(spec.stops, valMorph, spec.min, spec.max, rgb);
    aColorMorph[3 * i + 0] = rgb[0];
    aColorMorph[3 * i + 1] = rgb[1];
    aColorMorph[3 * i + 2] = rgb[2];
  }
}

function buildSmoothDrivAerCar(mesh: CarMeshData, fieldMode: DisplayFieldMode) {
  const N = mesh.n;
  let xmin = Infinity, xmax = -Infinity;
  let zmin = Infinity, zmax = -Infinity;
  let ymax = 0.2;
  for (let i = 0; i < N; i++) {
    const px = mesh.px[i]!;
    const py = Math.abs(mesh.py[i]!);
    const pz = mesh.pz[i]!;
    if (px < xmin) xmin = px;
    if (px > xmax) xmax = px;
    if (pz < zmin) zmin = pz;
    if (pz > zmax) zmax = pz;
    if (py > ymax) ymax = py;
  }
  const cx = 0.5 * (xmin + xmax);
  const L = Math.max(0.5, xmax - xmin);
  const H = Math.max(0.2, zmax - zmin);

  const baseGeo = new THREE.CircleGeometry(1.0, 16);
  const aBasePos = new Float32Array(N * 3);
  const aNormal = new Float32Array(N * 3);
  const aDispMm = new Float32Array(N);
  const aColorBase = new Float32Array(N * 3);
  const aColorMorph = new Float32Array(N * 3);

  sampleSurfelColors(mesh, fieldMode, aColorBase, aColorMorph);

  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uMorph: { value: 0.0 },
      uExag: { value: 18.0 },
      uUseMorphColor: { value: fieldMode === 'cp_pred' ? 1.0 : 0.0 },
      uCarHeight: { value: H },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aBasePos;
      attribute vec3 aSurfNormal;
      attribute float aDispMm;
      attribute vec3 aColorBase;
      attribute vec3 aColorMorph;

      uniform float uMorph;
      uniform float uExag;
      uniform float uUseMorphColor;

      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec3 vColor;
      varying vec2 vLocalXY;

      void main() {
        vLocalXY = position.xy;
        float dispM = (aDispMm * 0.001) * uMorph * uExag;
        vec3 displacedCenter = aBasePos + aSurfNormal * dispM;
        // Subtle inward recess at outer surfel edge prevents harsh sawtooth disc overlaps!
        float edgeBowl = -0.007 * dot(position.xy, position.xy);
        vec3 localOffset = (instanceMatrix * vec4(position, 0.0)).xyz + aSurfNormal * edgeBowl;
        vec3 worldPos = displacedCenter + localOffset;

        vWorldPos = worldPos;
        vWorldNormal = normalize(aSurfNormal);
        vColor = mix(aColorBase, aColorMorph, uMorph * uUseMorphColor);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(worldPos, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uCarHeight;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec3 vColor;
      varying vec2 vLocalXY;

      void main() {
        float r2 = dot(vLocalXY, vLocalXY);
        if (r2 > 1.0) discard;

        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        if (!gl_FrontFacing) N = -N;

        vec3 L_top = normalize(vec3(0.05, 1.0, 0.12));
        vec3 L_key = normalize(vec3(-0.68, 0.58, 0.45));
        vec3 L_rim = normalize(vec3(0.62, 0.34, -0.70));

        float diffTop = max(dot(N, L_top), 0.0);
        float diffKey = max(dot(N, L_key), 0.0);
        float diffRim = max(dot(N, L_rim), 0.0);

        vec3 H_top = normalize(L_top + V);
        vec3 H_key = normalize(L_key + V);
        float specTop = pow(max(dot(N, H_top), 0.0), 68.0) * 0.36;
        float specKey = pow(max(dot(N, H_key), 0.0), 38.0) * 0.18;
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2);

        float hNorm = clamp(vWorldPos.y / max(uCarHeight, 0.5), 0.0, 1.0);
        float ao = mix(0.46, 1.0, smoothstep(0.0, 0.30, hNorm)) * (0.78 + 0.22 * clamp(N.y * 0.5 + 0.5, 0.0, 1.0));

        vec3 diffuse = vColor * (0.28 + 0.44 * diffTop + 0.36 * diffKey + 0.16 * diffRim) * ao;
        vec3 specular = vec3(0.95, 0.97, 0.99) * (specTop + specKey) + vec3(0.76, 0.82, 0.88) * fresnel * 0.18;
        vec3 col = diffuse + specular;
        col = col / (col + vec3(0.28)) * 1.15;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
    side: THREE.DoubleSide,
  });

  const inst = new THREE.InstancedMesh(baseGeo, mat, N);
  const up = new THREE.Vector3(0, 1, 0);
  const alt = new THREE.Vector3(1, 0, 0);
  const nVec = new THREE.Vector3();
  const t1 = new THREE.Vector3();
  const t2 = new THREE.Vector3();
  const m4 = new THREE.Matrix4();

  for (let i = 0; i < N; i++) {
    const x3 = mesh.px[i]! - cx;
    const y3 = mesh.pz[i]! - zmin;
    const z3 = -mesh.py[i]!;

    nVec.set(mesh.nx[i]!, mesh.nz[i]!, -mesh.ny[i]!).normalize();
    aBasePos[3 * i + 0] = x3;
    aBasePos[3 * i + 1] = y3;
    aBasePos[3 * i + 2] = z3;
    aNormal[3 * i + 0] = nVec.x;
    aNormal[3 * i + 1] = nVec.y;
    aNormal[3 * i + 2] = nVec.z;
    aDispMm[i] = mesh.disp_mm[i] ?? 0;

    const ref = Math.abs(nVec.y) < 0.9 ? up : alt;
    t1.crossVectors(ref, nVec).normalize();
    t2.crossVectors(nVec, t1).normalize();
    const area = Math.max(0.00018, mesh.area[i] ?? 0.003);
    // Tighter radius capped at 0.072m eliminates giant overlapping discs around wheels & mirrors!
    const radius = Math.min(0.072, Math.max(0.022, 1.28 * Math.sqrt(area / Math.PI)));

    m4.makeBasis(t1.multiplyScalar(radius), t2.multiplyScalar(radius), nVec);
    inst.setMatrixAt(i, m4);
  }

  baseGeo.setAttribute('aBasePos', new THREE.InstancedBufferAttribute(aBasePos, 3));
  baseGeo.setAttribute('aSurfNormal', new THREE.InstancedBufferAttribute(aNormal, 3));
  baseGeo.setAttribute('aDispMm', new THREE.InstancedBufferAttribute(aDispMm, 1));
  baseGeo.setAttribute('aColorBase', new THREE.InstancedBufferAttribute(aColorBase, 3));
  baseGeo.setAttribute('aColorMorph', new THREE.InstancedBufferAttribute(aColorMorph, 3));
  inst.instanceMatrix.needsUpdate = true;
  inst.frustumCulled = false;

  return { inst, mat, bounds: { cx, L, H, ymax, zmin } };
}

function updateDrivAerColors(inst: THREE.InstancedMesh, mesh: CarMeshData, fieldMode: DisplayFieldMode) {
  const baseAttr = inst.geometry.getAttribute('aColorBase') as THREE.InstancedBufferAttribute;
  const morphAttr = inst.geometry.getAttribute('aColorMorph') as THREE.InstancedBufferAttribute;
  sampleSurfelColors(mesh, fieldMode, baseAttr.array as Float32Array, morphAttr.array as Float32Array);
  baseAttr.needsUpdate = true;
  morphAttr.needsUpdate = true;
  const mat = inst.material as THREE.ShaderMaterial;
  if (mat.uniforms.uUseMorphColor) {
    mat.uniforms.uUseMorphColor.value = fieldMode === 'cp_pred' ? 1.0 : 0.0;
  }
}

function buildRollingSteelBelt(): { group: THREE.Group; beltMat: THREE.ShaderMaterial } {
  const group = new THREE.Group();
  const beltGeo = new THREE.PlaneGeometry(26, 16);
  beltGeo.rotateX(-Math.PI / 2);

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
        float dist = length(vWorld.xz * vec2(0.14, 0.22));
        float radialFade = 1.0 - smoothstep(0.36, 1.05, dist);

        // Steel rolling-road moving speed-matched belt ticks (0.5m spacing)
        float sx = fract((vWorld.x - uTime * uWind * 4.5) * 2.0);
        float sz = fract(vWorld.z * 2.0);
        float gridX = smoothstep(0.975, 1.0, sx) + smoothstep(0.025, 0.0, sx);
        float gridZ = smoothstep(0.98, 1.0, sz) + smoothstep(0.02, 0.0, sz);

        // Moving steel belt track bounds (width = 2.8m) & crimson tunnel centerline
        float inBelt = step(abs(vWorld.z), 1.42);
        float centerLine = smoothstep(0.014, 0.0, abs(vWorld.z));
        float railLine = smoothstep(0.016, 0.0, abs(abs(vWorld.z) - 1.42));

        // Grounded studio contact shadow directly under the car
        float foot = length(vWorld.xz * vec2(0.36, 0.94));
        float contactShadow = mix(0.18, 1.0, smoothstep(0.42, 1.20, foot));

        // Soft overhead studio spotlight pool
        float studioPool = exp(-dist * dist * 1.8) * 0.048;

        vec3 obsidianBg = vec3(0.0549, 0.0667, 0.0627); // Exact #0E1110
        vec3 beltShade = obsidianBg + vec3(0.012 * inBelt + studioPool);
        vec3 base = beltShade * contactShadow;
        vec3 col = base
          + vec3(0.92, 0.94, 0.92) * (gridX * 0.055 * inBelt + gridZ * 0.028) * radialFade
          + vec3(0.80, 0.20, 0.14) * centerLine * 0.24 * radialFade
          + vec3(0.76, 0.80, 0.78) * railLine * 0.14 * radialFade;

        col = mix(obsidianBg, col, radialFade);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const belt = new THREE.Mesh(beltGeo, beltMat);
  belt.position.y = -0.004;
  group.add(belt);
  return { group, beltMat };
}

export function WindTunnelCanvas({
  mesh,
  chassisMode,
  fieldMode,
  aeroMode,
  smokePreset,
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
  const stateRef = useRef({
    chassisMode,
    fieldMode,
    aeroMode,
    smokePreset,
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
    fieldMode,
    aeroMode,
    smokePreset,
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
  const activeSdfRef = useRef<AeroSdfVolume | null>(null);
  const carInstRef = useRef<THREE.InstancedMesh | null>(null);
  const carMatRef = useRef<THREE.ShaderMaterial | null>(null);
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

    // Never draw straight car-less smoke ribbons before the 3D SDF & car finish mounting!
    if (!sdf) return;

    const ribbons = buildVolumetricSmokeRibbons(sdf, s.chassisMode, s.aeroMode, s.smokePreset);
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

  // 1. Initialize WebGL studio renderer, PMREM softbox reflections, lights, controls, smoke particles, PIV plane & load 173k-tri 2026 F1 GLB + SDF ONCE
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0e1110);
    scene.fog = new THREE.Fog(0x0e1110, 11.5, 26.0);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(34, Math.max(1, host.clientWidth) / Math.max(1, host.clientHeight), 0.1, 65);
    const p0 = CAMERA_PRESETS.aero_34;
    camera.position.set(...p0.pos);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(host.clientWidth, host.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.14;
    host.appendChild(renderer.domElement);

    const envTex = createStudioEnvironment(renderer);
    scene.environment = envTex;

    const amb = new THREE.HemisphereLight(0xf4f6f2, 0x101312, 0.58);
    scene.add(amb);

    const overheadKey = new THREE.DirectionalLight(0xfffdf8, 2.45);
    overheadKey.position.set(-1.5, 7.8, 2.8);
    scene.add(overheadKey);

    const frontKey = new THREE.DirectionalLight(0xf4f6fa, 1.65);
    frontKey.position.set(-6.5, 3.2, 4.5);
    scene.add(frontKey);

    const rearRim = new THREE.DirectionalLight(0xc2d0e2, 1.55);
    rearRim.position.set(6.5, 2.6, -4.8);
    scene.add(rearRim);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(...p0.target);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.minDistance = 2.1;
    controls.maxDistance = 13.0;
    controls.maxPolarAngle = Math.PI * 0.492;
    controls.update();
    controlsRef.current = controls;

    const cancelPresetGlide = () => {
      camGoalRef.current = null;
    };
    controls.addEventListener('start', cancelPresetGlide);

    const { group: floorGroup, beltMat } = buildRollingSteelBelt();
    scene.add(floorGroup);

    // Keep silky laminar volumetric smoke ribbons clean (no noisy white particle dust!)
    const piv = createPivWakePlane();
    piv.group.visible = stateRef.current.showPivPlane;
    scene.add(piv.group);
    pivPlaneRef.current = piv;

    // Load real 173,082-tri 2026 FIA F1 GLB + exact 96x40x48 3D Signed Distance Field in parallel!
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
        beltMat.uniforms.uWind.value = s.showStreamlines ? windFactor : 0.2 * windFactor;
      }

      // Spin 18-inch Pirelli slick wheels cleanly around exact axle centers proportional to tunnel speed
      if (f1RigRef.current && f1RigRef.current.group.visible && !reducedMotion) {
        const spin = (s.windSpeedMs / 0.36) * dt * 0.26;
        for (const w of f1RigRef.current.wheels) {
          w.rotation.z -= spin;
        }
      }

      if (carMatRef.current) {
        const u = carMatRef.current.uniforms;
        if (u.uMorph) {
          const cur = Number(u.uMorph.value);
          u.uMorph.value = reducedMotion ? s.morphBlend : cur + (s.morphBlend - cur) * Math.min(1, dt * 14);
        }
        if (u.uExag) {
          const curE = Number(u.uExag.value);
          u.uExag.value = reducedMotion ? s.visualExag : curE + (s.visualExag - curE) * Math.min(1, dt * 12);
        }
      }

      if (smokeRibbonsRef.current) {
        smokeRibbonsRef.current.group.visible = s.showStreamlines;
        if (smokeRibbonsRef.current.mat.uniforms.uTime) {
          smokeRibbonsRef.current.mat.uniforms.uTime.value = simTime;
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
      controls.autoRotateSpeed = 0.48;
      controls.update();
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('start', cancelPresetGlide);
      controls.dispose();
      f1RigRef.current?.dispose();
      piv.dispose();
      envTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 2. Switch chassis (173k-tri F1-26 GLB or real 4,096-patch DrivAerML) and update active 3D SDF + smoke rake
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    if (carInstRef.current) {
      scene.remove(carInstRef.current);
      carInstRef.current.geometry.dispose();
      (carInstRef.current.material as THREE.Material).dispose();
      carInstRef.current = null;
      carMatRef.current = null;
    }

    if (chassisMode === 'f1_26') {
      if (f1RigRef.current) {
        f1RigRef.current.group.visible = true;
        applyF1GlbAppearance(f1RigRef.current, mesh, fieldMode, morphBlend, visualExag, aeroMode);
      }
      activeSdfRef.current = f1SdfRef.current;
      rebuildSmokeAndPiv();
    } else if (mesh) {
      if (f1RigRef.current) f1RigRef.current.group.visible = false;
      const { inst, mat } = buildSmoothDrivAerCar(mesh, fieldMode);
      if (mat.uniforms.uMorph) mat.uniforms.uMorph.value = stateRef.current.morphBlend;
      if (mat.uniforms.uExag) mat.uniforms.uExag.value = stateRef.current.visualExag;
      scene.add(inst);
      carInstRef.current = inst;
      carMatRef.current = mat;

      activeSdfRef.current = buildDrivAerSdf(mesh);
      rebuildSmokeAndPiv();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chassisMode, mesh]);

  // 3. Recompute RK4 smoke ribbons & PIV wake plane whenever 2026 Active Aero mode (Z/X) or Smoke Rake preset changes!
  useEffect(() => {
    rebuildSmokeAndPiv();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [aeroMode, smokePreset]);

  // 4. Update Traversing PIV Laser Wake Plane slice when toggled or scrubbed along X
  useEffect(() => {
    if (!pivPlaneRef.current) return;
    pivPlaneRef.current.group.visible = showPivPlane;
    if (showPivPlane) {
      pivPlaneRef.current.updateSlice(pivPlaneX, activeSdfRef.current, chassisMode, aeroMode);
    }
  }, [showPivPlane, pivPlaneX, chassisMode, aeroMode]);

  // 5. Fast live appearance / CUDA surface / Active Aero wing pitch updates (< 8ms!)
  useEffect(() => {
    if (chassisMode === 'f1_26' && f1RigRef.current) {
      applyF1GlbAppearance(f1RigRef.current, mesh, fieldMode, morphBlend, visualExag, aeroMode);
    } else if (chassisMode === 'drivaer' && carInstRef.current && mesh) {
      updateDrivAerColors(carInstRef.current, mesh, fieldMode);
    }
  }, [chassisMode, fieldMode, morphBlend, visualExag, aeroMode, mesh]);

  // 6. Smooth interruptible camera preset glide
  useEffect(() => {
    if (presetNonce === 0) return;
    const p = CAMERA_PRESETS[cameraPreset];
    camGoalRef.current = {
      pos: new THREE.Vector3(...p.pos),
      target: new THREE.Vector3(...p.target),
    };
  }, [cameraPreset, presetNonce]);

  return (
    <div
      ref={hostRef}
      className="tunnel-canvas"
      aria-label={
        chassisMode === 'f1_26'
          ? 'Interactive 3D 2026 FIA Formula 1 Wind Tunnel with SDF Smoke Rake, Active Aero & Live RTX 4060 Ti CUDA'
          : 'Interactive 3D DrivAerML OpenFOAM HRLES Wind Tunnel'
      }
    />
  );
}
