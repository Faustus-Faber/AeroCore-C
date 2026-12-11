import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import type { AeroMode, CarMeshData, DisplayFieldMode } from '../types/aero';
import { FIELD_SPECS, sampleColormap } from './colormaps';

// Universal WebGL 1/2 compatible 173,082-triangle 2026 FIA Formula 1 Concept GLB Rig
// Source asset: "F1 2026 concept" by Qvist_Designs (CC BY 4.0) via interactive-f1 (MIT).
// Uses lightweight MeshStandardMaterial + Uint16Array indices (where count <= 65535) so it renders
// smoothly at 60 FPS on phones, Macs, Intel laptops, and desktops (zero RTX required!).

export interface F1GlbRig {
  group: THREE.Group;
  aeroMeshes: THREE.Mesh[];
  wheels: THREE.Object3D[];
  frontWingPivot: THREE.Group | null;
  rearWingPivot: THREE.Group | null;
  dispose: () => void;
}

const AERO_PART_NAMES = new Set([
  'front-wing',
  'chassis',
  'left-sidepod',
  'right-sidepod',
  'floor',
  'engine-cover',
  'rear-wing',
  'halo',
  'mirrors',
]);

const WHEEL_NAMES = new Set([
  'front-left-wheel',
  'front-right-wheel',
  'rear-left-wheel',
  'rear-right-wheel',
]);

const CARBON_NAMES = new Set([
  'floor',
  'halo',
  'front-suspension',
  'rear-suspension',
  'mirrors',
]);

const lin = (c: number) => Math.pow(Math.max(0, Math.min(1, c)), 2.2);

function extractWorldFloatGeometry(srcMesh: THREE.Mesh): THREE.BufferGeometry {
  const srcGeo = srcMesh.geometry;
  const srcPos = srcGeo.getAttribute('position');
  const srcNorm = srcGeo.getAttribute('normal');
  const count = srcPos.count;

  const worldPos = new Float32Array(count * 3);
  const worldNorm = new Float32Array(count * 3);
  const matW = srcMesh.matrixWorld;
  const normalMat = new THREE.Matrix3().getNormalMatrix(matW);
  const v = new THREE.Vector3();

  for (let i = 0; i < count; i++) {
    v.fromBufferAttribute(srcPos, i).applyMatrix4(matW);
    worldPos[3 * i + 0] = v.x;
    worldPos[3 * i + 1] = v.y;
    worldPos[3 * i + 2] = v.z;

    if (srcNorm) {
      v.fromBufferAttribute(srcNorm, i).applyMatrix3(normalMat).normalize();
      worldNorm[3 * i + 0] = v.x;
      worldNorm[3 * i + 1] = v.y;
      worldNorm[3 * i + 2] = v.z;
    }
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(worldPos, 3));
  if (srcNorm) {
    out.setAttribute('normal', new THREE.Float32BufferAttribute(worldNorm, 3));
  }
  const srcIdx = srcGeo.getIndex();
  if (srcIdx) {
    // Use Uint16Array whenever count <= 65535 for 100% compatibility across mobile/iOS/older WebGL!
    const idxCopy = count <= 65535 ? new Uint16Array(srcIdx.count) : new Uint32Array(srcIdx.count);
    for (let i = 0; i < srcIdx.count; i++) idxCopy[i] = srcIdx.getX(i);
    out.setIndex(new THREE.BufferAttribute(idxCopy, 1));
  }
  if (!srcNorm) out.computeVertexNormals();
  out.computeBoundingBox();
  out.computeBoundingSphere();
  return out;
}

function recenterPivot(mesh: THREE.Mesh, customCenter?: THREE.Vector3): THREE.Group {
  const geo = mesh.geometry;
  geo.computeBoundingBox();
  const center = customCenter ? customCenter.clone() : new THREE.Vector3();
  if (!customCenter && geo.boundingBox) geo.boundingBox.getCenter(center);
  geo.translate(-center.x, -center.y, -center.z);
  geo.computeBoundingBox();
  geo.computeBoundingSphere();

  const pivot = new THREE.Group();
  pivot.position.copy(center);
  mesh.position.set(0, 0, 0);
  mesh.rotation.set(0, 0, 0);
  mesh.scale.set(1, 1, 1);
  pivot.add(mesh);
  mesh.userData.pivotOffset = [center.x, center.y, center.z];
  return pivot;
}

let cachedGlbBytesPromise: Promise<ArrayBuffer> | null = null;

function fetchF1GlbBytes(): Promise<ArrayBuffer> {
  if (!cachedGlbBytesPromise) {
    cachedGlbBytesPromise = fetch('/models/f1-2026.glb').then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch /models/f1-2026.glb (HTTP ${r.status})`);
      return r.arrayBuffer();
    });
  }
  return cachedGlbBytesPromise;
}

export async function loadF12026GlbRig(): Promise<F1GlbRig> {
  await MeshoptDecoder.ready;
  const rawBytes = await fetchF1GlbBytes();
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);

  const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
    loader.parse(rawBytes.slice(0), '', resolve, reject);
  });
  gltf.scene.updateMatrixWorld(true);

  const root = new THREE.Group();
  const aeroMeshes: THREE.Mesh[] = [];
  const wheels: THREE.Object3D[] = [];
  let frontWingPivot: THREE.Group | null = null;
  let rearWingPivot: THREE.Group | null = null;

  const collected: THREE.Mesh[] = [];
  gltf.scene.traverse((obj) => {
    if (obj instanceof THREE.Mesh) collected.push(obj);
  });

  for (const srcMesh of collected) {
    const name = srcMesh.name || 'part';
    const geo = extractWorldFloatGeometry(srcMesh);

    const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
    const normAttr = geo.getAttribute('normal') as THREE.BufferAttribute;
    const cols = new Float32Array(posAttr.count * 3);
    geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));

    const isWheel = WHEEL_NAMES.has(name);
    const isExhaust = name === 'exhaust';
    const isAero = AERO_PART_NAMES.has(name);

    // Lightweight MeshStandardMaterial works reliably across EVERY phone, Mac, Intel laptop & desktop GPU!
    let mat: THREE.MeshStandardMaterial;
    if (isWheel) {
      mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.64,
        metalness: 0.16,
        envMapIntensity: 0.9,
      });
    } else if (isExhaust) {
      mat = new THREE.MeshStandardMaterial({
        color: 0x948678,
        roughness: 0.28,
        metalness: 0.88,
        envMapIntensity: 1.4,
      });
    } else if (CARBON_NAMES.has(name) && !isAero) {
      mat = new THREE.MeshStandardMaterial({
        color: 0x2b3036,
        roughness: 0.34,
        metalness: 0.44,
        envMapIntensity: 1.2,
      });
    } else {
      mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.22,
        metalness: 0.42,
        envMapIntensity: 1.4,
        side: THREE.DoubleSide,
      });
    }

    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = name;
    mesh.userData.partName = name;
    mesh.userData.pivotOffset = [0, 0, 0];

    if (isWheel) {
      const b = geo.boundingBox!;
      const cx = 0.5 * (b.min.x + b.max.x);
      const cy = 0.5 * (b.min.y + b.max.y);
      const cz = 0.5 * (b.min.z + b.max.z);
      const halfW = 0.5 * (b.max.z - b.min.z);
      const radius = Math.max(0.28, 0.5 * (b.max.y - b.min.y));

      for (let i = 0; i < posAttr.count; i++) {
        const dx = posAttr.getX(i) - cx;
        const dy = posAttr.getY(i) - cy;
        const dz = posAttr.getZ(i) - cz;
        const r = Math.sqrt(dx * dx + dy * dy);
        const onSidewall = Math.abs(dz) > halfW * 0.72;
        if (onSidewall && r > radius * 0.67 && r < radius * 0.77) {
          cols[3 * i + 0] = lin(0.86);
          cols[3 * i + 1] = lin(0.18);
          cols[3 * i + 2] = lin(0.14);
        } else if (r < radius * 0.62) {
          cols[3 * i + 0] = lin(0.32);
          cols[3 * i + 1] = lin(0.34);
          cols[3 * i + 2] = lin(0.37);
        } else {
          cols[3 * i + 0] = lin(0.16);
          cols[3 * i + 1] = lin(0.165);
          cols[3 * i + 2] = lin(0.175);
        }
      }
      (geo.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;

      const wPivot = recenterPivot(mesh);
      root.add(wPivot);
      wheels.push(wPivot);
      continue;
    }

    if (name === 'front-wing') {
      const fwPivot = recenterPivot(mesh, new THREE.Vector3(-2.42, 0.22, 0));
      frontWingPivot = fwPivot;
      root.add(fwPivot);
    } else if (name === 'rear-wing') {
      const rwPivot = recenterPivot(mesh, new THREE.Vector3(2.18, 0.72, 0));
      rearWingPivot = rwPivot;
      root.add(rwPivot);
    } else {
      root.add(mesh);
    }

    if (isAero) {
      const localPos = geo.getAttribute('position') as THREE.BufferAttribute;
      mesh.userData.restPos = new Float32Array(localPos.array);
      mesh.userData.restNorm = new Float32Array(normAttr.array);
      aeroMeshes.push(mesh);
    }
  }

  return {
    group: root,
    aeroMeshes,
    wheels,
    frontWingPivot,
    rearWingPivot,
    dispose: () => {
      root.traverse((o) => {
        if (o instanceof THREE.Mesh) {
          o.geometry.dispose();
          if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
          else o.material.dispose();
        }
      });
    },
  };
}

interface CudaVoxelLookup {
  nx: number;
  ny: number;
  nz: number;
  minX: number;
  minY: number;
  minZ: number;
  invDx: number;
  invDy: number;
  invDz: number;
  cpBase: Float32Array;
  cpMorph: Float32Array;
  cpGt: Float32Array;
  tauMag: Float32Array;
  dispMm: Float32Array;
  cpMin: number;
  cpMax: number;
}

const voxelCache = new WeakMap<CarMeshData, CudaVoxelLookup>();

function getCudaVoxelLookup(cudaMesh: CarMeshData): CudaVoxelLookup {
  const cached = voxelCache.get(cudaMesh);
  if (cached) return cached;

  const NX = 40, NY = 16, NZ = 20;
  const minX = -3.05, maxX = 2.60;
  const minY = -0.05, maxY = 1.20;
  const minZ = -1.05, maxZ = 1.05;
  const invDx = (NX - 1) / (maxX - minX);
  const invDy = (NY - 1) / (maxY - minY);
  const invDz = (NZ - 1) / (maxZ - minZ);
  const tot = NX * NY * NZ;

  const wSum = new Float32Array(tot);
  const cpBase = new Float32Array(tot);
  const cpMorph = new Float32Array(tot);
  const cpGt = new Float32Array(tot);
  const tauMag = new Float32Array(tot);
  const dispMm = new Float32Array(tot);

  let cpMin = Infinity, cpMax = -Infinity;
  for (let i = 0; i < cudaMesh.n; i++) {
    const x3 = cudaMesh.px[i]! - 2.45;
    const y3 = cudaMesh.pz[i]! + 0.32;
    const z3 = -cudaMesh.py[i]!;
    const cb = cudaMesh.cp_pred[i] ?? 0;
    const cm = cudaMesh.cp_morphed[i] ?? cb;
    const cg = cudaMesh.cp_gt[i] ?? 0;
    const tm = cudaMesh.tau_mag[i] ?? 0;
    const dm = cudaMesh.disp_mm[i] ?? 0;

    if (cb < cpMin) cpMin = cb;
    if (cb > cpMax) cpMax = cb;

    const gx = Math.round((x3 - minX) * invDx);
    const gy = Math.round((y3 - minY) * invDy);
    const gz = Math.round((z3 - minZ) * invDz);

    for (let oz = -1; oz <= 1; oz++) {
      const iz = gz + oz;
      if (iz < 0 || iz >= NZ) continue;
      for (let oy = -1; oy <= 1; oy++) {
        const iy = gy + oy;
        if (iy < 0 || iy >= NY) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const ix = gx + ox;
          if (ix < 0 || ix >= NX) continue;
          const d2 = ox * ox + oy * oy + oz * oz;
          const w = 1.0 / (0.35 + d2);
          const idx = (iz * NY + iy) * NX + ix;
          wSum[idx] = wSum[idx]! + w;
          cpBase[idx] = cpBase[idx]! + w * cb;
          cpMorph[idx] = cpMorph[idx]! + w * cm;
          cpGt[idx] = cpGt[idx]! + w * cg;
          tauMag[idx] = tauMag[idx]! + w * tm;
          dispMm[idx] = dispMm[idx]! + w * dm;
        }
      }
    }
  }

  for (let idx = 0; idx < tot; idx++) {
    const w = wSum[idx]!;
    if (w > 1e-6) {
      const inv = 1.0 / w;
      cpBase[idx] = cpBase[idx]! * inv;
      cpMorph[idx] = cpMorph[idx]! * inv;
      cpGt[idx] = cpGt[idx]! * inv;
      tauMag[idx] = tauMag[idx]! * inv;
      dispMm[idx] = dispMm[idx]! * inv;
    }
  }

  for (let pass = 0; pass < 2; pass++) {
    for (let iz = 1; iz < NZ - 1; iz++) {
      for (let iy = 1; iy < NY - 1; iy++) {
        for (let ix = 1; ix < NX - 1; ix++) {
          const idx = (iz * NY + iy) * NX + ix;
          if (wSum[idx]! > 1e-6) continue;
          let cnt = 0, sb = 0, sm = 0, sg = 0, st = 0, sd = 0;
          const neigh = [idx - 1, idx + 1, idx - NX, idx + NX, idx - NX * NY, idx + NX * NY];
          for (const n of neigh) {
            if (wSum[n]! > 1e-6) {
              cnt++;
              sb += cpBase[n]!;
              sm += cpMorph[n]!;
              sg += cpGt[n]!;
              st += tauMag[n]!;
              sd += dispMm[n]!;
            }
          }
          if (cnt > 0) {
            cpBase[idx] = sb / cnt;
            cpMorph[idx] = sm / cnt;
            cpGt[idx] = sg / cnt;
            tauMag[idx] = st / cnt;
            dispMm[idx] = sd / cnt;
            wSum[idx] = 0.01;
          }
        }
      }
    }
  }

  const out: CudaVoxelLookup = {
    nx: NX,
    ny: NY,
    nz: NZ,
    minX,
    minY,
    minZ,
    invDx,
    invDy,
    invDz,
    cpBase,
    cpMorph,
    cpGt,
    tauMag,
    dispMm,
    cpMin: Number.isFinite(cpMin) ? Math.max(-1.0, cpMin * 0.92) : -0.64,
    cpMax: Number.isFinite(cpMax) ? Math.min(0.85, Math.max(cpMax * 1.05, cpMin + 0.55)) : 0.22,
  };
  voxelCache.set(cudaMesh, out);
  return out;
}

export function applyF1GlbAppearance(
  rig: F1GlbRig,
  cudaMesh: CarMeshData | null,
  mode: DisplayFieldMode,
  morphBlend: number,
  visualExag: number,
  aeroMode: AeroMode,
) {
  const spec = mode === 'livery' ? null : FIELD_SPECS[mode];
  const rgb: [number, number, number] = [0, 0, 0];

  const xFrac = aeroMode === 'x_straight' ? 1.0 : 0.0;
  if (rig.frontWingPivot) rig.frontWingPivot.rotation.z = -xFrac * 0.065;
  if (rig.rearWingPivot) rig.rearWingPivot.rotation.z = xFrac * 0.145 + morphBlend * 0.04;

  const vox = mode !== 'livery' && cudaMesh ? getCudaVoxelLookup(cudaMesh) : null;
  const fMin = mode === 'cp_pred' && vox ? vox.cpMin : spec?.min ?? -1.0;
  const fMax = mode === 'cp_pred' && vox ? vox.cpMax : spec?.max ?? 0.85;

  for (const meshObj of rig.aeroMeshes) {
    const geo = meshObj.geometry;
    const mat = meshObj.material as THREE.MeshStandardMaterial;
    const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = geo.getAttribute('color') as THREE.BufferAttribute;
    const restPos = meshObj.userData.restPos as Float32Array;
    const restNorm = meshObj.userData.restNorm as Float32Array;
    const partName = (meshObj.userData.partName as string) ?? '';
    const off = (meshObj.userData.pivotOffset as [number, number, number]) ?? [0, 0, 0];

    if (mode === 'livery' || !vox || !spec) {
      const isCarbonPart = CARBON_NAMES.has(partName);
      mat.roughness = isCarbonPart ? 0.34 : 0.20;
      mat.metalness = isCarbonPart ? 0.36 : 0.44;
      mat.envMapIntensity = isCarbonPart ? 1.15 : 1.5;

      for (let vi = 0; vi < posAttr.count; vi++) {
        const vx = restPos[3 * vi + 0]!;
        const vy = restPos[3 * vi + 1]!;
        const vz = restPos[3 * vi + 2]!;
        const wy = vy + off[1];
        const wz = vz + off[2];
        const ny = restNorm[3 * vi + 1]!;

        if (partName === 'floor' || partName === 'halo' || partName === 'mirrors') {
          const c = 0.20 + 0.06 * Math.max(0, ny);
          colAttr.setXYZ(vi, lin(c), lin(c * 1.02), lin(c * 1.05));
        } else if (partName === 'front-wing' || partName === 'rear-wing') {
          const isActiveFlap =
            (partName === 'front-wing' && wy > 0.255 && Math.abs(wz) < 0.80) ||
            (partName === 'rear-wing' && wy > 0.775 && Math.abs(wz) < 0.51);
          if (isActiveFlap) {
            colAttr.setXYZ(vi, lin(0.84), lin(0.16), lin(0.12));
          } else {
            const c = 0.23 + 0.09 * Math.max(0, ny);
            colAttr.setXYZ(vi, lin(c), lin(c * 1.02), lin(c * 1.05));
          }
        } else {
          const isLowerCarbon = wy < 0.175;
          if (isLowerCarbon) {
            colAttr.setXYZ(vi, lin(0.18), lin(0.19), lin(0.21));
          } else {
            const t = 0.64 + 0.20 * Math.max(0, ny);
            colAttr.setXYZ(vi, lin(t * 0.98), lin(t), lin(t * 1.03));
          }
        }
        posAttr.setXYZ(vi, vx, vy, vz);
      }
      colAttr.needsUpdate = true;
      posAttr.needsUpdate = true;
      continue;
    }

    mat.roughness = 0.42;
    mat.metalness = 0.06;
    mat.envMapIntensity = 0.55;

    const { nx: NX, ny: NY, nz: NZ, minX, minY, minZ, invDx, invDy, invDz } = vox;
    for (let vi = 0; vi < posAttr.count; vi++) {
      const vx = restPos[3 * vi + 0]!;
      const vy = restPos[3 * vi + 1]!;
      const vz = restPos[3 * vi + 2]!;
      const wx = vx + off[0];
      const wy = vy + off[1];
      const wz = vz + off[2];

      const gx = Math.min(NX - 1.001, Math.max(0, (wx - minX) * invDx));
      const gy = Math.min(NY - 1.001, Math.max(0, (wy - minY) * invDy));
      const gz = Math.min(NZ - 1.001, Math.max(0, (wz - minZ) * invDz));
      const ix = Math.floor(gx);
      const iy = Math.floor(gy);
      const iz = Math.floor(gz);
      const fx = gx - ix;
      const fy = gy - iy;
      const fz = gz - iz;

      const idx000 = (iz * NY + iy) * NX + ix;
      const idx100 = idx000 + 1;
      const idx010 = idx000 + NX;
      const idx110 = idx010 + 1;
      const idx001 = idx000 + NX * NY;
      const idx101 = idx001 + 1;
      const idx011 = idx001 + NX;
      const idx111 = idx011 + 1;

      const sampleTri = (arr: Float32Array) => {
        const c00 = arr[idx000]! * (1 - fx) + arr[idx100]! * fx;
        const c10 = arr[idx010]! * (1 - fx) + arr[idx110]! * fx;
        const c01 = arr[idx001]! * (1 - fx) + arr[idx101]! * fx;
        const c11 = arr[idx011]! * (1 - fx) + arr[idx111]! * fx;
        const c0 = c00 * (1 - fy) + c10 * fy;
        const c1 = c01 * (1 - fy) + c11 * fy;
        return c0 * (1 - fz) + c1 * fz;
      };

      let val = 0;
      if (mode === 'cp_pred') {
        const b = sampleTri(vox.cpBase);
        const m = sampleTri(vox.cpMorph);
        val = b + (m - b) * morphBlend;
      } else if (mode === 'cp_gt') {
        val = sampleTri(vox.cpGt);
      } else if (mode === 'cp_err') {
        val = Math.abs(sampleTri(vox.cpBase) - sampleTri(vox.cpGt));
      } else if (mode === 'tau_mag') {
        val = sampleTri(vox.tauMag);
      } else {
        val = sampleTri(vox.dispMm);
      }

      sampleColormap(spec.stops, val, fMin, fMax, rgb);
      colAttr.setXYZ(vi, lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));

      const dMm = sampleTri(vox.dispMm);
      const dM = dMm * 0.001 * morphBlend * visualExag;
      const nnx = restNorm[3 * vi + 0]!;
      const nny = restNorm[3 * vi + 1]!;
      const nnz = restNorm[3 * vi + 2]!;
      posAttr.setXYZ(vi, vx + nnx * dM, vy + nny * dM, vz + nnz * dM);
    }

    colAttr.needsUpdate = true;
    posAttr.needsUpdate = true;
  }
}
