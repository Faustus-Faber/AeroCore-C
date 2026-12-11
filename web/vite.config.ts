import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import fs from 'node:fs/promises';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';

const execFileAsync = promisify(execFile);

const AEROCORE_EXE = 'D:\\Projects\\F1N\\build\\aerocore.exe';
const DATA_DIR = path.resolve(__dirname, 'public', 'data');
const ALLOWED_OBJECTIVES = new Set(['drag_min', 'downforce_max', 'ld_opt']);

const carCache = new Map<string, string>();
let gpuBusy: Promise<void> = Promise.resolve();

function queueGpu<T>(fn: () => Promise<T>): Promise<T> {
  const next = gpuBusy.then(fn, fn);
  gpuBusy = next.then(() => undefined, () => undefined);
  return next;
}

function sendJson(res: ServerResponse, status: number, body: string | object): void {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.end(typeof body === 'string' ? body : JSON.stringify(body));
}

function createCudaBridgeMiddleware() {
  return async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? '/';
    if (!rawUrl.startsWith('/api/')) {
      next();
      return;
    }

    const url = new URL(rawUrl, 'http://127.0.0.1');

    if (url.pathname === '/api/health') {
      sendJson(res, 200, { ok: true, engine: AEROCORE_EXE, cacheSize: carCache.size });
      return;
    }

    if (url.pathname === '/api/benchmark') {
      try {
        const txt = await fs.readFile(path.join(DATA_DIR, 'benchmark.json'), 'utf8');
        sendJson(res, 200, txt);
      } catch (err) {
        sendJson(res, 500, { error: 'benchmark.json not found. Run aerocore.exe export-web.', detail: String(err) });
      }
      return;
    }

    if (url.pathname === '/api/bench-nvml') {
      try {
        const out = await queueGpu(async () => {
          const { stdout } = await execFileAsync(AEROCORE_EXE, ['bench-nvml'], {
            timeout: 30_000,
            maxBuffer: 2 * 1024 * 1024,
          });
          return stdout;
        });
        const grab = (re: RegExp, fallback = 0): number => {
          const m = out.match(re);
          return m?.[1] ? Number.parseFloat(m[1]) : fallback;
        };
        const gpuMatch = out.match(/GPU\s*:\s*(.+)/);
        sendJson(res, 200, {
          gpu: gpuMatch?.[1]?.trim() ?? 'NVIDIA GeForce RTX 4060 Ti',
          latency_ms: grab(/Throughput\s*:\s*([\d.]+)\s*ms\/car/),
          cars_per_sec: grab(/\(([\d.]+)\s*cars\/sec\)/),
          watts: grab(/Live NVML Power\s*:\s*([\d.]+)\s*W avg/),
          peak_vram_mb: grab(/Peak VRAM:\s*([\d.]+)\s*MB/),
          mj_per_car: grab(/Energy:\s*([\d.]+)\s*mJ\/car/),
          cars_per_kwh: grab(/\(([\d.]+)\s*cars\/kWh\)/),
          model_vram_mb: grab(/\|\s*([\d.]+)\s*MB model VRAM/),
          fia_pool_kw: grab(/NCR pool\s*=\s*([\d.]+)\s*kW/),
          fia_cap_pct: grab(/\(([\d.]+)%\s*of\s*125\s*kW/),
          fia_breakeven: grab(/break-even\s*>=\s*([\d.]+)x/),
          timestamp: new Date().toISOString(),
          raw: out.trim(),
        });
      } catch (err) {
        sendJson(res, 500, { error: 'Live NVML benchmark failed', detail: String(err) });
      }
      return;
    }

    const carMatch = url.pathname.match(/^\/api\/car\/(\d+)$/);
    if (carMatch?.[1]) {
      const runId = Number.parseInt(carMatch[1], 10);
      if (!Number.isFinite(runId) || runId < 1 || runId > 512) {
        sendJson(res, 400, { error: 'Invalid runId (expected 1..512)' });
        return;
      }
      const morphRaw = Number.parseFloat(url.searchParams.get('morph') ?? '2.0');
      const morphMm = Number.isFinite(morphRaw) ? Math.min(2.0, Math.max(0.0, morphRaw)) : 2.0;
      const objParam = url.searchParams.get('objective') ?? 'drag_min';
      const objective = ALLOWED_OBJECTIVES.has(objParam) ? objParam : 'drag_min';
      const forceLive = url.searchParams.get('live') === '1';

      const cacheKey = `${runId}_${morphMm.toFixed(2)}_${objective}`;
      if (!forceLive && carCache.has(cacheKey)) {
        sendJson(res, 200, carCache.get(cacheKey)!);
        return;
      }

      // Fast static seed for initial default cars (F1-26 run_501 and DrivAerML run_11) when morph=2.0 & drag_min & not forceLive
      if (!forceLive && (runId === 11 || runId === 501) && Math.abs(morphMm - 2.0) < 1e-3 && objective === 'drag_min') {
        try {
          const pre = await fs.readFile(path.join(DATA_DIR, `car_${runId}.json`), 'utf8');
          carCache.set(cacheKey, pre);
          sendJson(res, 200, pre);
          return;
        } catch {
          // Fall through to live CUDA execution
        }
      }

      try {
        const json = await queueGpu(async () => {
          const { stdout } = await execFileAsync(
            AEROCORE_EXE,
            ['infer-json', '--run', String(runId), '--morph', morphMm.toFixed(2), '--objective', objective],
            { timeout: 45_000, maxBuffer: 16 * 1024 * 1024 },
          );
          return stdout;
        });
        // Validate JSON before caching
        JSON.parse(json);
        carCache.set(cacheKey, json);
        sendJson(res, 200, json);
      } catch (err) {
        sendJson(res, 500, {
          error: `Live CUDA inference failed for run_${runId}`,
          detail: String(err),
        });
      }
      return;
    }

    sendJson(res, 404, { error: `Unknown API route: ${url.pathname}` });
  };
}

function aerocoreCudaBridgePlugin(): Plugin {
  const mw = createCudaBridgeMiddleware();
  return {
    name: 'aerocore-cuda-bridge',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        void mw(req, res, next);
      });
    },
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => {
        void mw(req, res, next);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), aerocoreCudaBridgePlugin()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
  },
  build: {
    target: 'es2020',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
          motion: ['motion/react'],
        },
      },
    },
  },
});
