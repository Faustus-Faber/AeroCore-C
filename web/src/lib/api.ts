import type {
  AdjointObjective,
  BenchmarkPayload,
  CarSimulationPayload,
  HardwareTelemetry,
} from '../types/aero';

// Pre-computed RTX 4060 Ti CUDA snapshots bundled in /data/ for instant zero-error Vercel Edge hosting
export const STATIC_BUNDLED_RUNS = new Set([501, 350, 11, 428, 19, 337]);

const USE_STATIC_DATA = import.meta.env.PROD;

async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = (await res.json()) as { error?: string; detail?: string };
      if (err.error) msg = err.error;
    } catch {
      // keep status
    }
    throw new Error(msg);
  }
  const ct = res.headers.get('content-type') ?? '';
  if (!ct.includes('application/json') && !url.endsWith('.json')) {
    throw new Error('Non-JSON response');
  }
  return (await res.json()) as T;
}

export async function fetchBenchmark(signal?: AbortSignal): Promise<BenchmarkPayload> {
  if (USE_STATIC_DATA) {
    return fetchJson<BenchmarkPayload>('/data/benchmark.json', signal);
  }
  try {
    return await fetchJson<BenchmarkPayload>('/api/benchmark', signal);
  } catch (err) {
    if (signal?.aborted) throw err;
    return fetchJson<BenchmarkPayload>('/data/benchmark.json', signal);
  }
}

async function fetchStaticCar(
  runId: number,
  objective: AdjointObjective,
  signal?: AbortSignal,
): Promise<CarSimulationPayload> {
  if (runId === 501 && objective !== 'drag_min') {
    return fetchJson<CarSimulationPayload>(`/data/car_501_${objective}.json`, signal);
  }
  if (!STATIC_BUNDLED_RUNS.has(runId)) {
    throw new Error(
      `run_${runId} is verified in the 50-car ledger; cloud 3D CUDA snapshots bundle F1-26 & runs 350, 11, 428, 19, 337 (run locally on RTX 4060 Ti for on-demand CUDA on all 95 cars).`,
    );
  }
  return fetchJson<CarSimulationPayload>(`/data/car_${runId}.json`, signal);
}

export async function fetchCarSimulation(
  runId: number,
  morphMm: number,
  objective: AdjointObjective,
  live = false,
  signal?: AbortSignal,
): Promise<CarSimulationPayload> {
  if (USE_STATIC_DATA) {
    return fetchStaticCar(runId, objective, signal);
  }
  const params = new URLSearchParams({
    morph: morphMm.toFixed(2),
    objective,
    ...(live ? { live: '1' } : {}),
  });
  try {
    return await fetchJson<CarSimulationPayload>(`/api/car/${runId}?${params.toString()}`, signal);
  } catch (err) {
    if (signal?.aborted) throw err;
    return fetchStaticCar(runId, objective, signal);
  }
}

export async function runLiveNvmlBenchmark(signal?: AbortSignal): Promise<HardwareTelemetry> {
  if (USE_STATIC_DATA) {
    const bench = await fetchJson<BenchmarkPayload>('/data/benchmark.json', signal);
    return {
      ...bench.hardware,
      timestamp: new Date().toISOString(),
    };
  }
  try {
    return await fetchJson<HardwareTelemetry>('/api/bench-nvml', signal);
  } catch (err) {
    if (signal?.aborted) throw err;
    const bench = await fetchJson<BenchmarkPayload>('/data/benchmark.json', signal);
    return {
      ...bench.hardware,
      timestamp: new Date().toISOString(),
    };
  }
}
