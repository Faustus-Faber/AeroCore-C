export type FieldMode = 'cp_pred' | 'cp_gt' | 'cp_err' | 'tau_mag' | 'adjoint';
export type DisplayFieldMode = 'livery' | FieldMode;
export type ChassisMode = 'f1_26' | 'drivaer';
export type AeroMode = 'z_corner' | 'x_straight';
export type SmokeRakePreset = 'centerline' | 'full' | 'vortices' | 'underfloor';
export type SmokeStyle = 'glycol' | 'velocity';
export type AdjointObjective = 'drag_min' | 'downforce_max' | 'ld_opt';
export type CameraPreset = 'aero_34' | 'side' | 'rear_wake' | 'underbody' | 'top_plan';
export type WorkspaceTab = 'tunnel' | 'benchmarks' | 'ood' | 'engine';
export type ThemeMode = 'dark' | 'light';

export interface BenchmarkMeta {
  split: string;
  n_train: number;
  n_val: number;
  n_test: number;
  n_total_real: number;
  n_points: number;
  params_per_member: number;
  n_ensemble: number;
  alpha_cd: number;
  alpha_cl: number;
}

export interface HardwareTelemetry {
  gpu: string;
  latency_ms: number;
  cars_per_sec: number;
  watts: number;
  mj_per_car: number;
  cars_per_kwh: number;
  model_vram_mb: number;
  peak_vram_mb: number;
  fia_pool_kw: number;
  fia_cap_pct: number;
  fia_breakeven: number;
  timestamp?: string;
}

export interface ConstRefSummary {
  trivial_mae: number;
  pure_nn_mae: number;
  pure_nn_r2: number;
  aero_gp_mae: number;
  aero_gp_r2: number;
  fused_mae: number;
  fused_r2: number;
  autocfd5_scratch_mae: number;
  autocfd5_scratch_r2: number;
  physicsx_lpm_mae: number;
  physicsx_lpm_r2: number;
}

export interface SplitSummaryMetrics {
  cd_mae: number;
  cd_rmse: number;
  cd_p95: number;
  cd_r2: number;
  cd_spearman: number;
  cl_mae: number;
  clf_mae: number;
  clr_mae: number;
  cl_r2?: number;
  cl_spearman?: number;
  cp_l2: number;
  tau_l2: number;
  gp_std?: number;
  u_ood?: number;
  corr_u_e: number;
  abstain80: number;
  abstain50: number;
}

export interface OodSplitResult {
  name: 'geometry' | 'high_drag' | 'low_drag' | 'rear_separation';
  n: number;
  cd_mae: number;
  cd_rmse: number;
  cd_p95: number;
  cd_r2: number;
  cd_spearman: number;
  cl_mae: number;
  cp_l2: number;
  tau_l2: number;
  abstain80: number;
  abstain50: number;
  auroc: number;
  runs: number[];
}

export interface TestCarRow {
  run_id: number;
  a_ref: number;
  cd_gt: number;
  cd_nn: number;
  cd_gp: number;
  cd_fus: number;
  cd_gt_cr: number;
  cd_nn_cr: number;
  cd_gp_cr: number;
  cd_fus_cr: number;
  cl_gt: number;
  cl_fus: number;
  cp_l2: number;
  ens_std: number;
  gp_std: number;
  ood_u: number;
}

export interface CatalogCar {
  run_id: number;
  split: 'test' | 'val' | 'train';
  a_ref: number;
  cd_gt: number;
  cl_gt: number;
}

export interface BenchmarkPayload {
  meta: BenchmarkMeta;
  hardware: HardwareTelemetry;
  summary: {
    constref: ConstRefSummary;
    fused: SplitSummaryMetrics;
    pure_nn: SplitSummaryMetrics;
  };
  ood_splits: OodSplitResult[];
  test_cars: TestCarRow[];
  catalog: CatalogCar[];
}

export interface CarMeshData {
  n: number;
  px: number[];
  py: number[];
  pz: number[];
  nx: number[];
  ny: number[];
  nz: number[];
  area: number[];
  cp_gt: number[];
  cp_pred: number[];
  cp_morphed: number[];
  tau_mag: number[];
  sens: number[];
  disp_mm: number[];
}

export interface CarSimulationPayload {
  run_id: number;
  a_ref: number;
  l_ref: number;
  total_area: number;
  telemetry: {
    gpu: string;
    ensemble_ms: number;
    single_pass_ms: number;
    adjoint_ms: number;
    watts: number;
    vram_mb: number;
    model_vram_mb: number;
  };
  forces: {
    gt: { cd: number; cd_constref: number; cl: number; clf: number; clr: number; balance_front_pct: number };
    pure_nn: { cd: number; cd_constref: number; cl: number; clf: number; clr: number; err_cts: number; err_constref_cts: number };
    aero_gp: { cd: number; cd_constref: number; cl: number; err_cts: number; err_constref_cts: number };
    fused: { cd: number; cd_constref: number; cl: number; clf: number; clr: number; balance_front_pct: number; err_cts: number; err_constref_cts: number; w_gp: number };
    cp_rel_l2_pct: number;
    tau_rel_l2_pct: number;
    ens_std_cts: number;
    gp_std_cts: number;
    ood_score_cts: number;
  };
  adjoint: {
    objective: AdjointObjective;
    morph_mm: number;
    extra_radgs: number;
    base_cd: number;
    morphed_cd: number;
    delta_cd_counts: number;
    base_cl: number;
    morphed_cl: number;
    delta_cl_points: number;
    delta_balance_pct: number;
    pred_dJ: number;
    actual_dJ: number;
    taylor_match_pct: number;
    n_added: number;
    n_removed: number;
    max_outward_mm: number;
    max_inward_mm: number;
    rms_disp_mm: number;
    net_vol_liters: number;
  };
  mesh: CarMeshData;
}
