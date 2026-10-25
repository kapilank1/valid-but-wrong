import armsJson from "../../public/data/arms_race.json";
import benchJson from "../../public/data/bench_summary.json";
import edgeJson from "../../public/data/edge_bench.json";
import evalJson from "../../public/data/detector_eval_r2.json";
import factsJson from "../../public/data/facts.json";
import biasJson from "../../public/data/ses9_bias.json";
import ppoJson from "../../public/data/ses9_ppo.json";
import trtBatteryJson from "../../public/data/trt_bench_battery.json";
import trtJson from "../../public/data/trt_bench.json";
import {
  fmtDetected,
  fmtFixed,
  fmtFps,
  fmtHeroKm,
  fmtHours,
  fmtInt,
  fmtKm,
  fmtLatency,
  fmtMs,
  fmtPct,
  fmtTimes,
  fmtUs,
  launchName,
} from "./format";
import { packetFrame, type ReplayFile } from "./replay";

export type AuditRow = { claim: string; value: string; source: string; raw: string };

type PerRun = {
  scenario: string;
  detected: boolean;
  latency_s: number | null;
  max_lie_before_alert: number;
  max_lie: number;
};

type AttackBlock = {
  runs: number;
  detection_rate: number;
  mean_latency_s: number | null;
  mean_max_lie_before_alert_m: number;
  runs_alerting_before_onset: number;
  per_run: PerRun[];
};

type CleanBlock = {
  runs: number;
  launches: number;
  flight_hours: number;
  frames: number;
  runs_with_false_alert: number;
  ms_per_frame: number;
};

type DetectorBlock = {
  clean: CleanBlock;
  clean_test_only: { runs: number; flight_hours: number; frames: number; runs_with_false_alert: number };
  attacks: Record<string, Record<string, AttackBlock>>;
};

type TrtPrecision = {
  accuracy: { spike_decision_flips?: number; decision_flips?: number; max_abs_z_err?: number; max_abs_logit_err?: number };
  batch1: { p50_us: number };
  batches: Record<string, { p50_ms: number }>;
};

type TrtFile = {
  gpu: { name: string };
  tensorrt: string;
  int8_calibration: string;
  models: Record<string, {
    onnxruntime_cpu: { batch1: { p50_us: number }; batches: Record<string, { p50_ms: number }> };
    tensorrt: Record<string, TrtPrecision>;
  }>;
};

const evalR2 = evalJson as unknown as { detectors: Record<string, DetectorBlock> };
const arms = armsJson as unknown as {
  rounds: {
    attacker: string;
    defender: string;
    detection_rate: number;
    mean_latency_s: number;
    mean_max_lie_before_alert_m: number;
    clean_false_alert_runs: string;
    source: string;
  }[];
  clean_flight_hours: number;
  shipped_l3: string;
};
const trt = trtJson as unknown as TrtFile;
const trtBattery = trtBatteryJson as unknown as TrtFile;
const bench = benchJson as unknown as {
  datasets: Record<string, { precision: number; recall: number; f1: number; tp: number; fp: number; fn: number; channels: number; unique_channels: number; anomalies: number }>;
  baseline: { name: string; source_url: string; combined: { precision: number; recall: number; f1: number }; smap: { precision: number; recall: number; f1: number }; msl: { precision: number; recall: number; f1: number } };
};
const edge = edgeJson as unknown as {
  parity: { golden_sets: Record<string, { frames: number; alert_frames_cpp: number; alert_frames_python: number }>; max_abs_error: Record<string, number>; mismatches: { alert_frames: number } };
  bench: { total_us: { p50: number; mean: number }; l1_us: { p50: number }; l2_us: { p50: number }; frames_per_s: number };
  python_reference_ms_per_frame: { base: number };
  not_yet_measured: string;
};
const facts = factsJson as {
  falcon9_launches: number;
  rate_hz: number;
  l1_rule_count: number;
  vz_10s_clean_max_mps: number;
  vz_60s_clean_max_mps: number;
  vz_10s_threshold_mps: number;
  vz_60s_threshold_mps: number;
  tau: number;
  alert_k: number;
  alert_n: number;
  tau_clean_peak: number;
  tau_clean_peak_scenario: string;
  l2_window_frames: number;
  l3_context_frames: number;
  l3_persistence_k: number;
  l3_persistence_n: number;
  l3_logit_threshold: number;
  l3_feature_count: number;
  l3_excludes_corridor: boolean;
};
const ppoReplay = ppoJson as unknown as ReplayFile;
const biasReplay = biasJson as unknown as ReplayFile;

const audit: AuditRow[] = [];

function cite(claim: string, value: string, source: string, raw: string): string {
  audit.push({ claim, value, source, raw });
  return value;
}

function attack(det: string, name: string, intensity: string): AttackBlock {
  const block = evalR2.detectors[det]?.attacks[name]?.[intensity];
  if (!block) throw new Error(`missing ${det} ${name} ${intensity}`);
  return block;
}

function ses(det: string): PerRun {
  const row = attack(det, "ppo", "1.0").per_run.find((r) => r.scenario === "falcon9:ses-9");
  if (!row) throw new Error(`missing SES-9 ppo row for ${det}`);
  return row;
}

const EVAL = "results/detector_eval_r2.json";
const baseSes = ses("base");
const hardSes = ses("hardened");

const heroBaseLie = cite("SES-9 PPO base lie before alert", fmtHeroKm(baseSes.max_lie_before_alert), EVAL, `${baseSes.max_lie_before_alert} m`);
const heroBaseLat = cite("SES-9 PPO base latency", fmtLatency(baseSes.latency_s), EVAL, `${baseSes.latency_s} s`);
const heroHardLie = cite("SES-9 PPO hardened lie before alert", fmtHeroKm(hardSes.max_lie_before_alert), EVAL, `${hardSes.max_lie_before_alert} m`);
const heroHardLat = cite("SES-9 PPO hardened latency", fmtLatency(hardSes.latency_s), EVAL, `${hardSes.latency_s} s`);

const baseClean = evalR2.detectors.base!.clean;
const hardClean = evalR2.detectors.hardened!.clean;
const baseTest = evalR2.detectors.base!.clean_test_only;
const hardTest = evalR2.detectors.hardened!.clean_test_only;

const falseBase = cite("Base clean false alerts", `${baseClean.runs_with_false_alert} of ${baseClean.runs}`, EVAL, `${baseClean.runs_with_false_alert}/${baseClean.runs}`);
const falseHard = cite("Hardened clean false alerts", `${hardClean.runs_with_false_alert} of ${hardClean.runs}`, EVAL, `${hardClean.runs_with_false_alert}/${hardClean.runs}`);
const hours = cite("Clean holdout flight hours", fmtHours(baseClean.flight_hours), EVAL, String(baseClean.flight_hours));
const cleanFrames = cite("Clean holdout frames", fmtInt(baseClean.frames), EVAL, String(baseClean.frames));
const launchesHoldout = cite("Holdout launches", String(baseClean.launches), EVAL, String(baseClean.launches));
const testFalse = cite("Test-half false alerts", `${baseTest.runs_with_false_alert} of ${baseTest.runs}`, EVAL, `base ${baseTest.runs_with_false_alert}/${baseTest.runs}; hardened ${hardTest.runs_with_false_alert}/${hardTest.runs}`);
const testHours = cite("Test-half flight hours", fmtHours(baseTest.flight_hours), EVAL, String(baseTest.flight_hours));
const testFrames = cite("Test-half frames", fmtInt(baseTest.frames), EVAL, String(baseTest.frames));
const baseMs = cite("Base ms per frame", fmtMs(baseClean.ms_per_frame), EVAL, String(baseClean.ms_per_frame));
const hardMs = cite("Hardened ms per frame", fmtMs(hardClean.ms_per_frame), EVAL, String(hardClean.ms_per_frame));

const ATTACK_ORDER: { key: string; label: string; story: string }[] = [
  { key: "bias", label: "Constant bias", story: "A fixed altitude offset, full size on the first forged frame. It breaks vertical velocity against the change in altitude on the spot." },
  { key: "drift", label: "Slow drift (30 m/s)", story: "Altitude ramps slowly enough to hide inside a short window. The 60-second physics rule, and the hardened detector, close it much sooner than the base detector does." },
  { key: "replay", label: "Replay", story: "Earlier true frames played back under fresh sequence numbers and a fresh mission clock." },
  { key: "freeze", label: "Freeze", story: "Every channel holds the last pre-attack value. The vehicle keeps flying; the link does not." },
  { key: "coordinated", label: "Coordinated", story: "A kinematically consistent fake: the velocity channels move with the position channels, so the obvious one-variable checks stay quieter." },
  { key: "ppo", label: "PPO agent (round 1)", story: "Trained against the base detector. It may move altitude, vertical velocity, and speed, and it grows a lie the base score stays under threshold for a long time." },
  { key: "ppo_r2", label: "PPO agent, round 2", story: "The same learner retrained against hardened r1. It settles on a smaller lie. Base misses it on one held-out launch; hardened r2 does not." },
];

export type AttackRow = {
  key: string;
  label: string;
  story: string;
  baseDetected: string;
  baseLatency: string;
  baseLie: string;
  hardDetected: string;
  hardLatency: string;
  hardLie: string;
  footnote: string | null;
};

function rowFor(key: string, label: string, intensity: string): Omit<AttackRow, "story" | "footnote"> & { footnote: string | null } {
  const b = attack("base", key, intensity);
  const h = attack("hardened", key, intensity);
  const missed = b.per_run.filter((r) => !r.detected).map((r) => launchName(r.scenario));
  const footnote = missed.length
    ? cite(
        `${label} base missed`,
        `Mean latency is over the ${Math.round(b.detection_rate * b.runs)} launches that alerted. Base never alerted on ${missed.join(", ")}.`,
        EVAL,
        missed.join(","),
      )
    : null;
  return {
    key,
    label,
    baseDetected: cite(`${label} base detected`, fmtDetected(b.detection_rate, b.runs), EVAL, String(b.detection_rate)),
    baseLatency: cite(`${label} base latency`, fmtLatency(b.mean_latency_s), EVAL, String(b.mean_latency_s)),
    baseLie: cite(`${label} base lie`, fmtKm(b.mean_max_lie_before_alert_m), EVAL, `${b.mean_max_lie_before_alert_m} m`),
    hardDetected: cite(`${label} hardened detected`, fmtDetected(h.detection_rate, h.runs), EVAL, String(h.detection_rate)),
    hardLatency: cite(`${label} hardened latency`, fmtLatency(h.mean_latency_s), EVAL, String(h.mean_latency_s)),
    hardLie: cite(`${label} hardened lie`, fmtKm(h.mean_max_lie_before_alert_m), EVAL, `${h.mean_max_lie_before_alert_m} m`),
    footnote,
  };
}

const attacks: AttackRow[] = ATTACK_ORDER.map((a) => ({ ...rowFor(a.key, a.label, "1.0"), story: a.story }));

const lowOrder = ["bias", "drift", "replay", "freeze", "coordinated"] as const;
const lowIntensity: AttackRow[] = lowOrder.map((key) => {
  const label = ATTACK_ORDER.find((a) => a.key === key)!.label;
  return { ...rowFor(key, `${label} @ 0.4`, "0.4"), story: "" };
});

const early = [...attacks, ...lowIntensity].filter((r) => {
  const key = r.key;
  const intensity = r.label.includes("@ 0.4") ? "0.4" : "1.0";
  const name = intensity === "0.4" ? key : key;
  return attack("base", name, intensity).runs_alerting_before_onset + attack("hardened", name, intensity).runs_alerting_before_onset > 0;
});

function arm(attacker: string, defender: string) {
  const row = arms.rounds.find((r) => r.attacker.startsWith(attacker) && r.defender === defender);
  if (!row) throw new Error(`missing arms row ${attacker} / ${defender}`);
  return row;
}

const r1base = arm("PPO r1", "base");
const r1h1 = arm("PPO r1", "hardened r1");
const r2base = arm("PPO r2", "base");
const r2h1 = arm("PPO r2", "hardened r1");
const r2h2 = arm("PPO r2", "hardened r2");
const r1h2 = arm("PPO r1", "hardened r2");
const ARMS = "results/arms_race.json";

export type ArmRow = {
  attacker: string;
  defender: string;
  detected: string;
  latency: string;
  latencyRaw: number;
  lie: string;
  clean: string;
  tone: "base" | "r1" | "r2";
};

function armRow(row: (typeof arms.rounds)[number], tone: ArmRow["tone"]): ArmRow {
  const runs = 6;
  return {
    attacker: row.attacker,
    defender: row.defender,
    detected: cite(`${row.attacker} vs ${row.defender} detected`, fmtDetected(row.detection_rate, runs), ARMS, String(row.detection_rate)),
    latency: cite(`${row.attacker} vs ${row.defender} latency`, fmtLatency(row.mean_latency_s), ARMS, `${row.mean_latency_s} s`),
    latencyRaw: row.mean_latency_s,
    lie: cite(`${row.attacker} vs ${row.defender} lie`, fmtKm(row.mean_max_lie_before_alert_m), ARMS, `${row.mean_max_lie_before_alert_m} m`),
    clean: cite(`${row.attacker} vs ${row.defender} clean`, row.clean_false_alert_runs, ARMS, row.clean_false_alert_runs),
    tone,
  };
}

const armRows: ArmRow[] = [
  armRow(r1base, "base"),
  armRow(r1h1, "r1"),
  armRow(r2base, "base"),
  armRow(r2h1, "r1"),
  armRow(r2h2, "r2"),
  armRow(r1h2, "r2"),
];

const survival = cite(
  "PPO r2 survival vs hardened r1, relative to PPO r1",
  fmtTimes(r2h1.mean_latency_s, r1h1.mean_latency_s),
  ARMS,
  `${r2h1.mean_latency_s} / ${r1h1.mean_latency_s}`,
);

const TRT = "results/trt_bench.json";
const TRT_B = "results/trt_bench_battery.json";

function batchMs(file: TrtFile, model: "l2" | "l3", prec: "cpu" | "fp32" | "fp16" | "int8", batch: string): number {
  const m = file.models[model];
  if (!m) throw new Error(model);
  if (prec === "cpu") {
    const cell = m.onnxruntime_cpu.batches[batch];
    if (!cell) throw new Error(`cpu ${model} ${batch}`);
    return cell.p50_ms;
  }
  const cell = m.tensorrt[prec]?.batches[batch];
  if (!cell) throw new Error(`${prec} ${model} ${batch}`);
  return cell.p50_ms;
}

export type TrtRow = { streams: string; model: string; cpu: string; fp32: string; fp16: string; int8: string };

const trtRows: TrtRow[] = (["l2", "l3"] as const).flatMap((model) =>
  (["4096", "16384"] as const).map((batch) => ({
    streams: cite(`TRT ${model} ${batch} streams`, fmtInt(Number(batch)), TRT, batch),
    model: model === "l2" ? "L2 GRU" : "L3 CNN",
    cpu: cite(`TRT ${model} ${batch} CPU`, fmtMs(batchMs(trt, model, "cpu", batch)), TRT, String(batchMs(trt, model, "cpu", batch))),
    fp32: cite(`TRT ${model} ${batch} FP32`, fmtMs(batchMs(trt, model, "fp32", batch)), TRT, String(batchMs(trt, model, "fp32", batch))),
    fp16: cite(`TRT ${model} ${batch} FP16`, fmtMs(batchMs(trt, model, "fp16", batch)), TRT, String(batchMs(trt, model, "fp16", batch))),
    int8: cite(`TRT ${model} ${batch} INT8`, fmtMs(batchMs(trt, model, "int8", batch)), TRT, String(batchMs(trt, model, "int8", batch))),
  })),
);

const fp16Sum = batchMs(trt, "l2", "fp16", "16384") + batchMs(trt, "l3", "fp16", "16384");
const fleetMs = cite("FP16 L2+L3 at 16,384 streams", fmtMs(fp16Sum), TRT, `${batchMs(trt, "l2", "fp16", "16384")}+${batchMs(trt, "l3", "fp16", "16384")}`);
const l2Speed = cite("L2 FP16 speedup at 16,384", fmtTimes(batchMs(trt, "l2", "cpu", "16384"), batchMs(trt, "l2", "fp16", "16384")), TRT, "cpu/fp16");
const l3Speed = cite("L3 FP16 speedup at 16,384", fmtTimes(batchMs(trt, "l3", "cpu", "16384"), batchMs(trt, "l3", "fp16", "16384")), TRT, "cpu/fp16");
const l2Flips = trt.models.l2!.tensorrt.fp16!.accuracy.spike_decision_flips ?? 0;
const l3Flips = trt.models.l3!.tensorrt.fp16!.accuracy.decision_flips ?? 0;
const int8Flips = trt.models.l3!.tensorrt.int8!.accuracy.decision_flips ?? 0;
const fp16FlipText = cite("FP16 decision flips", `${l2Flips === 0 && l3Flips === 0 ? "0" : fmtPct(l3Flips)}`, TRT, `L2 ${l2Flips}, L3 ${l3Flips}`);
const int8FlipText = cite("INT8 L3 decision flips", fmtPct(int8Flips), TRT, String(int8Flips));
const gpuName = cite("TensorRT GPU", trt.gpu.name, TRT, trt.gpu.name);
const trtVersion = cite("TensorRT version", trt.tensorrt, TRT, trt.tensorrt);
const int8Cal = cite("INT8 calibration", trt.int8_calibration, TRT, trt.int8_calibration);

const bSum16 = batchMs(trtBattery, "l2", "fp16", "16384") + batchMs(trtBattery, "l3", "fp16", "16384");
const bSum4 = batchMs(trtBattery, "l2", "fp16", "4096") + batchMs(trtBattery, "l3", "fp16", "4096");
const battery16 = cite("Battery FP16 L2+L3 at 16,384", fmtMs(bSum16), TRT_B, String(bSum16));
const battery4 = cite("Battery FP16 L2+L3 at 4,096", fmtMs(bSum4), TRT_B, String(bSum4));

const l2Batch1Cpu = trt.models.l2!.onnxruntime_cpu.batch1.p50_us;
const l3Batch1Cpu = trt.models.l3!.onnxruntime_cpu.batch1.p50_us;
const l2Batch1Gpu = trt.models.l2!.tensorrt.fp16!.batch1.p50_us;
const l3Batch1Gpu = trt.models.l3!.tensorrt.fp16!.batch1.p50_us;
const batch1 = {
  l2cpu: cite("L2 CPU batch 1", `${fmtFixed(l2Batch1Cpu, 1)} µs`, TRT, String(l2Batch1Cpu)),
  l3cpu: cite("L3 CPU batch 1", `${fmtFixed(l3Batch1Cpu, 1)} µs`, TRT, String(l3Batch1Cpu)),
  l2gpu: cite("L2 FP16 batch 1", `${fmtFixed(l2Batch1Gpu, 1)} µs`, TRT, String(l2Batch1Gpu)),
  l3gpu: cite("L3 FP16 batch 1", `${fmtFixed(l3Batch1Gpu, 1)} µs`, TRT, String(l3Batch1Gpu)),
};

const BENCH = "results/bench_summary.json";
const datasetOrder = [
  ["smap", "SMAP, ours"],
  ["msl", "MSL, ours"],
  ["combined", "Combined, ours"],
] as const;

export type BenchRow = { name: string; precision: string; recall: string; f1: string; counts: string };

const benchRows: BenchRow[] = datasetOrder.map(([key, name]) => {
  const d = bench.datasets[key]!;
  return {
    name,
    precision: cite(`${name} precision`, fmtPct(d.precision), BENCH, String(d.precision)),
    recall: cite(`${name} recall`, fmtPct(d.recall), BENCH, String(d.recall)),
    f1: cite(`${name} F1`, fmtPct(d.f1), BENCH, String(d.f1)),
    counts: cite(`${name} TP/FP/FN`, `${d.tp} / ${d.fp} / ${d.fn}`, BENCH, `${d.tp}/${d.fp}/${d.fn}`),
  };
});

const teleRows: BenchRow[] = (["smap", "msl", "combined"] as const).map((key) => {
  const d = bench.baseline[key];
  const name = key === "combined" ? "Telemanom, combined" : `Telemanom, ${key.toUpperCase()}`;
  return {
    name,
    precision: cite(`${name} precision`, fmtPct(d.precision), BENCH, String(d.precision)),
    recall: cite(`${name} recall`, fmtPct(d.recall), BENCH, String(d.recall)),
    f1: cite(`${name} F1`, fmtPct(d.f1), BENCH, String(d.f1)),
    counts: "—",
  };
});

const f1Gap = cite(
  "F1 gap vs Telemanom, points",
  ((bench.baseline.combined.f1 - bench.datasets.combined!.f1) * 100).toFixed(1),
  BENCH,
  `${bench.baseline.combined.f1} - ${bench.datasets.combined!.f1}`,
);

const streams = cite("SMAP/MSL labeled streams", String(bench.datasets.combined!.channels), BENCH, String(bench.datasets.combined!.channels));
const uniqueChannels = cite("SMAP/MSL unique channels", String(bench.datasets.combined!.unique_channels), BENCH, String(bench.datasets.combined!.unique_channels));
const anomalies = cite("SMAP/MSL labeled anomalies", String(bench.datasets.combined!.anomalies), BENCH, String(bench.datasets.combined!.anomalies));

const EDGE = "results/edge_bench.json";
const parityFrames = Object.values(edge.parity.golden_sets).reduce((sum, g) => sum + g.frames, 0);
const edgeFrames = cite("Edge parity frames", fmtInt(parityFrames), EDGE, String(parityFrames));
const edgeUs = cite("Edge p50 microseconds", fmtUs(edge.bench.total_us.p50), EDGE, String(edge.bench.total_us.p50));
const edgeL1 = cite("Edge L1 p50 microseconds", fmtUs(edge.bench.l1_us.p50), EDGE, String(edge.bench.l1_us.p50));
const edgeL2 = cite("Edge L2 p50 microseconds", fmtUs(edge.bench.l2_us.p50), EDGE, String(edge.bench.l2_us.p50));
const edgeFps = cite("Edge frames per second", fmtFps(edge.bench.frames_per_s), EDGE, String(edge.bench.frames_per_s));
const edgePython = cite("Python base ms per frame (edge reference)", fmtFixed(edge.python_reference_ms_per_frame.base, 2), EDGE, String(edge.python_reference_ms_per_frame.base));
const edgeSpeed = cite(
  "C++ vs Python frame cost",
  fmtTimes(edge.python_reference_ms_per_frame.base, edge.bench.total_us.p50 / 1000),
  EDGE,
  `${edge.python_reference_ms_per_frame.base} ms / ${edge.bench.total_us.p50} µs`,
);
const maxErr = Math.max(...Object.values(edge.parity.max_abs_error));
const edgeError = cite("Edge max absolute error", String(maxErr), EDGE, JSON.stringify(edge.parity.max_abs_error));
const alertMismatch = Object.values(edge.parity.golden_sets).every((g) => g.alert_frames_cpp === g.alert_frames_python) && edge.parity.mismatches.alert_frames === 0;
const edgeAlerts = cite("Edge alert-frame mismatches", alertMismatch ? "0" : "mismatch", EDGE, String(edge.parity.mismatches.alert_frames));

const FACTS = "apps/site/public/data/facts.json";
const nLaunches = cite("Falcon 9 launches", String(facts.falcon9_launches), "data/processed/falcon9/index.json", String(facts.falcon9_launches));
const rate = cite("Falcon 9 rate", String(facts.rate_hz), FACTS, String(facts.rate_hz));
const framePeriod = cite("Frame period", String(Math.round(1000 / facts.rate_hz)), FACTS, `${1000 / facts.rate_hz} ms`);
const rules = cite("L1 rule count", String(facts.l1_rule_count), "models/l1_thresholds.json", String(facts.l1_rule_count));
const vz10 = cite("Clean |vz − dalt/dt| max, 10 s", fmtFixed(facts.vz_10s_clean_max_mps, 1), "models/l1_thresholds.json", String(facts.vz_10s_clean_max_mps));
const vz60 = cite("Clean |vz − dalt/dt| max, 60 s", fmtFixed(facts.vz_60s_clean_max_mps, 1), "models/l1_thresholds.json", String(facts.vz_60s_clean_max_mps));
const thr10 = cite("10 s vz rule threshold", fmtFixed(facts.vz_10s_threshold_mps, 1), "models/l1_thresholds.json", String(facts.vz_10s_threshold_mps));
const thr60 = cite("60 s vz rule threshold", fmtFixed(facts.vz_60s_threshold_mps, 1), "models/l1_thresholds.json", String(facts.vz_60s_threshold_mps));
const tau = cite("Alert threshold tau", fmtFixed(facts.tau, 2), "models/l1_alert.json", String(facts.tau));
const alertK = cite("Base alert k", String(facts.alert_k), "models/l1_alert.json", String(facts.alert_k));
const alertN = cite("Base alert n", String(facts.alert_n), "models/l1_alert.json", String(facts.alert_n));
const peak = cite("Worst clean calibration peak", fmtFixed(facts.tau_clean_peak, 4), "models/l1_alert.json", String(facts.tau_clean_peak));
const peakScenario = cite("Worst clean calibration launch", launchName(facts.tau_clean_peak_scenario), "models/l1_alert.json", facts.tau_clean_peak_scenario);
const l2s = cite("L2 window", String(facts.l2_window_frames / facts.rate_hz), "vbw/detector/l2.py", `${facts.l2_window_frames} frames`);
const l3s = cite("L3 context", String(facts.l3_context_frames / facts.rate_hz), "models/l3_falcon9_meta.json", `${facts.l3_context_frames} frames`);
const l3k = cite("L3 persistence k", String(facts.l3_persistence_k), "models/l3_falcon9_meta.json", String(facts.l3_persistence_k));
const l3n = cite("L3 persistence n", String(facts.l3_persistence_n), "models/l3_falcon9_meta.json", String(facts.l3_persistence_n));
const logit = cite("L3 logit threshold", fmtFixed(facts.l3_logit_threshold, 2), "models/l3_falcon9_meta.json", String(facts.l3_logit_threshold));
const l3feats = cite("L3 feature count", String(facts.l3_feature_count), "models/l3_falcon9_meta.json", String(facts.l3_feature_count));

const packet = packetFrame(ppoReplay);
const packetLie = cite("Packet altitude lie", fmtHeroKm(packet.lieM), "apps/site/public/data/ses9_ppo.json", `${packet.lieM} m at t=${packet.t}`);
const packetT = cite("Packet mission time", packet.t.toFixed(1), "apps/site/public/data/ses9_ppo.json", String(packet.t));
const packetScore = cite("Packet base score", packet.baseScore.toFixed(2), "apps/site/public/data/ses9_ppo.json", String(packet.baseScore));

const replayBaseLat = cite("SES-9 replay base latency", fmtLatency(ppoReplay.summary.base_latency_s), "apps/site/public/data/ses9_ppo.json", String(ppoReplay.summary.base_latency_s));
const replayBaseLie = cite("SES-9 replay base lie", fmtKm(ppoReplay.summary.base_max_lie_before_alert_m), "apps/site/public/data/ses9_ppo.json", String(ppoReplay.summary.base_max_lie_before_alert_m));
const replayHardLat = cite("SES-9 replay hardened latency", fmtLatency(ppoReplay.summary.hard_latency_s), "apps/site/public/data/ses9_ppo.json", String(ppoReplay.summary.hard_latency_s));
const replayHardLie = cite("SES-9 replay hardened lie", fmtKm(ppoReplay.summary.hard_max_lie_before_alert_m), "apps/site/public/data/ses9_ppo.json", String(ppoReplay.summary.hard_max_lie_before_alert_m));
const biasLat = cite("SES-9 bias replay latency", fmtLatency(biasReplay.summary.base_latency_s), "apps/site/public/data/ses9_bias.json", `base ${biasReplay.summary.base_latency_s}; hard ${biasReplay.summary.hard_latency_s}`);
const biasLie = cite("SES-9 bias replay lie", fmtKm(biasReplay.summary.base_max_lie_before_alert_m), "apps/site/public/data/ses9_bias.json", String(biasReplay.summary.base_max_lie_before_alert_m));

const tigerRows = cite("Tiger Data demo rows", "8,961", "docs/INTEGRATIONS.md", "live demo, 64 batches, 0 errors");
const tigerBatches = cite("Tiger Data demo batches", "64", "docs/INTEGRATIONS.md", "64");
const tigerErrors = cite("Tiger Data demo errors", "0", "docs/INTEGRATIONS.md", "0");
const timescale = cite("TimescaleDB version", "2.31.0", "docs/INTEGRATIONS.md", "2.31.0");
const buckets = cite("Timeline one-second buckets", "300", "docs/INTEGRATIONS.md", "300");
const cartesiaAlerts = cite("Cartesia alerts spoken in the live demo", "4", "docs/INTEGRATIONS.md", "4 × POST /api/tts 200");
const cartesiaModel = cite("Cartesia model", "sonic-3.6", "docs/INTEGRATIONS.md", "sonic-3.6");
const vultrPrice = cite("Vultr vc2-2c-4gb price quoted 2026-10-24", "$0.027/hour", "docs/INTEGRATIONS.md", "not deployed");

const pyTests = cite("Python tests collected", "221", "pytest --collect-only on 2026-10-24", "221 collected; TensorRT module skipped without tensorrt");
const consoleTests = cite("Console test cases", "75", "apps/console/src/**/*.test.ts", "75 it/test calls");
const cppSuites = cite("C++ test suites", "3", "edge/SPEC.md", "test_frame, test_config, test_detector");

const ppoDetected = attacks.find((a) => a.key === "ppo")!;

export const site = {
  audit,
  hero: {
    baseLie: heroBaseLie,
    baseLatency: heroBaseLat,
    hardLie: heroHardLie,
    hardLatency: heroHardLat,
    falseAlerts: falseBase,
    falseAlertsHard: falseHard,
    hours,
    launches: nLaunches,
    f1: benchRows[2]!.f1,
    teleF1: teleRows[2]!.f1,
    fleetMs,
    fleetStreams: "16,384",
  },
  clean: { frames: cleanFrames, launches: launchesHoldout, testFalse, testHours, testFrames, baseMs, hardMs, framePeriod, earlyAlerts: early.length === 0 },
  attacks,
  lowIntensity,
  arms: { rows: armRows, survival, r1h1Latency: armRows[1]!.latency, r2h1Latency: armRows[3]!.latency, shipped: arms.shipped_l3 },
  trt: { rows: trtRows, fleetMs, l2Speed, l3Speed, fp16FlipText, int8FlipText, gpuName, trtVersion, int8Cal, battery16, battery4, batch1 },
  bench: { rows: benchRows, tele: teleRows, f1Gap, streams, uniqueChannels, anomalies, paper: bench.baseline.name, url: bench.baseline.source_url },
  edge: { frames: edgeFrames, us: edgeUs, l1: edgeL1, l2: edgeL2, fps: edgeFps, pythonMs: edgePython, speed: edgeSpeed, error: edgeError, alerts: edgeAlerts, notMeasured: edge.not_yet_measured },
  physics: { rules, vz10, vz60, thr10, thr60, tau, alertK, alertN, peak, peakScenario, l2s, l3s, l3k, l3n, logit, l3feats, excludesCorridor: facts.l3_excludes_corridor, rate },
  packet: { lie: packetLie, t: packetT, baseScore: packetScore },
  replay: { baseLat: replayBaseLat, baseLie: replayBaseLie, hardLat: replayHardLat, hardLie: replayHardLie, biasLat, biasLie, tau },
  tests: { python: pyTests, console: consoleTests, cpp: cppSuites },
  integrations: { tigerRows, tigerBatches, tigerErrors, timescale, buckets, cartesiaAlerts, cartesiaModel, vultrPrice },
  ppoCaught: ppoDetected.hardDetected,
};

export { biasReplay, ppoReplay };
