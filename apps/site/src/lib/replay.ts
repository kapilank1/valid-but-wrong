export type ReplaySeries = {
  t: number[];
  alt_true_m: number[];
  alt_reported_m: number[];
  base_score: number[];
  base_l1: number[];
  base_l2: number[];
  base_alert: number[];
  hard_score: number[];
  hard_l1: number[];
  hard_l2: number[];
  hard_l3_prob: (number | null)[];
  hard_alert: number[];
};

export type ReplaySummary = {
  frames_full: number;
  frames_exported: number;
  t0: number;
  t1: number;
  base_first_alert_t: number | null;
  hard_first_alert_t: number | null;
  base_latency_s: number | null;
  hard_latency_s: number | null;
  base_max_lie_before_alert_m: number;
  hard_max_lie_before_alert_m: number;
  max_lie_m: number;
  max_lie_t: number;
};

export type ReplayFile = {
  scenario: string;
  mission: string;
  attack: string;
  start_t: number;
  intensity: number;
  tau: number;
  source_hz: number;
  notes: string;
  summary: ReplaySummary;
  series: ReplaySeries;
};

/** First exported sample at or after attack onset where |altitude lie| reaches 3.7 km and base has not alerted. */
export function packetFrame(replay: ReplayFile): { index: number; t: number; lieM: number; baseScore: number } {
  const s = replay.series;
  let fallback = 0;
  for (let i = 0; i < s.t.length; i++) {
    const t = s.t[i] ?? 0;
    if (t < replay.start_t) continue;
    fallback = i;
    if (s.base_alert[i]) break;
    const lie = Math.abs((s.alt_reported_m[i] ?? 0) - (s.alt_true_m[i] ?? 0));
    if (lie >= 3700) {
      return { index: i, t, lieM: lie, baseScore: s.base_score[i] ?? 0 };
    }
  }
  const lie = Math.abs((s.alt_reported_m[fallback] ?? 0) - (s.alt_true_m[fallback] ?? 0));
  return { index: fallback, t: s.t[fallback] ?? 0, lieM: lie, baseScore: s.base_score[fallback] ?? 0 };
}

export function nearestIndex(times: number[], t: number): number {
  if (times.length === 0) return 0;
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((times[mid] ?? 0) < t) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0) {
    const prev = times[lo - 1] ?? 0;
    const here = times[lo] ?? 0;
    if (Math.abs(prev - t) <= Math.abs(here - t)) return lo - 1;
  }
  return lo;
}

export function signedLieM(series: ReplaySeries, i: number): number {
  return (series.alt_reported_m[i] ?? 0) - (series.alt_true_m[i] ?? 0);
}
