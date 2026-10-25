/** Display rounding for numbers that come from results JSON.
 *
 * Latency: round to 0.1 s, then to the nearest second once that tenth is >= 20
 * (half up, so 40.5 → 41). This is how the README table turns 40.48 s into 41 s
 * and 189.75 s into 190 s.
 * Distance: >= 10 km to 0.1 km; >= 2 km to 0.1 km; below 2 km to 0.01 km,
 * collapsing a trailing zero (1.20 → 1.2). Hero callouts use 0.1 km always.
 */

export function fmtLatency(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  const tenth = Number(seconds.toFixed(1));
  if (tenth >= 20) return String(Math.round(tenth));
  return tenth.toFixed(1);
}

export function fmtKm(meters: number | null | undefined): string {
  if (meters == null || !Number.isFinite(meters)) return "—";
  const km = meters / 1000;
  if (km >= 2) return km.toFixed(1);
  const hundredths = km.toFixed(2);
  return hundredths.endsWith("0") ? km.toFixed(1) : hundredths;
}

/** 0.1 km, used for the SES-9 hero pair (23.8 km, 0.6 km). */
export function fmtHeroKm(meters: number): string {
  return (meters / 1000).toFixed(1);
}

export function fmtMs(ms: number, digits = 1): string {
  return ms.toFixed(digits);
}

export function fmtPct(fraction: number, digits = 1): string {
  return `${(fraction * 100).toFixed(digits)}%`;
}

/** Speedup. >= 10 rounds to an integer (34.91 → 35); otherwise one decimal. */
export function fmtTimes(numerator: number, denominator: number): string {
  const x = numerator / denominator;
  return x >= 10 ? `${Math.round(x)}×` : `${x.toFixed(1)}×`;
}

/** Half to even, so 32550.5 frames/s displays as 32,550. */
export function fmtFps(n: number): string {
  const flo = Math.floor(n);
  const frac = n - flo;
  let v = flo;
  if (frac > 0.5) v = flo + 1;
  else if (Math.abs(frac - 0.5) < 1e-9 && flo % 2 === 1) v = flo + 1;
  return v.toLocaleString("en-US");
}

export function fmtUs(n: number): string {
  const one = Number(n.toFixed(1));
  return Number.isInteger(one) ? String(one) : one.toFixed(1);
}

export function fmtHours(h: number): string {
  return h.toFixed(2);
}

export function fmtDetected(rate: number, runs: number): string {
  return `${Math.round(rate * runs)}/${runs}`;
}

export function fmtFixed(n: number, digits: number): string {
  return n.toFixed(digits);
}

export function launchName(scenario: string): string {
  return scenario.replace(/^falcon9:/, "").toUpperCase();
}

export function fmtInt(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}
