"use client";

import { useEffect, useRef, useState } from "react";
import { fmtKm } from "@/lib/format";
import { biasReplay, ppoReplay, site } from "@/lib/metrics";
import { nearestIndex, signedLieM, type ReplayFile } from "@/lib/replay";
import { Section } from "./Section";

type Marker = { t: number; label: string; color: string };

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const apply = () => setWidth(Math.max(280, Math.floor(el.clientWidth - 16)));
    apply();
    const observer = new ResizeObserver(apply);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

function TimeChart({
  times,
  yMin,
  yMax,
  yTick,
  height,
  lines,
  band,
  markers,
  cursor,
  onScrub,
  label,
}: {
  times: number[];
  yMin: number;
  yMax: number;
  yTick: (y: number) => string;
  height: number;
  lines: { color: string; values: number[]; width?: number; dash?: string }[];
  band?: { a: number[]; b: number[]; fill: string } | null;
  markers: Marker[];
  cursor: number;
  onScrub: (t: number) => void;
  label: string;
}) {
  const pad = { l: 46, r: 18, t: 44, b: 26 };
  const [ref, width] = useWidth();
  const plotW = Math.max(10, width - pad.l - pad.r);
  const plotH = height - pad.t - pad.b;
  const t0 = times[0] ?? 0;
  const t1 = times[times.length - 1] ?? 1;
  const spanT = t1 - t0 || 1;
  const spanY = yMax - yMin || 1;
  const xOf = (t: number) => pad.l + ((t - t0) / spanT) * plotW;
  const yOf = (y: number) => pad.t + (1 - (y - yMin) / spanY) * plotH;

  function scrub(clientX: number, bounds: DOMRect) {
    const x = clientX - bounds.left;
    const t = t0 + ((x - pad.l) / plotW) * spanT;
    onScrub(Math.min(t1, Math.max(t0, t)));
  }

  const yTicks = [0, 1, 2, 3].map((i) => yMin + (spanY * i) / 3);
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => t0 + spanT * f);

  let bandD = "";
  if (band) {
    band.b.forEach((y, i) => {
      const cmd = i === 0 ? "M" : "L";
      bandD += `${cmd}${xOf(times[i] ?? 0).toFixed(1)},${yOf(y).toFixed(1)}`;
    });
    for (let i = band.a.length - 1; i >= 0; i--) {
      bandD += `L${xOf(times[i] ?? 0).toFixed(1)},${yOf(band.a[i] ?? 0).toFixed(1)}`;
    }
    bandD += "Z";
  }

  return (
    <div className="chart" ref={ref}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={label}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          scrub(e.clientX, e.currentTarget.getBoundingClientRect());
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            scrub(e.clientX, e.currentTarget.getBoundingClientRect());
          }
        }}
      >
        {yTicks.map((y) => (
          <g key={y}>
            <line x1={pad.l} x2={width - pad.r} y1={yOf(y)} y2={yOf(y)} stroke="#1a2129" />
            <text x={pad.l - 6} y={yOf(y) + 3} textAnchor="end" fill="#9aa7b4" fontSize="11" fontFamily="ui-monospace, Consolas, monospace">
              {yTick(y)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={xOf(t)} y={height - 8} textAnchor="middle" fill="#7e8d9c" fontSize="11" fontFamily="ui-monospace, Consolas, monospace">
            {Math.round(t)}
          </text>
        ))}
        {band ? <path d={bandD} fill={band.fill} /> : null}
        {lines.map((line) => (
          <polyline
            key={line.color + (line.dash ?? "")}
            fill="none"
            stroke={line.color}
            strokeWidth={line.width ?? 1.75}
            strokeDasharray={line.dash}
            points={line.values.map((y, i) => `${xOf(times[i] ?? 0).toFixed(1)},${yOf(y).toFixed(1)}`).join(" ")}
          />
        ))}
        {markers.map((m, i) => (
          <g key={m.label}>
            <line x1={xOf(m.t)} x2={xOf(m.t)} y1={pad.t} y2={pad.t + plotH} stroke={m.color} strokeDasharray="3 3" />
            <text x={Math.min(xOf(m.t) + 4, width - pad.r - 4)} y={12 + i * 12} fill={m.color} fontSize="10" fontFamily="ui-monospace, Consolas, monospace">
              {m.label}
            </text>
          </g>
        ))}
        <line x1={xOf(cursor)} x2={xOf(cursor)} y1={pad.t} y2={pad.t + plotH} stroke="#e7eef5" strokeWidth="1" />
      </svg>
    </div>
  );
}

function openIndex(file: ReplayFile): number {
  return nearestIndex(file.series.t, file.summary.hard_first_alert_t ?? file.start_t);
}

export function Replay() {
  const [which, setWhich] = useState<"ppo" | "bias">("ppo");
  const file = which === "ppo" ? ppoReplay : biasReplay;
  const [index, setIndex] = useState(() => openIndex(ppoReplay));
  const [playing, setPlaying] = useState(false);
  const series = file.series;

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setIndex((i) => {
        if (i >= series.t.length - 1) {
          setPlaying(false);
          return i;
        }
        return Math.min(series.t.length - 1, i + 2);
      });
    }, 30);
    return () => window.clearInterval(id);
  }, [playing, series.t.length]);

  function choose(next: "ppo" | "bias") {
    const target = next === "ppo" ? ppoReplay : biasReplay;
    setWhich(next);
    setPlaying(false);
    setIndex(openIndex(target));
  }

  function go(t: number | null) {
    if (t == null) return;
    setPlaying(false);
    setIndex(nearestIndex(series.t, t));
  }

  const t = series.t[index] ?? 0;
  const truth = series.alt_true_m[index] ?? 0;
  const reported = series.alt_reported_m[index] ?? 0;
  const lie = reported - truth;
  const altMax = Math.max(...series.alt_true_m, ...series.alt_reported_m, 1);
  const lies = series.t.map((_, i) => signedLieM(series, i));
  const lieMax = Math.max(1, ...lies);
  const lieMin = Math.min(0, ...lies);
  const markers = markersFor(file);

  return (
    <Section
      id="replay"
      index="06"
      kicker="Replay"
      title="Scrub SES-9. The shaded gap is the lie."
      lede="Holdout launch, seed 0, the same frames the detector scores. PPO is armed at T+190 s. Bias, for contrast, is a 3 km step at T+60 s. This is one flight, not the six-launch mean."
      source="apps/site/public/data/ses9_ppo.json · ses9_bias.json"
    >
      <div className="tabs" role="tablist" aria-label="Which attack to replay">
        <button className="btn" type="button" role="tab" aria-selected={which === "ppo"} onClick={() => choose("ppo")}>
          PPO from T+190 s
        </button>
        <button className="btn" type="button" role="tab" aria-selected={which === "bias"} onClick={() => choose("bias")}>
          Bias from T+60 s
        </button>
      </div>
      <div className="readout" role="tabpanel">
        <div>
          <span className="label">Mission time</span>
          <strong className="num">T+{t.toFixed(1)} s</strong>
        </div>
        <div>
          <span className="label">Truth altitude</span>
          <strong className="num truth">{(truth / 1000).toFixed(1)} km</strong>
        </div>
        <div>
          <span className="label">Reported altitude</span>
          <strong className="num reported">{(reported / 1000).toFixed(1)} km</strong>
        </div>
        <div>
          <span className="label">The lie</span>
          <strong className="num" style={{ color: Math.abs(lie) > 500 ? "var(--color-alert)" : "var(--color-text)" }}>
            {fmtKm(Math.abs(lie))} km
          </strong>
        </div>
        <div>
          <span className="label">Base score {series.base_alert[index] ? "· alert" : ""}</span>
          <strong className="num">{(series.base_score[index] ?? 0).toFixed(2)}</strong>
        </div>
        <div>
          <span className="label">Hardened {series.hard_alert[index] ? "· alert" : ""}</span>
          <strong className="num truth">{(series.hard_score[index] ?? 0).toFixed(2)}</strong>
        </div>
        <div>
          <span className="label">L1 / L2 base</span>
          <strong className="num">{(series.base_l1[index] ?? 0).toFixed(2)} / {(series.base_l2[index] ?? 0).toFixed(2)}</strong>
        </div>
        <div>
          <span className="label">L3 probability</span>
          <strong className="num">{series.hard_l3_prob[index] == null ? "—" : series.hard_l3_prob[index]!.toFixed(2)}</strong>
        </div>
      </div>
      <div className="chart-head" style={{ marginTop: 16 }}>
        <span className="label">Altitude · cyan truth, amber reported, shaded lie</span>
      </div>
      <TimeChart
        times={series.t}
        yMin={0}
        yMax={altMax * 1.04}
        yTick={(y) => `${Math.round(y / 1000)}`}
        height={230}
        lines={[
          { color: "#3fd3e6", values: series.alt_true_m, width: 1.6 },
          { color: "#ffad1f", values: series.alt_reported_m, width: 1.6 },
        ]}
        band={{ a: series.alt_true_m, b: series.alt_reported_m, fill: "rgba(255, 173, 31, 0.28)" }}
        markers={markers}
        cursor={t}
        onScrub={(time) => {
          setPlaying(false);
          setIndex(nearestIndex(series.t, time));
        }}
        label="True and reported altitude versus mission time"
      />
      <div className="chart-head">
        <span className="label">The lie, zoomed · reported minus truth, km</span>
      </div>
      <TimeChart
        times={series.t}
        yMin={lieMin}
        yMax={lieMax * 1.08}
        yTick={(y) => (y / 1000).toFixed(y >= 2000 ? 0 : 1)}
        height={180}
        lines={[{ color: "#ffad1f", values: lies, width: 1.8 }]}
        band={{ a: lies.map(() => 0), b: lies, fill: "rgba(255, 75, 92, 0.18)" }}
        markers={markers}
        cursor={t}
        onScrub={(time) => {
          setPlaying(false);
          setIndex(nearestIndex(series.t, time));
        }}
        label="Altitude lie in kilometers versus mission time"
      />
      <div className="chart-head">
        <span className="label">Scores · gray base, cyan hardened, red threshold τ {site.replay.tau}</span>
      </div>
      <TimeChart
        times={series.t}
        yMin={0}
        yMax={1}
        yTick={(y) => y.toFixed(1)}
        height={190}
        lines={[
          { color: "#ff4b5c", values: series.t.map(() => file.tau), width: 1, dash: "4 4" },
          { color: "#c5d0da", values: series.base_score, width: 1.6 },
          { color: "#3fd3e6", values: series.hard_score, width: 1.8 },
        ]}
        markers={markers}
        cursor={t}
        onScrub={(time) => {
          setPlaying(false);
          setIndex(nearestIndex(series.t, time));
        }}
        label="Base and hardened detector scores versus mission time"
      />
      <div className="scrub">
        <button className="btn" type="button" onClick={() => setPlaying((p) => !p)} aria-pressed={playing}>
          {playing ? "Pause" : "Play"}
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(0, series.t.length - 1)}
          value={index}
          aria-label="Mission time"
          aria-valuemin={0}
          aria-valuemax={series.t.length - 1}
          aria-valuenow={index}
          aria-valuetext={`T plus ${t.toFixed(1)} seconds, lie ${fmtKm(Math.abs(lie))} kilometers`}
          onChange={(e) => {
            setPlaying(false);
            setIndex(Number(e.target.value));
          }}
        />
      </div>
      <div className="jumps">
        <button className="btn" type="button" onClick={() => go(file.start_t)}>Attack starts</button>
        <button className="btn" type="button" onClick={() => go(file.summary.hard_first_alert_t)}>Hardened alerts</button>
        <button className="btn" type="button" onClick={() => go(file.summary.base_first_alert_t)}>Base alerts</button>
      </div>
      <p className="note" style={{ marginTop: 14 }}>
        {which === "ppo" ? (
          <>
            This replay: base alerts at {site.replay.baseLat} s with a {site.replay.baseLie} km lie; hardened alerts at{" "}
            {site.replay.hardLat} s with a {site.replay.hardLie} km lie. Onset is T+190.0 s, the live demo&apos;s arm time.
            The six-launch eval starts each attack at 35% of that flight and records SES-9 base {site.hero.baseLatency} s / {site.hero.baseLie} km
            and hardened {site.hero.hardLatency} s / {site.hero.hardLie} km. Alert marks are the persisted decision, not the first sample over τ.
          </>
        ) : (
          <>
            Bias at intensity 1 is a {site.replay.biasLie} km altitude step at T+60 s, still in the atmosphere. Both detectors
            alert {site.replay.biasLat} s later. The six-launch table, with onset above the atmosphere, records {site.attacks.find((a) => a.key === "bias")?.baseLatency} s for the same step.
          </>
        )}
      </p>
      <p className="note">
        Downsampled from {file.source_hz.toFixed(0)} Hz to about 2 Hz. Alert edges are kept. Arrow keys move the slider.
        Drag a chart. {series.t.length.toLocaleString("en-US")} samples from {file.summary.frames_full.toLocaleString("en-US")} frames.
      </p>
    </Section>
  );
}

function markersFor(file: ReplayFile): Marker[] {
  const out: Marker[] = [{ t: file.start_t, label: "attack", color: "#ffad1f" }];
  if (file.summary.hard_first_alert_t != null) out.push({ t: file.summary.hard_first_alert_t, label: "hardened", color: "#ff4b5c" });
  if (file.summary.base_first_alert_t != null) out.push({ t: file.summary.base_first_alert_t, label: "base", color: "#ff8b96" });
  return out;
}
