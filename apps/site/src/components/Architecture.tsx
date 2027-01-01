import { site } from "@/lib/metrics";

type Box = { x: number; y: number; w: number; h: number; title: string; sub: string; stroke: string };

function boxes(): Box[] {
  const p = site.physics;
  const b = site.bench;
  const row = 168;
  const w = 136;
  const h = 64;
  const gap = 14;
  const flow = [
    ["Codec", "sync · seq · CRC-16", "#3ad57f"],
    ["MITM", "rewrite · valid CRC", "#ffad1f"],
    ["L0", "checks pass", "#3ad57f"],
    ["L1", `${p.rules} physics rules`, "#3fd3e6"],
    ["L2", `GRU · ${p.l2s} s`, "#3fd3e6"],
    ["L3", "CNN · attacker output", "#3fd3e6"],
    ["Alert", `${p.alertK} of ${p.alertN} · voice`, "#ff4b5c"],
  ] as const;
  const flowBoxes: Box[] = flow.map(([title, sub, stroke], i) => ({
    x: 16 + i * (w + gap),
    y: row,
    w,
    h,
    title,
    sub,
    stroke,
  }));
  const sources: Box[] = [
    { x: 16, y: 24, w: 210, h: 64, title: "Falcon 9", sub: `${site.hero.launches} launches · ${p.rate} Hz`, stroke: "#3fd3e6" },
    { x: 242, y: 24, w: 230, h: 64, title: "NASA SMAP / MSL", sub: `${b.streams} streams · ${b.anomalies} anomalies`, stroke: "#3fd3e6" },
    { x: 488, y: 24, w: 230, h: 64, title: "Quad sim", sub: "SITL bridge not flown", stroke: "#7e8d9c" },
  ];
  const sinks: Box[] = [
    { x: 168, y: 320, w: 230, h: 64, title: "PPO red team", sub: "two rounds · drives MITM", stroke: "#ffad1f" },
    { x: 470, y: 320, w: 250, h: 64, title: "Mission console", sub: "Next.js · Cartesia voice", stroke: "#3fd3e6" },
    { x: 790, y: 320, w: 250, h: 64, title: "Tiger Data", sub: "Timescale hypertables", stroke: "#3fd3e6" },
  ];
  return [...sources, ...flowBoxes, ...sinks];
}

export function Architecture() {
  const all = boxes();
  const codec = all.find((b) => b.title === "Codec")!;
  const mitm = all.find((b) => b.title === "MITM")!;
  const l3 = all.find((b) => b.title === "L3")!;
  const alert = all.find((b) => b.title === "Alert")!;
  const ppo = all.find((b) => b.title === "PPO red team")!;
  const flow = all.filter((b) => ["Codec", "MITM", "L0", "L1", "L2", "L3", "Alert"].includes(b.title));
  return (
    <section className="section" id="architecture" aria-labelledby="architecture-title">
      <div className="wrap">
        <p className="label kicker">09 — Architecture</p>
        <h2 id="architecture-title">From a real launch to a spoken alert.</h2>
        <p className="lede">
          Sources are encoded, a man-in-the-middle may rewrite them and re-sign a valid CRC, and four layers judge the
          frame. PPO drives the attacker and, after training, the discriminator.
        </p>
        <div className="arch-scroll">
          <svg viewBox="0 0 1060 410" width="1060" height="410" role="img" aria-label="Data flow from Falcon 9, SMAP/MSL, and the quad sim through the codec, MITM, L0 to L3, alerting, the console, and Tiger Data. PPO drives the MITM and trains L3.">
            <defs>
              <marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
                <path d="M0,0 L7,3 L0,6" fill="#5c6b7a" />
              </marker>
            </defs>
            {all.slice(0, 3).map((b) => (
              <line key={b.title} x1={b.x + b.w / 2} y1={b.y + b.h} x2={codec.x + codec.w / 2} y2={codec.y} stroke="#2c3946" markerEnd="url(#arr)" />
            ))}
            {flow.slice(0, -1).map((b, i) => {
              const next = flow[i + 1]!;
              return <line key={b.title} x1={b.x + b.w} y1={b.y + b.h / 2} x2={next.x} y2={next.y + next.h / 2} stroke="#2c3946" markerEnd="url(#arr)" />;
            })}
            <line x1={alert.x + alert.w / 2} y1={alert.y + alert.h} x2={790 + 40} y2={320} stroke="#2c3946" markerEnd="url(#arr)" />
            <line x1={alert.x + 40} y1={alert.y + alert.h} x2={470 + 80} y2={320} stroke="#2c3946" markerEnd="url(#arr)" />
            <line x1={ppo.x + ppo.w / 2} y1={ppo.y} x2={mitm.x + mitm.w / 2} y2={mitm.y + mitm.h} stroke="#ffad1f" strokeDasharray="4 4" />
            <line x1={ppo.x + ppo.w} y1={ppo.y + 16} x2={l3.x + l3.w / 2} y2={l3.y + l3.h} stroke="#ffad1f" strokeDasharray="4 4" />
            {all.map((b) => (
              <g key={b.title}>
                <rect x={b.x} y={b.y} width={b.w} height={b.h} rx="4" fill="#090c10" stroke={b.stroke} />
                <text x={b.x + 12} y={b.y + 26} fill="#e7eef5" fontSize="14" fontFamily="ui-monospace, Consolas, monospace">
                  {b.title}
                </text>
                <text x={b.x + 12} y={b.y + 46} fill="#9aa7b4" fontSize="11" fontFamily="ui-monospace, Consolas, monospace">
                  {b.sub}
                </text>
              </g>
            ))}
          </svg>
        </div>
        <ul className="stack">
          <li><strong>Live path.</strong> Python 3.12, ONNX Runtime on CPU, FastAPI and a WebSocket.</li>
          <li><strong>Attacker.</strong> Scripted ladder plus Stable-Baselines3 PPO, two rounds.</li>
          <li><strong>Console.</strong> Next.js mission console. Cartesia speaks alerts when a key is set.</li>
          <li><strong>Store.</strong> Tiger Data / TimescaleDB hypertables and a one-second aggregate. Verified live.</li>
          <li><strong>GPU.</strong> TensorRT FP16/INT8 bench for L2 and L3 only. Not in the live demo.</li>
          <li><strong>Edge.</strong> C++ base detector, bit-exact on the golden frames. Live UDP not yet measured.</li>
        </ul>
        <p className="source">Diagram of the README &quot;How it works&quot; flow. No Kubernetes. Vultr was not deployed.</p>
      </div>
    </section>
  );
}
