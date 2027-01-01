import type { AttackRow } from "@/lib/metrics";
import { site } from "@/lib/metrics";
import { Section } from "./Section";

function Table({ caption, rows }: { caption: string; rows: AttackRow[] }) {
  return (
    <div className="table-wrap">
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th>Attack</th>
            <th>Base detected</th>
            <th>Base latency</th>
            <th>Base lie</th>
            <th>Hardened detected</th>
            <th>Hardened latency</th>
            <th>Hardened lie</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label} className={row.key.startsWith("ppo") ? "hot" : undefined}>
              <td>{row.label.replace(" @ 0.4", "")}</td>
              <td className="num">{row.baseDetected}</td>
              <td className="num">{row.baseLatency} s</td>
              <td className="num">{row.baseLie} km</td>
              <td className="num">{row.hardDetected}</td>
              <td className="num">{row.hardLatency} s</td>
              <td className="num">{row.hardLie} km</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Results() {
  const notes = [...site.attacks, ...site.lowIntensity].map((r) => r.footnote).filter((n): n is string => Boolean(n));
  return (
    <Section
      id="results"
      index="07"
      kicker="Results"
      title="Held-out launches. Zero false alerts. The cost of a frame."
      source="results/detector_eval_r2.json"
    >
      <Table caption="Full intensity · 6 held-out launches · onset at 35% of the flight" rows={site.attacks} />
      <Table caption="Intensity 0.4 · same launches and onset · PPO ignores intensity, so it is not repeated" rows={site.lowIntensity} />
      <div className="cards">
        <article className="card">
          <p className="label">False alerts</p>
          <h3>{site.hero.falseAlerts}</h3>
          <p>
            Clean held-out flights, {site.clean.launches} launches × 3 noise seeds, {site.hero.hours} flight-hours,
            {" "}{site.clean.frames} frames. The same for both detectors. The test half, which no threshold was fit on,
            is {site.clean.testFalse} over {site.clean.testHours} h ({site.clean.testFrames} frames).
            {site.clean.earlyAlerts ? " No attacked run alerted before its attack began." : ""}
          </p>
        </article>
        <article className="card">
          <p className="label">Cost</p>
          <h3 className="num">{site.clean.baseMs} ms · {site.clean.hardMs} ms</h3>
          <p>
            Base and hardened, per frame, on one CPU core. A frame at {site.physics.rate} Hz is {site.clean.framePeriod} ms,
            so the detector is a small fraction of the period. The C++ edge monitor, measured separately, is in the engineering section.
          </p>
        </article>
      </div>
      {notes.length ? (
        <ul className="note" style={{ marginTop: 16 }}>
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      ) : null}
      <p className="source">
        Display rounding: latency to 0.1 s, then to the nearest second from that tenth once it is at least 20
        (40.5 rounds to 41). Lies of 2 km or more to 0.1 km;         smaller lies to 0.01 km. Freeze is 0.52 km here;
        the README prints 0.5 km. Unrounded values stay in the JSON files named under each section.
      </p>
    </Section>
  );
}
