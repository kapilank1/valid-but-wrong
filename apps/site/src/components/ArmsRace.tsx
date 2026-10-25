import { site } from "@/lib/metrics";
import { Section } from "./Section";

export function ArmsRace() {
  const max = Math.max(...site.arms.rows.map((r) => r.latencyRaw));
  return (
    <Section
      id="arms"
      index="05"
      kicker="Arms race"
      title="Each new attacker hid longer. Each new defender caught both."
      lede={`PPO round 1 walks ${site.attacks.find((a) => a.key === "ppo")?.baseLie} km past the base detector. Hardened r1 cuts that to ${site.arms.rows[1]?.latency} s. Retrained against r1, PPO round 2 survives it ${site.arms.survival} longer (${site.arms.r2h1Latency} s versus ${site.arms.r1h1Latency} s) with a smaller lie. Hardened r2, trained on that output and now shipped, catches both.`}
      source="results/arms_race.json"
    >
      <div className="table-wrap">
        <table>
          <caption>Six pairings · bar length is mean latency · every row is 0/18 clean false alerts</caption>
          <thead>
            <tr>
              <th>Attacker</th>
              <th>Defender</th>
              <th>Detected</th>
              <th>Latency</th>
              <th>Lie before alert</th>
            </tr>
          </thead>
          <tbody>
            {site.arms.rows.map((row) => (
              <tr key={`${row.attacker}-${row.defender}`} className={row.tone === "r2" ? "hot" : undefined}>
                <td>{row.attacker}</td>
                <td>{row.defender}</td>
                <td className="num">{row.detected}</td>
                <td className="bar-cell">
                  <div className="track" aria-hidden="true">
                    <span className={`tone-${row.tone}`} style={{ width: `${(row.latencyRaw / max) * 100}%` }} />
                  </div>
                  <span className="num">{row.latency} s</span>
                </td>
                <td className="num">{row.lie} km</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note" style={{ marginTop: 16 }}>
        The first reward charged the detector&apos;s score on every step, so the best policy was to never lie, or to get
        caught immediately. Charging only for score above a margin, and making an alert much more expensive than a
        slow lie, is what produced an attacker that actually lies. A policy that was also allowed to nudge downrange
        was caught in seconds by the tightest rule, so the shipped agent lies about altitude and the velocities that
        go with it.
      </p>
    </Section>
  );
}
