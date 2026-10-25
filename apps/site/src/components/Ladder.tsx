import { site } from "@/lib/metrics";
import { Section } from "./Section";

export function Ladder() {
  return (
    <Section
      id="ladder"
      index="04"
      kicker="Attack ladder"
      title="From a dumb offset to an attacker that learned the detector."
      lede="Six held-out launches. Each attack starts at 35% of the flight, above the atmosphere, and runs to the end. Latency is the mean time to the first alert. The lie is the mean of each run's largest altitude error before that alert."
      source="results/detector_eval_r2.json"
    >
      <div className="ladder">
        {site.attacks.map((row, i) => (
          <article key={row.key}>
            <span className="num idx">0{i + 1}</span>
            <div>
              <h3>{row.label}</h3>
              <p>{row.story}</p>
              {row.footnote ? <p style={{ marginTop: 8 }}>{row.footnote}</p> : null}
            </div>
            <div className="pair num">
              <div>
                <span className="label">Base</span>
                <span>
                  {row.baseDetected} · {row.baseLatency} s · {row.baseLie} km
                </span>
              </div>
              <div>
                <span className="label">Hardened</span>
                <span>
                  {row.hardDetected} · {row.hardLatency} s · {row.hardLie} km
                </span>
              </div>
            </div>
          </article>
        ))}
      </div>
    </Section>
  );
}
