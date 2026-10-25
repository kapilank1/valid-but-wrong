import { site } from "@/lib/metrics";

const GITHUB = "https://github.com/kapilank1/valid-but-wrong";

export function Hero() {
  const h = site.hero;
  return (
    <div className="hero" id="top">
      <div className="wrap">
        <div className="hero-grid">
          <div>
            <p className="label kicker">Cal Hacks 13.0 · Valid-But-Wrong</p>
            <h1>A CRC tells you the bits arrived intact. It doesn&apos;t tell you they&apos;re true.</h1>
            <p className="lede">
              Valid-But-Wrong catches telemetry that passes every integrity check but describes physically impossible
              motion, and fights an AI attacker trained to fool it.
            </p>
            <div className="actions">
              <a className="btn btn-primary" href={GITHUB}>
                GitHub
              </a>
              <a className="btn" href="#replay">
                Scrub the SES-9 flight
              </a>
              <span className="btn btn-ghost">Devpost — link pending</span>
              <span className="btn btn-ghost">Demo video — link pending</span>
            </div>
            <div className="key" aria-label="Color key">
              <span className="label"><i style={{ background: "var(--color-truth)" }} /> Truth</span>
              <span className="label"><i style={{ background: "var(--color-reported)" }} /> Reported</span>
              <span className="label"><i style={{ background: "var(--color-ok)" }} /> Link valid</span>
              <span className="label"><i style={{ background: "var(--color-alert)" }} /> Alert</span>
            </div>
          </div>
          <div className="hero-panel" aria-label="SES-9 held-out result">
            <header>
              <span className="label">SES-9 · held out · PPO</span>
              <span className="label">same attack</span>
            </header>
            <div className="compare">
              <article>
                <span className="label">Base detector</span>
                <span className="num big reported">{h.baseLie} km</span>
                <span className="sub num">undetected for {h.baseLatency} s</span>
              </article>
              <article>
                <span className="label">Hardened r2</span>
                <span className="num big truth">{h.hardLie} km</span>
                <span className="sub num">caught at {h.hardLatency} s</span>
              </article>
            </div>
          </div>
        </div>
        <div className="stat-strip">
          <div className="stat">
            <span className="label">Clean false alerts</span>
            <strong className="num ok">{h.falseAlerts}</strong>
            <p>Both detectors, {h.hours} flight-hours. The test half is also {site.clean.testFalse}.</p>
          </div>
          <div className="stat">
            <span className="label">Held-out PPO</span>
            <strong className="num">{site.ppoCaught}</strong>
            <p>Hardened catches round 1 in {site.attacks.find((a) => a.key === "ppo")?.hardLatency} s, mean lie {site.attacks.find((a) => a.key === "ppo")?.hardLie} km.</p>
          </div>
          <div className="stat">
            <span className="label">Real flights</span>
            <strong className="num">{h.launches}</strong>
            <p>Falcon 9 webcast launches at {site.physics.rate} Hz, plus NASA SMAP/MSL.</p>
          </div>
          <div className="stat">
            <span className="label">NASA benchmark</span>
            <strong className="num">{h.f1}</strong>
            <p>Event-level F1. Telemanom is {h.teleF1}. We are below it.</p>
          </div>
        </div>
      </div>
    </div>
  );
}
