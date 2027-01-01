import { site } from "@/lib/metrics";
import { Section } from "./Section";

const p = site.physics;

export function Layers() {
  return (
    <Section
      id="layers"
      index="03"
      kicker="Detection"
      title="Four checks. Only one of them is about the bits."
      lede="L0 asks whether the frame arrived intact. L1 asks whether the motion is physically possible. L2 asks whether it matches how this vehicle flies. L3 asks whether it looks like what attackers produce."
      source="vbw/link/codec.py · vbw/detector/physics.py · l2.py · l3.py · alerting.py"
    >
      <div className="cards">
        <article className="card">
          <p className="label tag">L0 · link</p>
          <h3>Sync, CRC, sequence, time</h3>
          <p>
            CRC-16/CCITT-FALSE over the frame, a monotonic sequence, a mission clock that only moves forward.
            Every forged frame is built to pass. That is the point of the project, not a bug in the monitor.
          </p>
        </article>
        <article className="card">
          <p className="label tag">L1 · physics</p>
          <h3>{p.rules} windowed rules</h3>
          <p>
            Vertical velocity has to match the change in altitude. Over 10 seconds the webcast&apos;s own glitches
            reach {p.vz10} m/s, so the threshold sits at {p.thr10} m/s. Over 60 seconds those glitches cancel:
            the clean maximum is {p.vz60} m/s and the threshold is {p.thr60} m/s. Dynamic pressure has to match
            altitude through a fitted atmosphere, which pins altitude lies inside the atmosphere. The trajectory
            also has to stay in the corridor every training launch has flown.
          </p>
        </article>
        <article className="card">
          <p className="label tag">L2 · learned dynamics</p>
          <h3>GRU, last {p.l2s} seconds</h3>
          <p>
            A GRU predicts the next frame from the last {p.l2s} s ({p.rate} Hz). Robust z-scores of the prediction
            error catch steps immediately and slow drifts through an EWMA. The live path runs the ONNX model on
            CPU, in about {site.clean.baseMs} ms per frame.
          </p>
        </article>
        <article className="card">
          <p className="label tag">L3 · discriminator</p>
          <h3>Trained on attacker output</h3>
          <p>
            A 1D-CNN over the last {p.l3s} s of L1 and L2 features ({p.l3feats} of them). The corridor feature is
            left out, so &quot;near the edge of the training envelope&quot; is not treated as forgery. It keeps its own
            alert: over its logit threshold of {p.logit} on {p.l3k} of {p.l3n} frames. The shipped model is hardened r2.
          </p>
        </article>
      </div>
      <article className="card" style={{ marginTop: 12 }}>
        <p className="label">Alerting</p>
        <h3>Calibrated so clean flights stay quiet</h3>
        <p>
          L1 and L2 combine with a noisy-OR. An alert needs that score above τ = {p.tau} on {p.alertK} of {p.alertN} frames.
          τ is the worst clean training-or-validation peak, {p.peak} on {p.peakScenario}, lifted to two decimals.
          L3 does not enter the noisy-OR. On some clean webcast stretches L1 and L2 already sit just under τ, so
          folding L3 in would have cried wolf. No clean held-out flight alerts: {site.hero.falseAlerts} for the base
          detector and {site.hero.falseAlertsHard} for hardened, {site.hero.hours} flight-hours.
        </p>
      </article>
    </Section>
  );
}
