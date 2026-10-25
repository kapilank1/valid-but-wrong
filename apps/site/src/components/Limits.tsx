import { site } from "@/lib/metrics";
import { Section } from "./Section";

export function Limits() {
  const drift = site.lowIntensity.find((r) => r.key === "drift");
  const bias = site.lowIntensity.find((r) => r.key === "bias");
  return (
    <Section
      id="limits"
      index="11"
      kicker="Limits"
      title="What this does not show."
      lede="The interesting claims are next to the places they fail. These are the ones we will not sand off."
    >
      <div className="cards">
        <article className="card">
          <h3>Below Telemanom</h3>
          <p>
            Combined event-level F1 is {site.hero.f1} against Telemanom&apos;s {site.hero.teleF1}, a gap of {site.bench.f1Gap} points,
            mostly recall on MSL. The benchmark is evidence the learned layer works. It is not a claim of state of the art.
          </p>
        </article>
        <article className="card">
          <h3>Slow drift above the atmosphere</h3>
          <p>
            At 40% intensity, base catches bias and drift on {bias?.baseDetected} and {drift?.baseDetected} launches
            (mean {bias?.baseLatency} s and {drift?.baseLatency} s). Hardened catches both on {bias?.hardDetected}: bias in{" "}
            {bias?.hardLatency} s, drift only after {drift?.hardLatency} s with a {drift?.hardLie} km lie. A slow altitude
            walk-off under about 20 m/s, above the atmosphere, stays inside the webcast data&apos;s own inconsistency.
          </p>
        </article>
        <article className="card">
          <h3>Webcast, not a bus dump</h3>
          <p>
            Falcon 9 numbers are read off the broadcast overlay. They are real and only loosely self-consistent, which is
            why every physics rule is windowed and why τ is {site.physics.tau} rather than something tight.
          </p>
        </article>
        <article className="card">
          <h3>No live ArduPilot</h3>
          <p>
            The quadcopter path runs on our simulator. The MAVLink SITL bridge exists and has never been flown against real
            ArduPilot. The C++ monitor&apos;s live UDP path is also unmeasured: {site.edge.notMeasured}.
          </p>
        </article>
        <article className="card">
          <h3>Two rounds, not an unseen attacker</h3>
          <p>
            Hardened r2 was trained on PPO round 2&apos;s output. The numbers against that attacker are on held-out launches,
            not against an attacker the discriminator has never seen. A third round could find a new gap.
          </p>
        </article>
        <article className="card">
          <h3>Not in the live path</h3>
          <p>
            TensorRT scores the learned layers only, many vehicles at once. There is no Kubernetes cluster and no Vultr
            deployment. Docker compose is in the repo and was not what the verified demo ran on.
          </p>
        </article>
      </div>
    </Section>
  );
}
