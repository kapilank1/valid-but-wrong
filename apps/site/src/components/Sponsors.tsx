import { site } from "@/lib/metrics";
import { Section } from "./Section";

const g = site.integrations;

export function Sponsors() {
  return (
    <Section
      id="sponsors"
      index="10"
      kicker="What actually ran"
      title="Sponsor tech, only where it is true."
      source="docs/INTEGRATIONS.md"
    >
      <div className="cards">
        <article className="card">
          <p className="label tag">Tiger Data · live</p>
          <h3>TimescaleDB {g.timescale}</h3>
          <p>
            Hypertables for frames and verdicts, a <span className="mono">verdicts_1s</span> continuous aggregate,
            refresh and compression policies. A live demo run wrote {g.tigerRows} rows in {g.tigerBatches} batches
            with {g.tigerErrors} errors. Run history, a {g.buckets}-bucket timeline, and analytics were served from Tiger Cloud.
          </p>
        </article>
        <article className="card">
          <p className="label tag">Cartesia · live</p>
          <h3>{g.cartesiaModel}</h3>
          <p>
            The console speaks each alert in a mission-control line. The {g.cartesiaAlerts} alerts of a live demo were
            spoken through Cartesia. The words follow the verdict. An example of the shape, not a measured confidence:
            &quot;Flight, Guidance. Altitude disagrees with vertical velocity. Possible spoofed telemetry. Confidence 94 percent.&quot;
          </p>
        </article>
        <article className="card">
          <p className="label tag">Cursor</p>
          <h3>Built in Cursor</h3>
          <p>
            The SpaceXSI track requires the project to be built in Cursor. This site and the detector work were done there,
            including with Grok. There is no testimonial and no invented user.
          </p>
        </article>
        <article className="card">
          <p className="label tag">NVIDIA · benchmark</p>
          <h3>TensorRT {site.trt.trtVersion}</h3>
          <p>
            FP16 and INT8 engines on {site.trt.gpuName}. {site.hero.fleetStreams} streams in {site.trt.fleetMs} ms, {site.trt.fp16FlipText} decisions
            changed at FP16. The live demo stays on CPU.
          </p>
        </article>
      </div>
    </Section>
  );
}
