import { site } from "@/lib/metrics";
import { Section } from "./Section";

export function Engineering() {
  const t = site.trt;
  const e = site.edge;
  const b = site.bench;
  return (
    <Section
      id="engineering"
      index="08"
      kicker="Engineering"
      title="A laptop GPU, a 30-microsecond core, and a benchmark we lose."
      source="results/trt_bench.json · results/edge_bench.json · results/bench_summary.json"
    >
      <h3 style={{ marginTop: 28 }}>TensorRT is a fleet benchmark, not the live path</h3>
      <p className="note">
        The demo scores one vehicle on ONNX Runtime, on CPU. {t.gpuName}, TensorRT {t.trtVersion}, plugged in.
        FP16 scores {site.hero.fleetStreams} streams of L2 and L3 together in {t.fleetMs} ms, inside a 20 ms frame at 50 Hz:
        {" "}{t.l2Speed} on L2 and {t.l3Speed} on L3 versus the CPU, with {t.fp16FlipText} detection decisions changed.
        INT8 ({t.int8Cal} calibration) is slower than FP16 on these small models and flips {t.int8FlipText} of L3 decisions.
        On battery the same FP16 pair takes {t.battery16} ms at 16,384 streams and {t.battery4} ms at 4,096.
        One stream at a time the GPU loses: L2 is {t.batch1.l2gpu} on FP16 versus {t.batch1.l2cpu} on CPU, and L3 is {t.batch1.l3gpu} versus {t.batch1.l3cpu}.
      </p>
      <div className="table-wrap">
        <table>
          <caption>p50 milliseconds, copy in and out included · AC power · shipped L3 r2</caption>
          <thead>
            <tr>
              <th>Streams</th>
              <th>Model</th>
              <th>CPU</th>
              <th>FP32</th>
              <th>FP16</th>
              <th>INT8</th>
            </tr>
          </thead>
          <tbody>
            {t.rows.map((row) => (
              <tr key={`${row.model}-${row.streams}`}>
                <td className="num">{row.streams}</td>
                <td>{row.model}</td>
                <td className="num">{row.cpu}</td>
                <td className="num">{row.fp32}</td>
                <td className="num">{row.fp16}</td>
                <td className="num">{row.int8}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3 style={{ marginTop: 36 }}>C++ edge monitor</h3>
      <p className="note">
        The base detector (L1 + L2, not L3) reimplemented in C++. Bit-exact with Python on {e.frames} frames:
        max absolute error {e.error}, alert-frame mismatches {e.alerts}. {e.us} µs per frame p50
        (L1 {e.l1} µs, L2 {e.l2} µs), {e.fps} frames/s on one core. The Python reference in that bench is {e.pythonMs} ms/frame,
        about {e.speed} slower. Not measured yet: {e.notMeasured}.
      </p>

      <h3 style={{ marginTop: 36 }}>NASA SMAP / MSL</h3>
      <p className="note">
        {b.streams} labeled streams, {b.uniqueChannels} unique channels, {b.anomalies} labeled anomalies.
        Event-level scoring, the Telemanom protocol ({b.paper}). Combined we are {b.f1Gap} F1 points below the paper.
        That shows the learned layer is a working anomaly detector. It is not a state-of-the-art claim.
      </p>
      <div className="table-wrap">
        <table>
          <caption>Event-level precision, recall, F1 · Telemanom F1 is derived from the paper&apos;s precision and recall</caption>
          <thead>
            <tr>
              <th>Set</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1</th>
              <th>TP / FP / FN</th>
            </tr>
          </thead>
          <tbody>
            {[...b.rows, ...b.tele].map((row) => (
              <tr key={row.name} className={row.name.startsWith("Telemanom, combined") ? "hot" : undefined}>
                <td>{row.name}</td>
                <td className="num">{row.precision}</td>
                <td className="num">{row.recall}</td>
                <td className="num">{row.f1}</td>
                <td className="num">{row.counts}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note" style={{ marginTop: 10 }}>
        <a href={b.url}>Hundman et al., KDD 2018</a>. We do not quote point-adjusted F1. It is in the JSON and it is optimistic.
      </p>

      <h3 style={{ marginTop: 36 }}>Tests and calibration</h3>
      <p className="note">
        {site.tests.python} Python tests collected in the default environment. The TensorRT module (FP32 and FP16) is
        skipped unless those packages and a GPU are present. {site.tests.console} console test cases. {site.tests.cpp} C++
        suites: frame, config, and detector parity. τ = {site.physics.tau} was set from clean training and validation
        flights only. The test half never moved a threshold.
      </p>
    </Section>
  );
}
