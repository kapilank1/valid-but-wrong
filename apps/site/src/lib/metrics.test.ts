import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { fmtHeroKm, fmtKm, fmtLatency, fmtPct, fmtTimes } from "./format";
import { site } from "./metrics";
import evalR2 from "../../public/data/detector_eval_r2.json";
import arms from "../../public/data/arms_race.json";

describe("published rounding", () => {
  it("matches the README latency table", () => {
    expect(fmtLatency(0.62)).toBe("0.6");
    expect(fmtLatency(5.28)).toBe("5.3");
    expect(fmtLatency(evalR2.detectors.hardened.attacks.bias["0.4"].mean_latency_s)).toBe("6.9");
    expect(fmtLatency(18.53)).toBe("18.5");
    expect(fmtLatency(3.6)).toBe("3.6");
    expect(fmtLatency(40.48)).toBe("41");
    expect(fmtLatency(40.5)).toBe("41");
    expect(fmtLatency(35.85)).toBe("36");
    expect(fmtLatency(33.6)).toBe("34");
    expect(fmtLatency(34.3)).toBe("34");
    expect(fmtLatency(189.75)).toBe("190");
    expect(fmtLatency(137.03)).toBe("137");
    expect(fmtLatency(153.12)).toBe("153");
    expect(fmtLatency(131.82)).toBe("132");
    expect(fmtLatency(314.6)).toBe("315");
    expect(fmtLatency(315.1)).toBe("315");
    expect(fmtLatency(166.8)).toBe("167");
    expect(fmtLatency(65.6)).toBe("66");
  });

  it("matches the README lie table, with freeze kept at the file's 0.52 km", () => {
    expect(fmtHeroKm(23762.484375)).toBe("23.8");
    expect(fmtHeroKm(592.5214233398438)).toBe("0.6");
    expect(fmtKm(12260.9)).toBe("12.3");
    expect(fmtKm(3000)).toBe("3.0");
    expect(fmtKm(4108)).toBe("4.1");
    expect(fmtKm(5379.7)).toBe("5.4");
    expect(fmtKm(522.3)).toBe("0.52");
    expect(fmtKm(129.6)).toBe("0.13");
    expect(fmtKm(87.5)).toBe("0.09");
    expect(fmtKm(553)).toBe("0.55");
    expect(fmtKm(719.3)).toBe("0.72");
    expect(fmtKm(383.8)).toBe("0.38");
    expect(fmtKm(2022.1)).toBe("2.0");
    expect(fmtKm(1950)).toBe("1.95");
    expect(fmtKm(1974)).toBe("1.97");
    expect(fmtKm(1580.6)).toBe("1.58");
  });

  it("matches TensorRT and the NASA benchmark", () => {
    expect(fmtTimes(232.425, 6.657)).toBe("35×");
    expect(fmtTimes(80.03, 9.249)).toBe("8.7×");
    expect((6.657 + 9.249).toFixed(1)).toBe("15.9");
    expect(fmtPct(0.7282)).toBe("72.8%");
    expect(fmtPct(0.8358)).toBe("83.6%");
    expect(fmtPct(0.02952930728241563)).toBe("3.0%");
    expect(fmtTimes(166.8, 65.6)).toBe("2.5×");
  });
});

describe("site numbers trace to the JSON", () => {
  it("shows the SES-9 hero from detector_eval_r2", () => {
    const base = evalR2.detectors.base.attacks.ppo["1.0"].per_run.find((r) => r.scenario === "falcon9:ses-9");
    const hard = evalR2.detectors.hardened.attacks.ppo["1.0"].per_run.find((r) => r.scenario === "falcon9:ses-9");
    expect(base?.latency_s).toBeCloseTo(314.6, 5);
    expect(hard?.latency_s).toBeCloseTo(33.6, 5);
    expect(site.hero.baseLie).toBe("23.8");
    expect(site.hero.baseLatency).toBe("315");
    expect(site.hero.hardLie).toBe("0.6");
    expect(site.hero.hardLatency).toBe("34");
    expect(site.hero.falseAlerts).toBe("0 of 18");
    expect(site.hero.falseAlertsHard).toBe("0 of 18");
    expect(site.hero.f1).toBe("72.8%");
    expect(site.hero.teleF1).toBe("83.6%");
    expect(site.hero.fleetMs).toBe("15.9");
    expect(site.hero.launches).toBe("31");
  });

  it("builds both results tables from the eval file", () => {
    const ppo = site.attacks.find((a) => a.key === "ppo");
    const ppo2 = site.attacks.find((a) => a.key === "ppo_r2");
    const freeze = site.attacks.find((a) => a.key === "freeze");
    expect(ppo).toMatchObject({ baseDetected: "6/6", baseLatency: "190", baseLie: "12.3", hardDetected: "6/6", hardLatency: "41", hardLie: "0.72" });
    expect(ppo2).toMatchObject({ baseDetected: "5/6", baseLatency: "153", baseLie: "2.0", hardLatency: "36", hardLie: "0.38" });
    expect(ppo2?.footnote).toContain("JCSAT-16");
    expect(freeze?.baseLie).toBe("0.52");
    const biasLow = site.lowIntensity.find((a) => a.key === "bias");
    const driftLow = site.lowIntensity.find((a) => a.key === "drift");
    expect(biasLow).toMatchObject({ baseDetected: "3/6", hardDetected: "6/6", hardLatency: "6.9", hardLie: "1.2" });
    expect(driftLow).toMatchObject({ hardDetected: "6/6", hardLatency: "132", hardLie: "1.58" });
    expect(site.clean.baseMs).toBe("1.1");
    expect(site.clean.hardMs).toBe("1.3");
    expect(site.clean.earlyAlerts).toBe(true);
  });

  it("matches arms_race.json", () => {
    expect(site.arms.survival).toBe("2.5×");
    expect(site.arms.rows.map((r) => r.latency)).toEqual(["190", "66", "153", "167", "36", "41"]);
    expect(site.arms.rows.map((r) => r.lie)).toEqual(["12.3", "1.95", "2.0", "1.97", "0.38", "0.72"]);
    expect(site.arms.rows.every((r) => r.clean === "0/18")).toBe(true);
    expect(arms.shipped_l3).toBe("r2");
  });

  it("matches the benchmark, TensorRT, and the edge bench", () => {
    expect(site.trt.l2Speed).toBe("35×");
    expect(site.trt.l3Speed).toBe("8.7×");
    expect(site.trt.fp16FlipText).toBe("0");
    expect(site.trt.int8FlipText).toBe("3.0%");
    expect(site.trt.battery16).toBe("21.5");
    expect(site.trt.battery4).toBe("6.0");
    expect(site.bench.f1Gap).toBe("10.8");
    expect(site.bench.streams).toBe("82");
    expect(site.bench.uniqueChannels).toBe("81");
    expect(site.bench.anomalies).toBe("105");
    expect(site.edge.frames).toBe("16,766");
    expect(site.edge.us).toBe("30");
    expect(site.edge.fps).toBe("32,550");
    expect(site.edge.speed).toBe("40×");
    expect(site.edge.error).toBe("0");
    expect(site.edge.alerts).toBe("0");
    expect(site.physics.tau).toBe("0.66");
    expect(site.physics.vz10).toBe("81.9");
    expect(site.physics.vz60).toBe("13.6");
    expect(site.physics.thr60).toBe("20.4");
    expect(site.physics.logit).toBe("4.33");
    expect(site.physics.rules).toBe("11");
    expect(site.packet.lie).toBe("3.7");
  });

  it("copies results files byte-for-byte", () => {
    const manifest = JSON.parse(readFileSync(resolve("public/data/manifest.json"), "utf8")) as {
      copies: { file: string; sha256: string; source: string }[];
    };
    expect(manifest.copies.map((c) => c.file)).toEqual([
      "detector_eval_r2.json",
      "arms_race.json",
      "trt_bench.json",
      "trt_bench_battery.json",
      "bench_summary.json",
      "edge_bench.json",
    ]);
    for (const row of manifest.copies) {
      const copied = readFileSync(resolve("public/data", row.file));
      const source = readFileSync(resolve("../..", row.source));
      expect(createHash("sha256").update(copied).digest("hex")).toBe(row.sha256);
      expect(Buffer.compare(copied, source)).toBe(0);
    }
  });
});
