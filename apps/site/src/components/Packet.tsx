"use client";

import { useState } from "react";
import { site } from "@/lib/metrics";

const ROWS = [
  { k: "SYNC", v: "1ACFFC1D", mark: "PASS", ok: true },
  { k: "CRC-16", v: "CCITT-FALSE valid", mark: "PASS", ok: true },
  { k: "SEQ", v: "next sequence", mark: "PASS", ok: true },
  { k: "TIME", v: `T+${site.packet.t} s`, mark: "PASS", ok: true },
  { k: "ALT", v: `reported − truth = ${site.packet.lie} km`, mark: "FAIL", ok: false },
];

export function Packet() {
  const [run, setRun] = useState(0);
  return (
    <div>
      <div className="packet" key={run} aria-label="Telemetry frame with a valid link and a wrong altitude">
        {ROWS.map((row, i) => (
          <div className="packet-row" key={row.k} style={{ animationDelay: `${0.12 + i * 0.18}s` }}>
            <span className="label">{row.k}</span>
            <b className="num">{row.v}</b>
            <span className={row.ok ? "ok num" : "bad num"}>{row.mark}</span>
          </div>
        ))}
        <div className="packet-foot num" style={{ animationDelay: "1.15s" }}>
          <span className="ok">LINK 100% VALID</span>
          <span className="bad">PICTURE OFF BY {site.packet.lie} km</span>
        </div>
      </div>
      <p className="note" style={{ marginTop: 10 }}>
        SES-9 replay, PPO, T+{site.packet.t} s. Base score on this frame is {site.packet.baseScore}, under τ {site.replay.tau}.
        The sync word is the codec constant. The checksum is valid by construction — this drawing does not invent a CRC value.
      </p>
      <button className="btn" type="button" style={{ marginTop: 10 }} onClick={() => setRun((n) => n + 1)}>
        Replay frame
      </button>
    </div>
  );
}
