import { Packet } from "./Packet";
import { Screenshot } from "./Screenshot";
import { Section } from "./Section";

export function Attack() {
  return (
    <Section
      id="attack"
      index="02"
      kicker="The attack"
      title="Every check passes. The rocket is somewhere else."
      source="vbw/link/codec.py · apps/site/public/data/ses9_ppo.json"
    >
      <div className="split">
        <div className="prose">
          <p>
            A man-in-the-middle sits on the telemetry link, rewrites the numbers inside a frame, and re-encodes it
            with a valid CRC-16. The frame the operator decodes is not the frame the vehicle sent.
          </p>
          <p>
            Sync marker, checksum, sequence number, and mission clock all pass. The link monitor stays green.
            Forged frames pass these checks by construction: the attacker recomputes the CRC.
          </p>
          <p>
            The picture on the console is then kilometres from the vehicle, and nothing on the link says so.
            The readout the console already uses is the whole pitch: link valid, picture off.
          </p>
        </div>
        <Packet />
      </div>
      <Screenshot />
    </Section>
  );
}
