import fs from "node:fs";
import path from "node:path";

const FILE = "console.png";

export function Screenshot() {
  const full = path.join(process.cwd(), "public", "images", FILE);
  if (!fs.existsSync(full)) {
    return (
      <div className="placeholder">
        <p className="label">Placeholder · console screenshot</p>
        <p className="note" style={{ margin: "8px 0 0" }}>
          Drop a capture of the live mission console at <span className="mono">apps/site/public/images/console.png</span>.
          The ▶ Demo button runs SES-9: bias, then PPO with the base detector silent, then a hot-swap to hardened.
          Nothing is invented here in its place.
        </p>
      </div>
    );
  }
  return (
    <figure className="shot">
      <img src={`/images/${FILE}`} alt="Mission console during the SES-9 demo, truth beside the reported trajectory" />
    </figure>
  );
}
