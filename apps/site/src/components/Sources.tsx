import { site } from "@/lib/metrics";
import { Section } from "./Section";

export function Sources() {
  return (
    <Section
      id="sources"
      index="13"
      kicker="Audit"
      title="Every number on this page, and the file it came from."
      lede="If a figure is not in this table, it should not be on the site. Raw is the value before display rounding."
    >
      <div className="table-wrap">
        <table className="audit">
          <caption>{site.audit.length} cited figures</caption>
          <thead>
            <tr>
              <th>Claim</th>
              <th>Shown</th>
              <th>Source</th>
              <th>Raw</th>
            </tr>
          </thead>
          <tbody>
            {site.audit.map((row, i) => (
              <tr key={i}>
                <td>{row.claim}</td>
                <td className="num">{row.value}</td>
                <td className="mono" style={{ fontSize: 12 }}>{row.source}</td>
                <td className="mono" style={{ fontSize: 12 }}>{row.raw}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}
