import { Section } from "./Section";

const GITHUB = "https://github.com/kapilank1/valid-but-wrong";

export function Team() {
  return (
    <Section id="team" index="12" kicker="Team" title="Cal Hacks 13.0.">
      <div className="placeholder">
        <p className="label">Placeholder · names</p>
        <p className="note" style={{ margin: "8px 0 0" }}>
          Team member names are not listed yet. This slot stays empty until the team provides them. No one has been invented to fill it.
        </p>
      </div>
      <ul className="stack">
        <li>
          <a href={GITHUB}>github.com/kapilank1/valid-but-wrong</a>
        </li>
        <li>Devpost — URL not added yet</li>
        <li>Demo video — URL not added yet</li>
      </ul>
    </Section>
  );
}
