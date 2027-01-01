import { Section } from "./Section";

const GITHUB = "https://github.com/kapilank1/valid-but-wrong";

export function Team() {
  return (
    <Section id="team" index="12" kicker="Team" title="Rajeev Hotlani and Kapilan Karunakaran.">
      <p className="lede">Cal Hacks 13.0.</p>
      <ul className="stack">
        <li>Rajeev Hotlani</li>
        <li>Kapilan Karunakaran</li>
        <li>
          <a href={GITHUB}>github.com/kapilank1/valid-but-wrong</a>
        </li>
        <li>Devpost — URL not added yet</li>
        <li>Demo video — URL not added yet</li>
      </ul>
    </Section>
  );
}
