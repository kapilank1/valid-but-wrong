const LINKS = [
  ["#attack", "Attack"],
  ["#layers", "Layers"],
  ["#ladder", "Ladder"],
  ["#arms", "Arms race"],
  ["#replay", "Replay"],
  ["#results", "Results"],
  ["#engineering", "Engineering"],
  ["#limits", "Limits"],
];

export function SiteHeader() {
  return (
    <header className="site-header">
      <a className="skip" href="#content">
        Skip to content
      </a>
      <a className="brand" href="#top">
        ARGUS <span>//</span> GS
      </a>
      <nav className="nav-links" aria-label="Page">
        {LINKS.map(([href, label]) => (
          <a key={href} href={href}>
            {label}
          </a>
        ))}
      </nav>
    </header>
  );
}
