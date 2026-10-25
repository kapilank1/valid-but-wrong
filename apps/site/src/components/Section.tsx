import type { ReactNode } from "react";

export function Section({
  id,
  index,
  kicker,
  title,
  lede,
  source,
  children,
}: {
  id: string;
  index: string;
  kicker: string;
  title: string;
  lede?: string;
  source?: string;
  children: ReactNode;
}) {
  return (
    <section className="section" id={id} aria-labelledby={`${id}-title`}>
      <div className="wrap">
        <p className="label kicker">
          {index} — {kicker}
        </p>
        <h2 id={`${id}-title`}>{title}</h2>
        {lede ? <p className="lede">{lede}</p> : null}
        {children}
        {source ? (
          <p className="source">
            Source: <span className="mono">{source}</span>
          </p>
        ) : null}
      </div>
    </section>
  );
}
