const SECTIONS = [
  ["Overview", "overview"],
  ["Chart", "chart"],
  ["Models", "models"],
  ["Technicals", "technicals"],
  ["Volatility", "volatility"],
];

/** Jumps to the sections of the dashboard. */
export function SymbolTabs() {
  return (
    <nav className="border-b border-surface-border flex gap-5 mb-4 overflow-x-auto">
      {SECTIONS.map(([label, id]) => (
        <a key={id} href={`#${id}`} className="py-2.5 text-sm text-muted hover:text-foreground transition-colors">
          {label}
        </a>
      ))}
    </nav>
  );
}
