import { Link, useNavigate } from "react-router-dom";
import { ChevronDown, Search } from "lucide-react";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

const NAV_ITEMS = [
  { label: "Markets", to: "/screener" },
  { label: "Research", to: "/dashboard" },
  { label: "Models", to: "/training" },
  { label: "Signals", to: "/signal-console" },
  { label: "Leaderboard", to: "/leaderboard" },
  { label: "Ablation", to: "/ablation" },
];

// On a phone the sidebar is hidden, so these are the only links to the remaining pages.
const MORE = [
  { label: "Strength Ranking", to: "/ranking" },
  { label: "Portfolio", to: "/portfolio" },
  { label: "Strategy", to: "/strategy" },
  { label: "Paper Trading", to: "/trading" },
  { label: "Explain", to: "/explain" },
];

const LINK = "text-[13px] text-muted hover:text-foreground transition-colors whitespace-nowrap";

export function TopNavBar() {
  const navigate = useNavigate();
  const search = (e) => {
    e.preventDefault();
    const ticker = new FormData(e.currentTarget).get("ticker").trim().toUpperCase();
    if (!ticker) return;
    navigate(`/dashboard?ticker=${encodeURIComponent(ticker)}`);
    e.currentTarget.reset();
  };

  return (
    <header className="h-12 bg-surface border-b border-surface-border flex items-center gap-4 px-4">
      <Link to="/" className="text-accent font-bold text-base whitespace-nowrap">Quant AI</Link>
      <nav className="flex items-center gap-4 min-w-0 overflow-x-auto">
        {NAV_ITEMS.map((n) => (
          <Link key={n.label} to={n.to} className={LINK}>
            {n.label}
          </Link>
        ))}
      </nav>
      <DropdownMenu>
        <DropdownMenuTrigger className={`${LINK} flex items-center gap-1`}>
          More <ChevronDown size={13} />
        </DropdownMenuTrigger>
        <DropdownMenuContent>
          {MORE.map((n) => (
            <DropdownMenuItem key={n.label} asChild>
              <Link to={n.to}>{n.label}</Link>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
      <form onSubmit={search} className="relative ml-auto w-48 hidden md:block">
        <Search size={13} className="absolute left-2 top-1/2 -translate-y-1/2 text-muted" />
        <input
          name="ticker"
          aria-label="Search a ticker"
          placeholder="Search a ticker, e.g. NVDA"
          autoComplete="off"
          className="w-full pl-7 pr-2 py-1 rounded text-xs bg-surface-muted border border-surface-border placeholder:text-muted focus:outline-none focus:ring-1 focus:ring-accent"
        />
      </form>
    </header>
  );
}
