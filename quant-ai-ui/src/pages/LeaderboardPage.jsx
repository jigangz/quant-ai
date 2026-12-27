import { useState } from "react";
import { useLeaderboard } from "@/api/leaderboardQueries";
import LeaderboardTable from "@/features/leaderboard/LeaderboardTable";
import { LoadingOverlay } from "@/components/LoadingSpinner";
import ErrorState from "@/components/ErrorState";

const TABS = [
  { id: "direction", label: "Direction" },
  { id: "volatility", label: "Volatility" },
  { id: "meta_label", label: "Meta-Label" },
  { id: "xs_strong", label: "Ranking" },
];

export default function LeaderboardPage() {
  const [active, setActive] = useState("direction");
  const { data: models = [], isLoading, error, refetch } = useLeaderboard(active);

  return (
    <div className="space-y-4">
      <header>
        <h1 className="text-2xl font-semibold">Leaderboard</h1>
        <p className="text-sm text-muted">
          Every active model, best first, scored on data it had not seen. The live hit rate counts its forecasts of the
          last 30 days that have come due.
        </p>
      </header>

      <nav className="flex gap-2 border-b border-surface-border">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setActive(t.id)}
            className={`px-3 py-2 text-sm border-b-2 transition-colors ${
              active === t.id
                ? "border-accent text-accent"
                : "border-transparent text-muted hover:text-foreground"
            }`}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {isLoading ? (
        <LoadingOverlay label="Loading models..." />
      ) : error ? (
        <ErrorState error={error} onRetry={refetch} />
      ) : (
        <LeaderboardTable models={models} labelType={active} />
      )}
    </div>
  );
}
