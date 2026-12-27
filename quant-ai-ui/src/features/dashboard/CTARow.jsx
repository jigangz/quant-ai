import { Link } from "react-router-dom";
import { directionOf } from "@/lib/direction";
import { ModelingDialog } from "./ModelingDialog";

export function CTARow({ ticker, prediction }) {
  const side = directionOf(prediction) === "down" ? "sell" : "buy";
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 mt-4">
      <Link
        to={`/trading?ticker=${ticker}&side=${side}`}
        className="bg-accent text-accent-foreground text-sm font-bold py-2.5 rounded-md text-center hover:bg-accent-hover transition-colors"
      >
        🛒 Paper trade on this signal
      </Link>
      <ModelingDialog ticker={ticker}>
        <button
          type="button"
          className="bg-surface border border-surface-border text-foreground text-sm py-2.5 rounded-md text-center hover:bg-surface-muted transition-colors w-full"
        >
          🧪 Pick or train a model
        </button>
      </ModelingDialog>
    </div>
  );
}
