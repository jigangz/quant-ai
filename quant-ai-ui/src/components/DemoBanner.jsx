import { Rocket } from "lucide-react";
import { useServer } from "@/api/server";

const WHY = {
  asleep: "The live server runs on a free tier and is asleep, so you see answers it gave earlier. Training and paper trading need it awake; the page switches to live data by itself once it is up.",
  behind: "The live server is up, but its prices are older than this recording. Training and paper trading need the live server.",
  slow: "The live server runs on a free tier and was too slow for this, so you see answers it gave earlier. Reload the page to go back to live data.",
};

/** Shown while the site answers from the recording: what the visitor sees, from which day, and why. */
export default function DemoBanner() {
  const { mode, asOf, why } = useServer();
  if (mode !== "recorded") return null;

  return (
    <div
      role="note"
      aria-label="demo notice"
      className="flex items-center gap-2 bg-accent/10 border-b border-accent/20 px-4 py-2 text-xs text-foreground"
    >
      <Rocket className="h-3.5 w-3.5 text-accent shrink-0" />
      <span>
        <strong>Recorded demo{asOf && `, data through ${asOf}`}.</strong> {WHY[why]}
      </span>
    </div>
  );
}
