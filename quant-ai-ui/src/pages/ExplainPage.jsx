import { useState } from "react";
import PageHeader from "../components/PageHeader";
import { Card, CardContent, CardHeader, CardTitle } from "../components/ui/card";
import { Input } from "../components/ui/input";
import { Button } from "../components/ui/button";
import { Label } from "../components/ui/label";
import { LoadingOverlay } from "../components/LoadingSpinner";
import ErrorState from "../components/ErrorState";
import ShapFeatureList from "../features/explain/ShapFeatureList";
import SimilarCasesList from "../features/explain/SimilarCasesList";
import { useExplain, useSimilarCases } from "../api/queries";

export default function ExplainPage() {
  const [draft, setDraft] = useState("AAPL");
  const [ticker, setTicker] = useState("AAPL");

  const explain = useExplain(ticker);
  const shap = explain.data?.data;
  const cases = useSimilarCases(ticker).data?.results ?? [];

  const pushed = (shap?.top_features ?? []).map((f) => ({
    name: f.feature,
    value: f.shap_value,
    note: Number(f.feature_value).toFixed(2),
  }));
  const overall = Object.entries(shap?.feature_importance ?? {})
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 10);

  return (
    <div>
      <PageHeader title="Model Explainability" subtitle="SHAP values of the direction model in use" />
      <form
        className="flex items-end gap-3 mb-6 max-w-md"
        onSubmit={(e) => {
          e.preventDefault();
          setTicker(draft.trim().toUpperCase());
        }}
      >
        <div className="flex-1">
          <Label htmlFor="ticker">Ticker</Label>
          <Input id="ticker" value={draft} onChange={(e) => setDraft(e.target.value.toUpperCase())} />
        </div>
        <Button type="submit">Explain</Button>
      </form>

      {explain.isLoading && <LoadingOverlay label="Loading SHAP..." />}
      {explain.error && <ErrorState error={explain.error} onRetry={() => explain.refetch()} />}

      {!explain.isLoading && !explain.error && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Card>
            <CardHeader>
              <CardTitle>What pushed the latest {ticker} forecast</CardTitle>
              <p className="text-sm text-muted">Green raised the probability of a rise, red lowered it.</p>
            </CardHeader>
            <CardContent>
              <ShapFeatureList features={pushed} signed message={shap?.error} />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>What the model looks at overall</CardTitle>
              <p className="text-sm text-muted">Average size of each feature&apos;s push over the last 100 days.</p>
            </CardHeader>
            <CardContent>
              <ShapFeatureList features={overall} message={shap?.error} />
            </CardContent>
          </Card>
          {cases.length > 0 && (
            <Card>
              <CardHeader><CardTitle>Similar historical cases</CardTitle></CardHeader>
              <CardContent><SimilarCasesList results={cases} /></CardContent>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
