import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogTrigger,
  DialogFooter,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { usePromoteModel, useTrain, useModelsForTickerByLabelType } from "@/api/queries";
import { FEATURES } from "@/lib/features";
import { headlineOf, headlineValue } from "@/lib/metrics";

// Choose the target (direction or volatility), then use a model that exists or train a new one.
// A direction model has to be promoted to be used; for volatility the newest model of the ticker is used anyway.
const PRESETS = {
  direction: [
    { id: "xgb_dir_default", label: "⚡ Fast XGBoost", model_type: "xgboost", horizon_days: 5 },
    { id: "logistic_dir", label: "🎯 Robust Logistic", model_type: "logistic", horizon_days: 5 },
  ],
  volatility: [
    { id: "xgb_vol_default", label: "⚡ Fast XGBoost", model_type: "xgboost", horizon_days: 5 },
    { id: "rf_vol_default", label: "🌲 Robust RandomForest", model_type: "random_forest", horizon_days: 5 },
  ],
};

const LABEL_TYPES = [
  { value: "direction", label: "Direction" },
  { value: "volatility", label: "Volatility" },
];

export function ModelingDialog({ ticker, children }) {
  const [open, setOpen] = useState(false);
  const [labelType, setLabelType] = useState("direction");
  const [tab, setTab] = useState("mine");
  const [customModelType, setCustomModelType] = useState("xgboost");
  const [customHorizon, setCustomHorizon] = useState(5);

  const modelsQ = useModelsForTickerByLabelType(ticker, labelType);
  const trainM = useTrain();
  const promoteM = usePromoteModel();
  const qc = useQueryClient();

  const done = () => {
    qc.invalidateQueries({ queryKey: ["agent"] });
    qc.invalidateQueries({ queryKey: ["predict-volatility", ticker] });
    qc.invalidateQueries({ queryKey: ["models"] });
    setOpen(false);
  };
  const handlePromote = (modelId) => promoteM.mutate(modelId, { onSuccess: done });

  const handleTrain = (payload) =>
    trainM.mutate(payload, {
      // The answer is the finished model, or { run_id } when a queue took the job (the Runs tab follows it).
      onSuccess: (model) => (model.id && labelType === "direction" ? handlePromote(model.id) : done()),
    });

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>{children}</DialogTrigger>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>🧪 Modeling · {ticker}</DialogTitle>
          <DialogDescription>
            Choose what to predict, then use a model that exists or train a new one.
          </DialogDescription>
        </DialogHeader>

        {/* Top label_type toggle */}
        <div className="flex gap-2 p-1 bg-surface-muted rounded-md">
          {LABEL_TYPES.map((lt) => (
            <button
              key={lt.value}
              type="button"
              onClick={() => setLabelType(lt.value)}
              className={`flex-1 text-xs py-1.5 rounded transition-colors ${
                labelType === lt.value
                  ? "bg-accent text-accent-foreground font-medium"
                  : "text-muted hover:bg-surface"
              }`}
            >
              {lt.label}
            </button>
          ))}
        </div>

        <Tabs value={tab} onValueChange={setTab}>
          <TabsList className="grid grid-cols-3">
            <TabsTrigger value="mine">My Models</TabsTrigger>
            <TabsTrigger value="preset">Presets</TabsTrigger>
            <TabsTrigger value="custom">Custom Train</TabsTrigger>
          </TabsList>

          {/* Mine · list of models filtered by label_type via G3 backend */}
          <TabsContent value="mine" className="min-h-[240px]">
            {modelsQ.isLoading ? (
              <p className="text-sm text-muted py-4">Loading…</p>
            ) : (modelsQ.data ?? []).length === 0 ? (
              <EmptyMine labelType={labelType} />
            ) : (
              <ul className="divide-y divide-border text-sm">
                {modelsQ.data.map((m) => (
                  <ModelRow key={m.id} model={m} onUse={labelType === "direction" ? () => handlePromote(m.id) : null} />
                ))}
              </ul>
            )}
          </TabsContent>

          {/* Preset · fixed cards */}
          <TabsContent value="preset" className="min-h-[240px]">
            <div className="grid grid-cols-2 gap-3">
              {(PRESETS[labelType] || []).map((p) => (
                <PresetCard
                  key={p.id}
                  preset={p}
                  features={FEATURES[labelType]}
                  disabled={trainM.isPending}
                  onUse={() =>
                    handleTrain({
                      tickers: [ticker],
                      model_type: p.model_type,
                      feature_groups: FEATURES[labelType],
                      horizon_days: p.horizon_days,
                      label_type: labelType,
                      save_model: true,
                    })
                  }
                />
              ))}
            </div>
          </TabsContent>

          {/* Custom · minimal form */}
          <TabsContent value="custom" className="min-h-[240px] space-y-3">
            <div>
              <Label>Algorithm</Label>
              <select
                value={customModelType}
                onChange={(e) => setCustomModelType(e.target.value)}
                className="w-full h-9 rounded-md border border-input bg-background px-3 text-sm"
              >
                <option value="logistic">logistic</option>
                <option value="random_forest">random_forest</option>
                <option value="xgboost">xgboost</option>
                <option value="lightgbm">lightgbm</option>
                <option value="catboost">catboost</option>
              </select>
            </div>
            <div>
              <Label>Forecast horizon (days)</Label>
              <Input
                type="number"
                min={1}
                max={60}
                value={customHorizon}
                onChange={(e) => setCustomHorizon(Number(e.target.value))}
              />
            </div>
            <Button
              disabled={trainM.isPending}
              onClick={() =>
                handleTrain({
                  tickers: [ticker],
                  model_type: customModelType,
                  feature_groups: FEATURES[labelType],
                  horizon_days: customHorizon,
                  label_type: labelType,
                  save_model: true,
                })
              }
            >
              {trainM.isPending ? "Training…" : `Train ${customModelType} · ${labelType}`}
            </Button>
          </TabsContent>
        </Tabs>

        {trainM.isError && <p className="text-xs text-down">Training failed: {trainM.error.message}</p>}
        {promoteM.isError && <p className="text-xs text-down">{promoteM.error.message}</p>}

        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Close
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function ModelRow({ model, onUse }) {
  const perf = `${headlineOf(model.label_type).label} ${headlineValue(model)?.toFixed(3) ?? "—"}`;
  return (
    <li className="flex items-center justify-between py-2.5">
      <div className="min-w-0">
        <div className="font-medium truncate">{model.name}</div>
        <div className="text-[11px] text-muted">
          {model.model_type} · {perf} · h={model.horizon_days ?? 5}
        </div>
      </div>
      {onUse && (
        <Button size="sm" onClick={onUse}>
          Use this model
        </Button>
      )}
    </li>
  );
}

function PresetCard({ preset, features, disabled, onUse }) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onUse}
      className="text-left border border-border rounded-lg p-3 hover:bg-surface-muted disabled:opacity-50 transition-colors"
    >
      <div className="text-sm font-semibold">{preset.label}</div>
      <div className="text-[11px] text-muted mt-1">
        {preset.model_type} · horizon {preset.horizon_days}d · {features.join(", ")}
      </div>
      <div className="text-[11px] text-accent mt-2">Click to train →</div>
    </button>
  );
}

function EmptyMine({ labelType }) {
  return (
    <div className="text-xs text-muted py-6 text-center border border-dashed border-border rounded">
      No <b>{labelType}</b> model has been trained on this ticker yet.
      <br />
      Train one from the <b>Presets</b> or <b>Custom Train</b> tab.
    </div>
  );
}
