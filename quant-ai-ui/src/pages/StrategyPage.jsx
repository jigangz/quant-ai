import { useState } from "react";
import PageHeader from "../components/PageHeader";
import { Card } from "../components/ui/card";
import StrategyCard from "../features/strategy/StrategyCard";
import StrategyPicker from "../features/strategy/StrategyPicker";
import StrategyParamsForm from "../features/strategy/StrategyParamsForm";
import BacktestResults from "../features/strategy/BacktestResults";
import { useStrategy } from "../api/queries";

export default function StrategyPage() {
  const [name, setName] = useState("ma_crossover");
  const [ticker, setTicker] = useState("AAPL");
  const [result, setResult] = useState(null);
  const { data: strategy } = useStrategy(name);

  const pick = (next) => {
    setName(next);
    setResult(null);
  };

  return (
    <div>
      <PageHeader title="Strategy" subtitle="Back-test a rule-based strategy on daily prices, 0.1% cost per trade" />
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        <Card className="p-3 lg:col-span-1 self-start">
          <StrategyPicker selected={name} onSelect={pick} />
        </Card>
        <div className="lg:col-span-3 space-y-6">
          <StrategyCard strategy={strategy} />
          <Card className="p-6">
            <StrategyParamsForm key={name} name={name} ticker={ticker} onTicker={setTicker} onResult={setResult} />
          </Card>
          <BacktestResults result={result} />
        </div>
      </div>
    </div>
  );
}
