import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ThemeScope } from "@/theme/ThemeScope";
import { getMarket, getRelatedStocks, agentSummary } from "@/api/client";
import {
  useAgentTechnical,
  useMarket,
  useModelMeta,
  useModelsForTicker,
  useSeasonalAccuracy,
  useSentiment,
} from "@/api/queries";
import { SymbolHeader } from "@/features/dashboard/SymbolHeader";
import { SymbolTabs } from "@/features/dashboard/SymbolTabs";
import { AIInsightBand } from "@/features/dashboard/AIInsightBand";
import { ChartSection } from "@/features/dashboard/ChartSection";
import { KeyDataGrid } from "@/features/dashboard/KeyDataGrid";
import { AboutBlock } from "@/features/dashboard/AboutBlock";
import { RelatedStocks } from "@/features/dashboard/RelatedStocks";
import { NewsGrid } from "@/features/dashboard/NewsGrid";
import { ModelComparison } from "@/features/dashboard/ModelComparison";
import { GaugesSection } from "@/features/dashboard/GaugesSection";
import { VolatilityCard } from "@/features/dashboard/VolatilityCard";
import MetaSparkline from "@/features/signal-console/MetaSparkline";
import { SeasonalityHeatmap } from "@/features/dashboard/SeasonalityHeatmap";
import { CTARow } from "@/features/dashboard/CTARow";
import { RightRailWatchlist } from "@/components/layout/RightRailWatchlist";

const YEAR = 260; // trading days, a few more than a year has

/** The sector peers of a ticker with their last close and signal. */
function useRelatedWithSignals(ticker) {
  return useQuery({
    queryKey: ["related+signals", ticker],
    queryFn: async () => {
      const peers = await getRelatedStocks(ticker);
      if (!peers.length) return [];
      const [markets, summary] = await Promise.all([
        Promise.all(peers.map((t) => getMarket(t, 2).catch(() => []))),
        agentSummary({ tickers: peers }).catch(() => null),
      ]);
      return peers.map((t, i) => ({
        ticker: t,
        price: markets[i][0]?.close, // newest first
        signal: summary?.analyses?.find((a) => a.ticker === t)?.signal,
      }));
    },
    enabled: !!ticker,
    staleTime: 5 * 60 * 1000,
  });
}

export default function DashboardPage() {
  const [params] = useSearchParams();
  const ticker = params.get("ticker")?.toUpperCase() || "AAPL";
  const modelId = params.get("modelId");

  const marketQ = useMarket(ticker, YEAR);
  const aiQ = useAgentTechnical(ticker, modelId);
  const newsQ = useSentiment(ticker, 30);
  const modelMetaQ = useModelMeta(aiQ.data?.model_id);
  const modelsForTickerQ = useModelsForTicker(ticker);
  const relatedQ = useRelatedWithSignals(ticker);
  const seasonalQ = useSeasonalAccuracy(ticker, aiQ.data?.model_id);

  const candles = marketQ.data?.rows ?? [];
  const [prev, latest] = candles.length > 1 ? candles.slice(-2) : [undefined, candles[0]];
  const change = latest && prev ? latest.close - prev.close : 0;

  return (
    <ThemeScope value="light" className="min-h-full">
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_280px]">
        <div id="overview" className="p-5 max-w-[1200px] min-w-0">
          <SymbolHeader
            ticker={ticker}
            price={latest?.close}
            change={change}
            changePct={prev ? (change / prev.close) * 100 : 0}
            lastUpdate={latest?.date}
            model={modelMetaQ.data}
          />
          <SymbolTabs />
          <AIInsightBand data={aiQ.data} isLoading={aiQ.isLoading} error={aiQ.error} onRetry={() => aiQ.refetch()} />
          <AboutBlock ticker={ticker} modelMeta={modelMetaQ.data} />
          <ChartSection candles={candles} isLoading={marketQ.isLoading} />
          <KeyDataGrid latestCandle={latest} prevClose={prev?.close} />
          <RelatedStocks peers={relatedQ.data ?? []} />
          <NewsGrid items={newsQ.data?.news ?? []} />
          <ModelComparison ticker={ticker} models={modelsForTickerQ.data ?? []} currentId={aiQ.data?.model_id} />
          <GaugesSection
            probability={aiQ.data?.probability}
            confidence={aiQ.data?.confidence}
            signals={aiQ.data?.signals ?? []}
          />
          <MetaSparkline ticker={ticker} />
          <VolatilityCard ticker={ticker} />
          <SeasonalityHeatmap monthly={seasonalQ.data?.monthly} />
          <CTARow ticker={ticker} prediction={aiQ.data?.prediction} />
        </div>
        <RightRailWatchlist currentTicker={ticker} />
      </div>
    </ThemeScope>
  );
}
