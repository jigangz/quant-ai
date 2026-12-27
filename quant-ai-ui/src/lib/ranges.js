/** Chart ranges that a year of daily bars can fill: [label, calendar days] (YTD starts with the year). */
export const RANGES = [["5D", 7], ["1M", 30], ["3M", 91], ["6M", 182], ["YTD", null], ["1Y", 365]];

/** First day of a range that ends at `last`; both are "YYYY-MM-DD", so they compare as strings. */
export function startOf(label, last) {
  if (label === "YTD") return `${last.slice(0, 4)}-01-01`;
  const days = RANGES.find(([l]) => l === label)[1];
  return new Date(Date.parse(last) - days * 86_400_000).toISOString().slice(0, 10);
}

/** Change in percent since the last close before the range; null when the bars (oldest first) do not reach back that far. */
export function changeOver(label, bars) {
  const last = bars.at(-1);
  const base = last && bars.findLast((b) => b.date < startOf(label, last.date));
  return base ? (last.close / base.close - 1) * 100 : null;
}
