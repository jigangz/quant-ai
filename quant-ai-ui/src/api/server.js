import { create } from "zustand";
import { as_of as RECORDED } from "./snapshot-date.json";

export const BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const FIRST_WAIT_MS = 2500; // how long a visitor may look at a spinner before the recording steps in
const TRY_MS = 90_000; // a sleeping free-tier server needs up to about a minute to wake up
const TRIES = 3;

/**
 * Where the numbers on the page come from. One mode for the whole site, so live and recorded data never mix:
 * "checking" until the first answer, "live" when the API and its database answer, "recorded" otherwise. `why` says what
 * is wrong then: the server is "asleep", has older prices than the recording ("behind"), or took too long ("slow").
 */
export const useServer = create(() => ({ mode: "checking", asOf: null, why: "asleep" }));

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** True when the API and its database answer, with prices that are not older than the recording. */
async function ready() {
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), TRY_MS);
  try {
    const res = await fetch(`${BASE}/health/ready`, { signal: stop.signal });
    if (!res.ok) return false;
    const { prices_until } = await res.json();
    const behind = !(prices_until >= RECORDED); // also without any prices
    useServer.setState({ why: behind ? "behind" : "asleep" });
    return !behind;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

/** Keep asking while the recording is on screen; the site turns live as soon as the server is up. */
async function wake(first) {
  for (let i = 0; i < TRIES; i++) {
    if (await (i ? ready() : first)) {
      useServer.setState({ mode: "live" });
      return;
    }
    await sleep(10_000);
  }
}

let decided = null;

/** Resolves once it is known whether the first requests go to the API or to the recording. */
export function decide() {
  decided ??= (async () => {
    const first = ready();
    if (await Promise.race([first, sleep(FIRST_WAIT_MS)])) {
      useServer.setState({ mode: "live" });
      return;
    }
    useServer.setState({ mode: "recorded" });
    wake(first);
  })();
  return decided;
}

/** The API failed or took too long in the middle of a visit: the whole site uses the recording until the page is reloaded. */
export const fallBack = () => useServer.setState({ mode: "recorded", why: "slow" });
