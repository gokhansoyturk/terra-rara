import type { LivePriceResponse } from '../api';
import { COPPER_INSTRUMENT } from '../config/instruments';

export type QuoteBeaconStatus = 'LIVE' | 'DELAYED' | 'SETTLED' | 'STALE' | 'PENDING';

export interface ResolvedSpotQuote {
  price: number | null;
  previousClose: number | null;
  change: { delta: number; percent: number; tone: 'positive' | 'negative' | 'neutral' } | null;
  status: QuoteBeaconStatus;
  asOf: string | null;
  source: string | null;
  delayMinutes: number | null;
  unit: string;
}

const finiteNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

const finitePositive = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;

/** A fallback close is a displayed value, never its own market-change observation. */
export function quoteComparison(live: number | null, close: number | null) {
  if (live == null || close == null || !Number.isFinite(live) || !Number.isFinite(close) || close <= 0) return null;
  const delta = live - close;
  const percent = delta / close * 100;
  // Neutral when both displayed changes round to zero; avoid a green/red signed zero.
  const flat = Math.abs(delta) < .005 && Math.abs(percent) < .005;
  const tone: 'positive' | 'negative' | 'neutral' = flat ? 'neutral' : delta > 0 ? 'positive' : 'negative';
  return { delta: flat ? 0 : delta, percent: flat ? 0 : percent, tone };
}

export function formatQuoteDelta(value: number) {
  const rounded = value.toFixed(2);
  if (Number(rounded) === 0) return '0.00';
  return value > 0 ? `+${rounded}` : rounded;
}

/**
 * Single source of truth resolving canonical HG=F quote price, true previous close,
 * daily delta, honest delay/settlement beacon, and quote timestamp (never model ref date).
 */
export function resolveSpotQuote(
  livePayload: LivePriceResponse | null | undefined,
  historyRows: ReadonlyArray<{ date: string; price: number }> | null | undefined,
): ResolvedSpotQuote {
  const validHistory = (historyRows ?? []).filter((row) => finitePositive(row?.price) !== null);
  const lastHist = validHistory.length > 0 ? validHistory[validHistory.length - 1] : null;
  const prevHist = validHistory.length > 1 ? validHistory[validHistory.length - 2] : null;

  const livePrice = finitePositive(livePayload?.price);
  const price = livePrice ?? (lastHist ? lastHist.price : null);

  const rawStatus = livePayload?.quote_status?.toUpperCase();
  let status: QuoteBeaconStatus;
  if (
    livePrice !== null &&
    (rawStatus === 'LIVE' || rawStatus === 'DELAYED' || rawStatus === 'SETTLED' || rawStatus === 'STALE')
  ) {
    status = rawStatus;
  } else if (livePrice !== null) {
    status = 'DELAYED';
  } else if (lastHist !== null) {
    status = 'SETTLED';
  } else {
    status = 'PENDING';
  }

  let previousClose: number | null = null;
  let change: ResolvedSpotQuote['change'] = null;

  if (livePrice !== null && finiteNumber(livePayload?.change) && finiteNumber(livePayload?.change_pct)) {
    const delta = livePayload.change;
    const percent = livePayload.change_pct;
    const flat = Math.abs(delta) < 0.005 && Math.abs(percent) < 0.005;
    previousClose =
      finitePositive(livePayload.previous_close) ??
      (livePrice - delta > 0 ? livePrice - delta : null);
    change = {
      delta: flat ? 0 : delta,
      percent: flat ? 0 : percent,
      tone: flat ? 'neutral' : delta > 0 ? 'positive' : 'negative',
    };
  } else if (livePrice !== null && finitePositive(livePayload?.previous_close) !== null) {
    previousClose = finitePositive(livePayload?.previous_close);
    change = quoteComparison(livePrice, previousClose);
  } else if (livePrice !== null && status !== 'SETTLED' && status !== 'STALE' && lastHist !== null) {
    const quoteDay = livePayload?.as_of ? livePayload.as_of.slice(0, 10) : null;
    const baseline = quoteDay && quoteDay === lastHist.date ? (prevHist?.price ?? null) : lastHist.price;
    previousClose = baseline;
    change = quoteComparison(livePrice, baseline);
  } else if (price !== null && prevHist !== null) {
    previousClose = prevHist.price;
    change = quoteComparison(price, prevHist.price);
  }

  return {
    price,
    previousClose,
    change,
    status,
    asOf: livePayload?.as_of ?? lastHist?.date ?? null,
    source: livePayload?.source ?? (lastHist ? 'history_close' : null),
    delayMinutes: finiteNumber(livePayload?.delay_minutes) ? livePayload.delay_minutes : null,
    unit: livePayload?.unit || COPPER_INSTRUMENT.unit,
  };
}
