import { useMemo, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import clsx from 'clsx';
import type {
  CommentaryResponse,
  LongTermHorizonForecast,
  LongTermHorizonKey,
  LongTermMacroPillar,
  LongTermOutlookResponse,
  LongTermStance,
} from '../../types';
import { DEFAULT_COPPER_SYMBOL } from '../../config/instruments';
import { useCuprumFeed } from '../../contexts/CuprumContext';
import { usePreferences } from '../../contexts/PreferencesContext';
import {
  localizeConvictionLabel,
  localizeHorizonLabel,
  localizeLongTermDriverLabel,
  localizeLongTermMessage,
  localizePillarLabel,
  localizeScorecardMetricName,
  localizeStance,
  localizeValuationRegime,
} from '../../i18n/domain';
import type { TranslationKey } from '../../i18n/locales/en';
import { useLongTermOutlook } from '../../hooks/useQueries';
import { SegmentedTabs, type SegmentedTabOption } from '../../components/ui/SegmentedTabs';
import { ViewState } from '../../components/ui/ViewState';
import { RefreshButton } from '../../components/ui/RefreshButton';
import { CopperRadarCard } from '../dashboard/CopperRadarCard';

const CANONICAL_PILLAR_ORDER = [
  'trend_structure',
  'usd_macro',
  'china_industrial_demand',
  'cross_asset_confirmation',
  'physical_positioning',
] as const;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function stanceTone(stance: LongTermStance | string | null | undefined): {
  glyph: string;
  textClass: string;
  isNeutral: boolean;
} {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH' || norm === 'OVERWEIGHT' || norm === 'STRONG_OVERWEIGHT') {
    return { glyph: '▲', textClass: 'cm-tone-good', isNeutral: false };
  }
  if (norm === 'BEARISH' || norm === 'UNDERWEIGHT' || norm === 'STRONG_UNDERWEIGHT') {
    return { glyph: '▼', textClass: 'cm-tone-bad', isNeutral: false };
  }
  return { glyph: '■', textClass: 'cm-tone-copper', isNeutral: true };
}

function positionOnRange(value: number, low: number, high: number): number {
  if (!finite(value) || !finite(low) || !finite(high) || high <= low) return 50;
  return Math.max(3, Math.min(97, ((value - low) / (high - low)) * 100));
}

function pinEdgeClass(pct: number): string {
  if (pct < 18) return 'is-align-start';
  if (pct > 82) return 'is-align-end';
  return '';
}

function shortStanceLabel(
  stance: LongTermStance | string | null | undefined,
  t: (k: TranslationKey) => string,
): string {
  const norm = stance?.toUpperCase();
  if (norm === 'BULLISH' || norm === 'OVERWEIGHT' || norm === 'STRONG_OVERWEIGHT') return t('lt.bullShort');
  if (norm === 'BEARISH' || norm === 'UNDERWEIGHT' || norm === 'STRONG_UNDERWEIGHT') return t('lt.bearShort');
  return t('lt.neuShort');
}

function horizonTabLabel(
  key: string,
  forecast: LongTermHorizonForecast | undefined,
  locale: 'en' | 'tr',
  t: (k: TranslationKey) => string,
): string {
  if (locale === 'en' && forecast?.horizon_label) return forecast.horizon_label;
  if (key === '20D') return t('lt.h20');
  if (key === '60D') return t('lt.h60');
  if (key === '120D') return t('lt.h120');
  return localizeHorizonLabel(forecast?.horizon_label || key, locale);
}

function horizonBadge(
  key: string,
  forecast: LongTermHorizonForecast | undefined,
  t: (k: TranslationKey, p?: Record<string, string | number>) => string,
): string {
  if (forecast) return t('lt.weeksBadge', { w: forecast.horizon_weeks });
  if (key === '120D') return t('lt.weeksBadge', { w: 26 });
  if (key === '60D') return t('lt.weeksBadge', { w: 12 });
  return t('lt.weeksBadge', { w: 4 });
}

export type LongTermRailTrackKind =
  | 'target_exceeded'
  | 'target_hit'
  | 'on_track'
  | 'direction_hit'
  | 'against'
  | 'flat'
  | 'hold_intact'
  | 'hold_breakout';

export type LongTermRailTrackTone = 'good' | 'bad' | 'hold' | 'copper' | 'neutral';

export interface LongTermRailTracking {
  mode: 'live_vs_forecast' | 'prior_to_current';
  originDate: string | null;
  originPrice: number;
  originTarget: number | null;
  originStance: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
  currentDate: string | null;
  currentPrice: number;
  realizedReturn: number;
  kind: LongTermRailTrackKind;
  tone: LongTermRailTrackTone;
  progressPct: number | null;
}

export function evaluateLongTermRailTracking(params: {
  forecast: LongTermHorizonForecast;
  asOfDate?: string | null;
  livePrice?: number | null;
}): LongTermRailTracking | null {
  const { forecast, asOfDate = null, livePrice = null } = params;
  const refPx = forecast.reference_price;
  const prev = forecast.previous ?? null;

  let mode: 'live_vs_forecast' | 'prior_to_current';
  let originDate: string | null;
  let originPrice: number;
  let originTarget: number | null;
  let originStanceRaw: string;
  let currentDate: string | null;
  let currentPrice: number;
  let bandLow: number | null;
  let bandHigh: number | null;

  if (finite(livePrice) && livePrice > 0 && finite(refPx) && refPx > 0 && Math.abs(livePrice - refPx) >= 0.01) {
    mode = 'live_vs_forecast';
    originDate = asOfDate;
    originPrice = refPx;
    originTarget = finite(forecast.target_price_q50) && forecast.target_price_q50 > 0 ? forecast.target_price_q50 : null;
    originStanceRaw = forecast.stance;
    currentDate = null;
    currentPrice = livePrice;
    bandLow = finite(forecast.price_q25) ? forecast.price_q25 : null;
    bandHigh = finite(forecast.price_q75) ? forecast.price_q75 : null;
  } else if (
    prev != null &&
    finite(prev.reference_price) &&
    prev.reference_price > 0 &&
    finite(refPx) &&
    refPx > 0 &&
    (Math.abs(refPx - prev.reference_price) >= 0.01 || prev.stance.toUpperCase() !== forecast.stance.toUpperCase())
  ) {
    mode = 'prior_to_current';
    originDate = prev.as_of_date ?? null;
    originPrice = prev.reference_price;
    originTarget = finite(prev.target_price_q50) && prev.target_price_q50 > 0 ? prev.target_price_q50 : null;
    originStanceRaw = prev.stance;
    currentDate = asOfDate;
    currentPrice = refPx;
    bandLow = finite(prev.price_q25) ? prev.price_q25 : (finite(forecast.price_q25) ? forecast.price_q25 : null);
    bandHigh = finite(prev.price_q75) ? prev.price_q75 : (finite(forecast.price_q75) ? forecast.price_q75 : null);
  } else {
    return null;
  }

  const normStance = originStanceRaw.toUpperCase();
  const originStance: 'BULLISH' | 'BEARISH' | 'NEUTRAL' =
    normStance === 'BULLISH' || normStance === 'OVERWEIGHT' || normStance === 'STRONG_OVERWEIGHT'
      ? 'BULLISH'
      : normStance === 'BEARISH' || normStance === 'UNDERWEIGHT' || normStance === 'STRONG_UNDERWEIGHT'
        ? 'BEARISH'
        : 'NEUTRAL';

  const realizedReturn = (currentPrice - originPrice) / originPrice;
  let kind: LongTermRailTrackKind;
  let tone: LongTermRailTrackTone;
  let progressPct: number | null = null;

  if (originStance === 'BULLISH' || originStance === 'BEARISH') {
    const dirSign = originStance === 'BULLISH' ? 1 : -1;
    const favorableReturn = realizedReturn * dirSign;
    const targetDelta = originTarget != null ? (originTarget - originPrice) * dirSign : 0;

    if (originTarget != null && targetDelta > 1e-4) {
      const progressRatio = ((currentPrice - originPrice) * dirSign) / targetDelta;
      if (progressRatio >= 1.15) {
        kind = 'target_exceeded';
        tone = 'good';
        progressPct = Math.round(progressRatio * 100);
      } else if (progressRatio >= 1.0) {
        kind = 'target_hit';
        tone = 'good';
        progressPct = 100;
      } else if (progressRatio > 0.05 || favorableReturn > 0.002) {
        kind = 'on_track';
        tone = 'good';
        progressPct = Math.max(1, Math.min(99, Math.round(progressRatio * 100)));
      } else if (favorableReturn < -0.002) {
        kind = 'against';
        tone = 'bad';
        progressPct = 0;
      } else {
        kind = 'flat';
        tone = 'neutral';
        progressPct = 0;
      }
    } else if (favorableReturn > 0.002) {
      kind = 'direction_hit';
      tone = 'good';
    } else if (favorableReturn < -0.002) {
      kind = 'against';
      tone = 'bad';
    } else {
      kind = 'flat';
      tone = 'neutral';
    }
  } else if (bandLow != null && bandHigh != null && currentPrice >= bandLow && currentPrice <= bandHigh) {
    kind = 'hold_intact';
    tone = 'hold';
  } else {
    kind = 'hold_breakout';
    tone = 'copper';
  }

  return {
    mode,
    originDate,
    originPrice,
    originTarget,
    originStance,
    currentDate,
    currentPrice,
    realizedReturn,
    kind,
    tone,
    progressPct,
  };
}

export interface LongTermOutlookPanelProps {
  data?: LongTermOutlookResponse | null;
  commentary?: CommentaryResponse | null;
  livePrice?: number | null;
  isLoading?: boolean;
  isError?: boolean;
  isFetching?: boolean;
  onRefresh?: () => void;
}

export function LongTermOutlookPanel({
  data,
  commentary: _commentary = null,
  livePrice = null,
  isLoading = false,
  isError = false,
  isFetching = false,
  onRefresh,
}: LongTermOutlookPanelProps) {
  const { t, readyLocale, fmt } = usePreferences();
  const formatPrice = (v: number | null | undefined) => (finite(v) ? fmt.price(v, 2) : '—');
  const formatSignedPct = (pctValue: number | null | undefined, digits = 2) => {
    if (!finite(pctValue)) return '—';
    if (Math.abs(pctValue) < 0.005) return fmt.pct(0, digits, { isRatio: false });
    return fmt.pct(pctValue, digits, { signed: true, isRatio: false });
  };
  const formatSignedDecimalReturn = (decimalValue: number | null | undefined, digits = 2) =>
    finite(decimalValue) ? formatSignedPct(decimalValue * 100, digits) : '—';
  const availableHorizons = useMemo(() => {
    const isLtKey = (k: string): k is LongTermHorizonKey =>
      k === '20D' || k === '60D' || k === '120D';
    const keys = (data?.available_horizons ?? []).filter(isLtKey);
    if (keys.length > 0) return keys;
    const dictKeys = Object.keys(data?.horizons ?? {}).filter(isLtKey);
    return dictKeys.length > 0 ? dictKeys : (['20D', '60D', '120D'] as LongTermHorizonKey[]);
  }, [data?.available_horizons, data?.horizons]);

  const preferredDefault: LongTermHorizonKey =
    data?.default_horizon &&
    (availableHorizons as string[]).includes(data.default_horizon)
      ? (data.default_horizon as LongTermHorizonKey)
      : availableHorizons.includes('60D')
        ? '60D'
        : availableHorizons[0] ?? '20D';

  const [selectedHorizon, setSelectedHorizon] = useState<LongTermHorizonKey | null>(null);

  const activeHorizonKey: LongTermHorizonKey =
    selectedHorizon && availableHorizons.includes(selectedHorizon)
      ? selectedHorizon
      : preferredDefault;

  const horizonOptions: readonly SegmentedTabOption<LongTermHorizonKey>[] = useMemo(
    () =>
      availableHorizons.map((key) => {
        const forecast = data?.horizons?.[key];
        return {
          value: key,
          label: horizonTabLabel(key, forecast, readyLocale, t),
          badge: horizonBadge(key, forecast, t),
        };
      }),
    [availableHorizons, data?.horizons, readyLocale, t],
  );

  const activeForecast = data?.horizons?.[activeHorizonKey] ?? null;
  const activeValidation = data?.validation?.[activeHorizonKey] ?? null;

  const orderedPillars = useMemo(() => {
    const pillarsMap = data?.macro_scorecard?.pillars;
    if (!pillarsMap) return [];
    const seen = new Set<string>();
    const list: LongTermMacroPillar[] = [];
    for (const key of CANONICAL_PILLAR_ORDER) {
      const p = pillarsMap[key];
      if (p) {
        list.push(p);
        seen.add(key);
      }
    }
    for (const [key, p] of Object.entries(pillarsMap)) {
      if (!seen.has(key) && p) list.push(p);
    }
    return list;
  }, [data?.macro_scorecard?.pillars]);

  if (isLoading && !data) {
    return (
      <ViewState
        kind="loading"
        title={t('lt.loadingTitle')}
        description={t('lt.loadingDesc')}
        compact
      />
    );
  }

  if (isError && !data) {
    return (
      <ViewState
        kind="error"
        title={t('lt.errorTitle')}
        description={t('lt.errorDesc')}
        action={onRefresh ? <RefreshButton onClick={onRefresh} busy={isFetching} label={t('common.tryAgain')} /> : undefined}
        compact
      />
    );
  }

  if (!data || data.status === 'unavailable' || !activeForecast) {
    return (
      <ViewState
        kind="empty"
        title={t('lt.emptyTitle')}
        description={localizeLongTermMessage(data?.message, readyLocale, t)}
        action={onRefresh ? <RefreshButton onClick={onRefresh} busy={isFetching} label={t('lt.checkSnapshot')} /> : undefined}
        compact
      />
    );
  }

  const stanceRaw = activeForecast.institutional_rating ?? activeForecast.stance;
  const stance = { ...stanceTone(stanceRaw), label: localizeStance(stanceRaw || 'NEUTRAL', readyLocale, t) };
  const comp = activeForecast.components;
  const neuralReturn = comp.tabm_quantile_return ?? comp.mlp_plr_return;
  const secondTreeReturn = comp.lgbm_quantile_return ?? comp.xgboost_return;
  const hasTreeLeg = finite(comp.catboost_return) || finite(secondTreeReturn);
  const hasCommitteeBreakdown = finite(neuralReturn) && hasTreeLeg;
  const activeTreeReturn =
    finite(comp.catboost_return) && finite(secondTreeReturn)
      ? 0.5 * ((comp.catboost_return as number) + (secondTreeReturn as number))
      : finite(secondTreeReturn)
        ? secondTreeReturn
        : comp.catboost_return;
  const activeTreeLabel =
    finite(comp.catboost_return) && finite(secondTreeReturn)
      ? 'Quantile GBDT'
      : finite(secondTreeReturn)
        ? 'LightGBM-Q'
        : 'CatBoost-MQ';
  const neuralWeight = comp.tabm_weight ?? comp.mlp_weight ?? 0.45;
  const isTabmCcc =
    comp.sign_magnitude_weight != null ||
    comp.consensus_agreement != null ||
    data.model_version === 'lt_committee_v3' ||
    data.model_version === 'lt_committee_v4' ||
    data.model_version === 'lt_committee_v5';
  const hasActiveSignMag =
    comp.sign_magnitude_weight != null &&
    comp.sign_magnitude_weight > 0.005 &&
    finite(comp.sign_magnitude_return);
  const moveToneClass =
    Math.abs(activeForecast.expected_return_pct) < 0.005
      ? 'cm-tone-neutral'
      : activeForecast.expected_return_pct > 0
        ? 'cm-tone-good'
        : 'cm-tone-bad';

  const probSum = activeForecast.prob_bullish + activeForecast.prob_neutral + activeForecast.prob_bearish;
  const normScale = probSum > 0 ? 100 / probSum : 0;
  const bullPct = probSum > 0 ? activeForecast.prob_bullish * normScale : 33.4;
  const neuPct = probSum > 0 ? activeForecast.prob_neutral * normScale : 33.3;
  const bearPct = probSum > 0 ? activeForecast.prob_bearish * normScale : 33.3;

  const isRegimeMode =
    activeForecast.display_mode === 'regime_valuation' ||
    (activeForecast.display_mode == null &&
      (activeHorizonKey === '120D' ||
        activeValidation?.quality_gate_passed === false ||
        (activeValidation != null &&
          (activeValidation.mae_vs_naive_zero > 1.08 ||
            (activeValidation.multi_offset_net_sharpe_4bp ??
              activeValidation.sized_sharpe_ratio ??
              activeValidation.sharpe_ratio) <= 0 ||
            (finite(activeValidation.magnitude_ratio) && activeValidation.magnitude_ratio < 0.08)))));
  const valRaw =
    activeForecast.valuation_regime ??
    (activeForecast.stance === 'BULLISH'
      ? 'UNDERVALUED'
      : activeForecast.stance === 'BEARISH'
        ? 'OVERVALUED'
        : 'FAIR_VALUE');
  const valuationLabel = localizeValuationRegime(valRaw, readyLocale, t);
  const isBearish = activeForecast.stance === 'BEARISH';
  const isBullish = activeForecast.stance === 'BULLISH';
  const isActiveSignal = (activeForecast.signal_active ?? (isBullish || isBearish)) && (isBullish || isBearish);
  const ladderMode: 'bull' | 'bear' | 'hold' = isActiveSignal ? (isBullish ? 'bull' : 'bear') : 'hold';
  const hasScenarioZone =
    isActiveSignal &&
    finite(activeForecast.scenario_mid_price) &&
    finite(activeForecast.scenario_target_price) &&
    finite(activeForecast.scenario_mid_return) &&
    finite(activeForecast.scenario_target_return);
  const zoneStartPrice = hasScenarioZone
    ? activeForecast.scenario_mid_price!
    : isBullish
      ? (activeForecast.target_price_q50 + activeForecast.price_q75) / 2
      : (activeForecast.target_price_q50 + activeForecast.price_q25) / 2;
  const zoneEndPrice = hasScenarioZone
    ? activeForecast.scenario_target_price!
    : isBullish
      ? activeForecast.price_q75
      : activeForecast.price_q25;
  const zoneStartRet = hasScenarioZone
    ? activeForecast.scenario_mid_return!
    : isBullish
      ? (activeForecast.expected_return + activeForecast.return_q75) / 2
      : (activeForecast.expected_return + activeForecast.return_q25) / 2;
  const zoneEndRet = hasScenarioZone
    ? activeForecast.scenario_target_return!
    : isBullish
      ? activeForecast.return_q75
      : activeForecast.return_q25;
  const invPrice = finite(activeForecast.invalidation_price)
    ? activeForecast.invalidation_price
    : isBullish
      ? activeForecast.price_q25
      : isBearish
        ? activeForecast.price_q75
        : null;
  const zoneToneClass = isBullish ? 'cm-tone-good' : 'cm-tone-bad';

  const prevState = activeForecast.previous ?? null;
  const hasPrevAnchor =
    prevState != null &&
    finite(prevState.reference_price) &&
    prevState.reference_price > 0;
  const prevSpotDelta = hasPrevAnchor
    ? Math.abs(prevState!.reference_price - activeForecast.reference_price)
    : 0;
  const trackOutcome = evaluateLongTermRailTracking({
    forecast: activeForecast,
    asOfDate: data.as_of_date ?? null,
    livePrice,
  });
  const showGhostTrail = trackOutcome?.mode === 'prior_to_current' && hasPrevAnchor && prevSpotDelta >= 0.02;
  const showLiveTrail = trackOutcome?.mode === 'live_vs_forecast';
  const currentShortDate = data.as_of_date ? fmt.utcDate(data.as_of_date, true) : null;
  const prevShortDate = prevState?.as_of_date ? fmt.utcDate(prevState.as_of_date, true) : null;

  // Number-line 3-Zone Price Ladder: Negative/Bear (-) left -> Hold/Balance (0) center -> Positive/Bull (+) right
  const q25 = activeForecast.price_q25;
  const q50 = activeForecast.target_price_q50;
  const q75 = activeForecast.price_q75;
  const spotPx = activeForecast.reference_price;
  const domainPoints = [
    q25,
    q50,
    q75,
    spotPx,
    ...(showGhostTrail ? [prevState!.reference_price] : []),
    ...(showLiveTrail ? [trackOutcome.currentPrice] : []),
  ].filter(finite);
  const rawMin = domainPoints.length ? Math.min(...domainPoints) : spotPx * 0.9;
  const rawMax = domainPoints.length ? Math.max(...domainPoints) : spotPx * 1.1;
  const rawSpan = Math.max(rawMax - rawMin, Math.max(spotPx, 1) * 0.04);
  const scaleMin = rawMin - rawSpan * 0.1;
  const scaleMax = rawMax + rawSpan * 0.1;
  const scaleSpan = Math.max(scaleMax - scaleMin, 1e-4);

  const hasBackendBalance =
    finite(activeForecast.balance_band_low) &&
    finite(activeForecast.balance_band_high) &&
    activeForecast.balance_band_low < activeForecast.balance_band_high;
  let balLow: number;
  let balHigh: number;
  if (hasBackendBalance) {
    balLow = activeForecast.balance_band_low!;
    balHigh = activeForecast.balance_band_high!;
  } else {
    const sigmaH =
      finite(comp.horizon_vol) && comp.horizon_vol > 0
        ? comp.horizon_vol
        : Math.max(activeForecast.regime_threshold_pct / 50, 0.04);
    const baseHalf = spotPx * Math.max(0.012, Math.min(0.28 * sigmaH, 0.055));
    balLow = Math.max(q25, spotPx - baseHalf);
    balHigh = Math.min(q75, spotPx + baseHalf);
    const minVisualGap = scaleSpan * 0.05;
    if (isBearish && q50 < spotPx) {
      balLow = Math.max(
        q50 + Math.min(minVisualGap, (spotPx - q50) * 0.35),
        Math.min(balLow, spotPx - (spotPx - q50) * 0.35),
      );
    } else if (isBullish && q50 > spotPx) {
      balHigh = Math.min(
        q50 - Math.min(minVisualGap, (q50 - spotPx) * 0.35),
        Math.max(balHigh, spotPx + (q50 - spotPx) * 0.35),
      );
    } else if (!isActiveSignal) {
      const pad = scaleSpan * 0.045;
      balLow = Math.min(balLow, Math.min(spotPx, q50) - pad);
      balHigh = Math.max(balHigh, Math.max(spotPx, q50) + pad);
    }
  }
  const zoneBearEndPct = Math.max(14, Math.min(62, positionOnRange(balLow, scaleMin, scaleMax)));
  const zoneBalEndPct = Math.max(zoneBearEndPct + 20, Math.min(86, positionOnRange(balHigh, scaleMin, scaleMax)));
  const bearWidthPct = zoneBearEndPct;
  const balWidthPct = zoneBalEndPct - zoneBearEndPct;
  const bullWidthPct = Math.max(10, 100 - zoneBalEndPct);

  const spotPinPct = positionOnRange(spotPx, scaleMin, scaleMax);
  const targetPinPct = positionOnRange(q50, scaleMin, scaleMax);
  const ghostPinPct = showGhostTrail ? positionOnRange(prevState!.reference_price, scaleMin, scaleMax) : null;
  const livePinPct = showLiveTrail ? positionOnRange(trackOutcome.currentPrice, scaleMin, scaleMax) : null;
  const bridgeLeftPct = Math.min(spotPinPct, targetPinPct);
  const bridgeWidthPct = Math.abs(targetPinPct - spotPinPct);
  const showGhostLabel = ghostPinPct !== null && Math.abs(ghostPinPct - targetPinPct) >= 22;
  const showLiveLabel = livePinPct !== null && Math.abs(livePinPct - targetPinPct) >= 22;

  const trackStatusMeta = (() => {
    if (!trackOutcome) return null;
    const originShort = trackOutcome.originDate ? fmt.utcDate(trackOutcome.originDate, true) : t('lt.prevPin');
    const originStanceShort = shortStanceLabel(trackOutcome.originStance, t);
    const realizedPctText = formatSignedDecimalReturn(trackOutcome.realizedReturn, 1);
    const currentPrefix = trackOutcome.mode === 'live_vs_forecast' ? `${t('lt.livePin')} ` : '';
    let glyph: string;
    let label: string;
    switch (trackOutcome.kind) {
      case 'target_exceeded':
        glyph = '✓';
        label = t('lt.trackTargetExceeded');
        break;
      case 'target_hit':
        glyph = '✓';
        label = t('lt.trackTargetHit');
        break;
      case 'on_track':
        glyph = '✓';
        label = t('lt.trackOnTrack', { rate: fmt.int(trackOutcome.progressPct ?? 0) });
        break;
      case 'direction_hit':
        glyph = '✓';
        label = t('lt.trackDirectionHit');
        break;
      case 'against':
        glyph = '✕';
        label = t('lt.trackAgainst');
        break;
      case 'hold_intact':
        glyph = '✓';
        label = t('lt.trackHoldIntact');
        break;
      case 'hold_breakout':
        glyph = '↗';
        label = t('lt.trackHoldBreakout');
        break;
      default:
        glyph = '•';
        label = t('lt.trackFlat');
    }
    const targetBit = trackOutcome.originTarget != null ? ` (${t('lt.targetPin')} ${formatPrice(trackOutcome.originTarget)})` : '';
    return {
      leftText: `${originShort} ${originStanceShort} ${formatPrice(trackOutcome.originPrice)} → ${currentPrefix}${formatPrice(trackOutcome.currentPrice)}`,
      rightText: `${glyph} ${realizedPctText} · ${label}`,
      tooltip: `${originShort} ${originStanceShort} ${formatPrice(trackOutcome.originPrice)}${targetBit} → ${currentPrefix}${formatPrice(trackOutcome.currentPrice)} (${realizedPctText})`,
    };
  })();

  const pillarsWithMetrics = orderedPillars.filter((pillar) => pillar.metrics && pillar.metrics.length > 0);
  const hasRightTables = pillarsWithMetrics.length > 0 || activeForecast.key_drivers.length > 0;

  return (
    <div className="cm-macro-shell" data-testid="long-term-outlook-panel">
      {/* Top Structural Selector Bar (1px bottom hairline) */}
      <div className="cm-lt-topbar">
        <SegmentedTabs
          value={activeHorizonKey}
          onChange={setSelectedHorizon}
          options={horizonOptions}
          ariaLabel={t('lt.horizonAria')}
          size="sm"
          variant="underline"
        />

        {activeValidation ? (
          <div className="cm-lt-proof cm-tabular" data-testid="long-term-validation-badge">
            <span className="cm-lt-proof__badge">
              <ShieldCheck size={13} aria-hidden="true" />
              <span>{t('lt.backtested')}</span>
            </span>
            <span>
              {t('lt.accuracy')} <strong>{fmt.pct(activeValidation.directional_accuracy, 1)}</strong>
            </span>
            {finite(activeValidation.scenario_profit_factor) ? (
              <span>
                {t('lt.profitFactor')}{' '}
                <strong className={activeValidation.scenario_profit_factor >= 1.3 ? 'cm-tone-good' : ''}>
                  {fmt.num(activeValidation.scenario_profit_factor, 2)}
                </strong>
              </span>
            ) : (
              <span>
                {finite(activeValidation.multi_offset_net_sharpe_4bp) ? t('lt.netSharpe4bp') : 'Sharpe'}{' '}
                <strong
                  className={
                    (activeValidation.multi_offset_net_sharpe_4bp ?? activeValidation.sharpe_ratio) >= 0
                      ? 'cm-tone-good'
                      : 'cm-tone-bad'
                  }
                >
                  {fmt.num(activeValidation.multi_offset_net_sharpe_4bp ?? activeValidation.sharpe_ratio, 2)}
                </strong>
              </span>
            )}
            <span>
              {t('lt.band80')} <strong>{fmt.pct(activeValidation.pi80_coverage, 0)}</strong>
            </span>
          </div>
        ) : (
          <span className="cm-muted-note">{t('lt.backtestPending')}</span>
        )}
      </div>

      {/* Structural Summary Band (borderless hairline strip) */}
      <div className="cm-macro-summary">
        <div className="cm-macro-summary__lead">
          <div className="cm-lt-kicker">
            <span>
              {isRegimeMode
                ? t('lt.regimeTitle', { horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t) })
                : isActiveSignal
                  ? t(isBullish ? 'lt.bullTargetTitle' : 'lt.bearTargetTitle', { horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t) })
                  : t('lt.holdZoneTitle', { horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t) })}
            </span>
            {isRegimeMode && activeHorizonKey !== '120D' && (
              <span className="cm-tone-copper normal-case tracking-normal">· {t('lt.regimeOnly')}</span>
            )}
            {activeForecast.target_date && (
              <span className="normal-case tracking-normal cm-font-mono">· {t('lt.target')} {activeForecast.target_date}</span>
            )}
          </div>

          {isRegimeMode ? (
            <div className="cm-macro-headline-row">
              <span className={clsx('cm-lt-headline cm-display-serif', stance.textClass)} data-testid="lt-valuation-regime">
                {valuationLabel}
              </span>
              {isActiveSignal ? (
                <span className={clsx('cm-macro-zone-sub cm-tabular', zoneToneClass)} data-testid="lt-scenario-zone">
                  {formatPrice(zoneStartPrice)} – {formatPrice(zoneEndPrice)} ({formatSignedDecimalReturn(zoneStartRet)} {t('common.to')}{' '}
                  {formatSignedDecimalReturn(zoneEndRet)})
                </span>
              ) : (
                <span className="cm-macro-zone-sub cm-tabular" data-testid="lt-hold-zone">
                  {t('lt.holdZone')} {formatPrice(activeForecast.price_q25)} – {formatPrice(activeForecast.price_q75)}
                </span>
              )}
            </div>
          ) : isActiveSignal ? (
            <div className="cm-macro-headline-row" data-testid="lt-scenario-zone">
              <span className={clsx('cm-lt-headline cm-tabular', zoneToneClass)}>
                {formatPrice(zoneStartPrice)} – {formatPrice(zoneEndPrice)}
              </span>
              <span className={clsx('cm-macro-zone-sub cm-tabular', zoneToneClass)}>
                {formatSignedDecimalReturn(zoneStartRet)} {t('common.to')} {formatSignedDecimalReturn(zoneEndRet)}
              </span>
            </div>
          ) : (
            <div className="cm-macro-headline-row" data-testid="lt-hold-zone">
              <span className="cm-lt-headline cm-display-serif">{t('lt.holdZone')}</span>
              <span className="cm-macro-zone-sub cm-tabular">
                {formatPrice(activeForecast.price_q25)} – {formatPrice(activeForecast.price_q75)}
              </span>
            </div>
          )}

          <div className="cm-lt-origin-row cm-tabular">
            <span
              className="cm-lt-origin-badge"
              data-testid="lt-origin-anchor"
              title={data.as_of_date ? `${t('lt.originAnchor')} ${formatPrice(activeForecast.reference_price)} (${data.as_of_date})` : undefined}
            >
              <span>{t('lt.originAnchor')}</span>
              <strong>{formatPrice(activeForecast.reference_price)}</strong>
              {currentShortDate && <span className="cm-lt-origin-badge__date">({currentShortDate})</span>}
            </span>
          </div>

          <div className="cm-lt-subline cm-tabular">
            <span>
              {t('lt.median')}{' '}
              <strong className={moveToneClass} data-testid="lt-target-price">
                {formatPrice(activeForecast.target_price_q50)}
              </strong>{' '}
              (<span className={moveToneClass} data-testid="lt-expected-move">
                {formatSignedPct(activeForecast.expected_return_pct)}
              </span>)
            </span>
            {isActiveSignal && invPrice != null ? (
              <span>· {t('lt.invalidation')} {formatPrice(invPrice)}</span>
            ) : (
              <span>· {t('lt.noClearEdge')}</span>
            )}
          </div>
        </div>

        <div className="cm-macro-summary__range">
          <div
            className="cm-lt-ladder"
            data-testid="lt-price-ladder"
            role="img"
            aria-label={t('lt.ladderAria', {
              horizon: horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t),
              target: formatPrice(q50),
              spot: formatPrice(spotPx),
            })}
          >
            <div className="cm-lt-ladder__track" aria-hidden="true">
              {/* Top Pin Lane: pure geometry (colors, trail, bridge, dots) — zero text inside */}
              <div className="cm-lt-ladder__pin-lane">
                <div className="cm-lt-ladder__zones">
                  <div className="cm-lt-ladder__zone cm-lt-ladder__zone--bear" style={{ width: `${bearWidthPct.toFixed(1)}%` }} />
                  <div className="cm-lt-ladder__zone cm-lt-ladder__zone--balance" style={{ width: `${balWidthPct.toFixed(1)}%` }} />
                  <div className="cm-lt-ladder__zone cm-lt-ladder__zone--bull" style={{ width: `${bullWidthPct.toFixed(1)}%` }} />
                </div>

                {ghostPinPct !== null && prevState && trackOutcome && (
                  <>
                    <div
                      className={clsx('cm-lt-ladder__ghost-trail', `is-${trackOutcome.tone}`)}
                      style={{
                        left: `${Math.min(ghostPinPct, spotPinPct).toFixed(2)}%`,
                        width: `${Math.abs(spotPinPct - ghostPinPct).toFixed(2)}%`,
                      }}
                    />
                    <div
                      className="cm-lt-ladder__pin cm-lt-ladder__pin--ghost"
                      style={{ left: `${ghostPinPct.toFixed(2)}%` }}
                      data-testid="lt-ghost-pin"
                      title={`${prevShortDate ?? t('lt.prevPin')}: ${formatPrice(prevState.reference_price)}${prevState.as_of_date ? ` (${prevState.as_of_date})` : ''}`}
                    >
                      <div className={clsx('cm-lt-ladder__ghost-dot', `is-${trackOutcome.tone}`)} />
                    </div>
                  </>
                )}

                {livePinPct !== null && trackOutcome && (
                  <>
                    <div
                      className={clsx('cm-lt-ladder__ghost-trail', `is-${trackOutcome.tone}`)}
                      style={{
                        left: `${Math.min(livePinPct, spotPinPct).toFixed(2)}%`,
                        width: `${Math.abs(livePinPct - spotPinPct).toFixed(2)}%`,
                      }}
                    />
                    <div
                      className="cm-lt-ladder__pin cm-lt-ladder__pin--ghost"
                      style={{ left: `${livePinPct.toFixed(2)}%` }}
                      data-testid="lt-live-pin"
                      title={`${t('lt.livePin')}: ${formatPrice(trackOutcome.currentPrice)}`}
                    >
                      <div className={clsx('cm-lt-ladder__live-dot', `is-${trackOutcome.tone}`)} />
                    </div>
                  </>
                )}

                {bridgeWidthPct >= 1 && (
                  <div
                    className={clsx('cm-lt-ladder__bridge', `cm-lt-ladder__bridge--${ladderMode}`)}
                    style={{
                      left: `${bridgeLeftPct.toFixed(2)}%`,
                      width: `${bridgeWidthPct.toFixed(2)}%`,
                    }}
                  />
                )}

                <div
                  className="cm-lt-ladder__pin cm-lt-ladder__pin--target"
                  style={{ left: `${targetPinPct.toFixed(2)}%` }}
                >
                  <div className="cm-lt-ladder__target-diamond" />
                </div>

                <div
                  className="cm-lt-ladder__pin cm-lt-ladder__pin--spot"
                  style={{ left: `${spotPinPct.toFixed(2)}%` }}
                  title={`${t('lt.originAnchor')} ${formatPrice(spotPx)}${data.as_of_date ? ` (${data.as_of_date})` : ''}`}
                >
                  <div className={clsx('cm-lt-ladder__spot-dot', `cm-lt-ladder__spot-dot--${ladderMode}`)} />
                  <span
                    className={clsx(
                      'cm-lt-ladder__pin-label cm-lt-ladder__pin-label--spot cm-tabular',
                      `is-${ladderMode}`,
                      pinEdgeClass(spotPinPct),
                    )}
                  >
                    {t('lt.originPin')} {formatPrice(spotPx)}
                  </span>
                </div>
              </div>

              {/* Bottom Label Lane: proportional zone labels (- -> 0 -> +) separated from pin geometry */}
              <div className={clsx('cm-lt-ladder__label-lane', trackStatusMeta && 'has-status-lane')}>
                <div className="cm-lt-ladder__zone-label cm-lt-ladder__zone-label--bear" style={{ width: `${bearWidthPct.toFixed(1)}%` }}>
                  {bearWidthPct >= 20 ? t('lt.zoneBear') : null}
                </div>
                <div className="cm-lt-ladder__zone-label cm-lt-ladder__zone-label--balance" style={{ width: `${balWidthPct.toFixed(1)}%` }}>
                  {balWidthPct >= 20 ? t('lt.zoneBalance') : null}
                </div>
                <div className="cm-lt-ladder__zone-label cm-lt-ladder__zone-label--bull" style={{ width: `${bullWidthPct.toFixed(1)}%` }}>
                  {bullWidthPct >= 20 ? t('lt.zoneBull') : null}
                </div>
              </div>

              {/* Fused 3rd lane: forecast-day vs current-state outcome & target progress inside the rail */}
              {trackOutcome && trackStatusMeta && (
                <div
                  className={clsx('cm-lt-ladder__status-lane', `is-${trackOutcome.tone}`, 'cm-tabular')}
                  data-testid="lt-rail-track-status"
                  data-tone={trackOutcome.tone}
                  title={trackStatusMeta.tooltip}
                >
                  <span>{trackStatusMeta.leftText}</span>
                  <strong>{trackStatusMeta.rightText}</strong>
                </div>
              )}

              {/* Lower price callouts anchored cleanly underneath the rail lanes */}
              {ghostPinPct !== null && prevState && showGhostLabel && (
                <span
                  className={clsx('cm-lt-ladder__callout cm-lt-ladder__callout--ghost cm-tabular', pinEdgeClass(ghostPinPct))}
                  style={{ left: `${ghostPinPct.toFixed(2)}%` }}
                >
                  {prevShortDate ?? t('lt.prevPin')} ({shortStanceLabel(prevState.stance, t)}) {formatPrice(prevState.reference_price)}
                </span>
              )}
              {livePinPct !== null && trackOutcome && showLiveLabel && (
                <span
                  className={clsx('cm-lt-ladder__callout cm-lt-ladder__callout--ghost cm-tabular', pinEdgeClass(livePinPct))}
                  style={{ left: `${livePinPct.toFixed(2)}%` }}
                >
                  {t('lt.livePin')} {formatPrice(trackOutcome.currentPrice)}
                </span>
              )}
              <span
                className={clsx('cm-lt-ladder__callout cm-lt-ladder__callout--target cm-tabular', pinEdgeClass(targetPinPct))}
                style={{ left: `${targetPinPct.toFixed(2)}%` }}
              >
                {t('lt.targetPin')} {formatPrice(q50)}
              </span>
            </div>
          </div>

          <div className="cm-lt-ladder__anchors cm-tabular">
            <div className="cm-lt-ladder__anchor">
              <small>{isBearish ? t('lt.bearTarget') : isBullish ? t('lt.invUpper') : t('lt.coreLow')}</small>
              <strong className="cm-tone-bad">{formatPrice(q25)}</strong>
              <small>{formatSignedDecimalReturn(activeForecast.return_q25)}</small>
            </div>
            <div className="cm-lt-ladder__anchor cm-lt-ladder__anchor--center">
              <small>{t('lt.balanceBand')}</small>
              <strong>{formatPrice(balLow)} – {formatPrice(balHigh)}</strong>
            </div>
            <div className="cm-lt-ladder__anchor cm-lt-ladder__anchor--high">
              <small>{isBullish ? t('lt.bullTarget') : isBearish ? t('lt.invUpper') : t('lt.coreHigh')}</small>
              <strong className="cm-tone-good">{formatPrice(q75)}</strong>
              <small>{formatSignedDecimalReturn(activeForecast.return_q75)}</small>
            </div>
          </div>
          {(activeForecast.invalidation_spec || activeForecast.invalidation_trigger) && (() => {
            const spec = activeForecast.invalidation_spec ?? null;
            const invBear = spec
              ? spec.mode === 'bear_invalidation'
              : (isBearish || (activeForecast.stance === 'NEUTRAL' && valRaw === 'OVERVALUED'));
            const invBull = spec
              ? spec.mode === 'bull_invalidation'
              : (isBullish || (activeForecast.stance === 'NEUTRAL' && valRaw === 'UNDERVALUED'));
            let driverLabel: string;
            let q25Text: string;
            let q75Text: string;
            let q25RetText: string;
            let q75RetText: string;
            if (spec) {
              driverLabel = spec.driver_label
                ? localizeLongTermDriverLabel(spec.driver_feature ?? null, spec.driver_label, readyLocale)
                : t('lt.invMacroFallback');
              q25Text = formatPrice(invBull ? (spec.trigger_price ?? activeForecast.price_q25) : (spec.price_low ?? activeForecast.price_q25));
              q75Text = formatPrice(invBear ? (spec.trigger_price ?? activeForecast.price_q75) : (spec.price_high ?? activeForecast.price_q75));
              q25RetText = formatSignedDecimalReturn(invBull ? (spec.trigger_return ?? activeForecast.return_q25) : (spec.return_low ?? activeForecast.return_q25), 1);
              q75RetText = formatSignedDecimalReturn(invBear ? (spec.trigger_return ?? activeForecast.return_q75) : (spec.return_high ?? activeForecast.return_q75), 1);
            } else {
              const alignedDir = invBear ? 'BEARISH' : invBull ? 'BULLISH' : null;
              const drivers = activeForecast.key_drivers ?? [];
              const rawInv = (activeForecast.invalidation_trigger ?? '').trim();
              const extractedDriver =
                rawInv.match(/or if (.+?) (?:turns supportive|weakens)\.?$/i)?.[1]?.trim() ??
                rawInv.match(/or decisive shift in (.+?)\.?$/i)?.[1]?.trim() ??
                null;
              const matchedByLabel = extractedDriver
                ? drivers.find((d) => d.label.toLowerCase() === extractedDriver.toLowerCase())
                : undefined;
              const primaryDriver =
                matchedByLabel ??
                (!extractedDriver
                  ? (alignedDir ? drivers.find((d) => d.direction === alignedDir) : undefined) ?? drivers[0] ?? null
                  : null);
              driverLabel = primaryDriver
                ? localizeLongTermDriverLabel(primaryDriver.feature, primaryDriver.label, readyLocale)
                : extractedDriver
                  ? localizeLongTermDriverLabel(null, extractedDriver, readyLocale)
                  : t('lt.invMacroFallback');
              q25Text = formatPrice(activeForecast.price_q25);
              q75Text = formatPrice(activeForecast.price_q75);
              q25RetText = formatSignedDecimalReturn(activeForecast.return_q25, 1);
              q75RetText = formatSignedDecimalReturn(activeForecast.return_q75, 1);
            }
            const isTr = readyLocale === 'tr';
            return (
              <div
                className={clsx(
                  'cm-radar-strip cm-macro-invalidation cm-tabular',
                  invBear
                    ? 'cm-macro-invalidation--bear'
                    : invBull
                      ? 'cm-macro-invalidation--bull'
                      : 'cm-macro-invalidation--neutral',
                )}
                data-testid="lt-invalidation-trigger"
              >
                <div className="cm-macro-invalidation__head">
                  <span
                    className={clsx(
                      'cm-radar-badge',
                      invBear || invBull ? 'cm-radar-badge--active' : 'cm-radar-badge--watch',
                    )}
                  >
                    {invBear || invBull ? t('lt.invBadgeInvalidation') : t('lt.invBadgeBreakout')}
                  </span>{' '}
                  <span className="cm-radar-strip__window cm-tabular">
                    {horizonTabLabel(activeHorizonKey, activeForecast, readyLocale, t)}
                  </span>
                </div>
                <p className="cm-radar-strip__body cm-macro-invalidation__body">
                  {invBear ? (
                    isTr ? (
                      <>
                        <strong>{q75Text} üstü ({q75RetText})</strong> veya <strong>{driverLabel}</strong> destekleyiciye dönerse.
                      </>
                    ) : (
                      <>
                        <strong>Above {q75Text} ({q75RetText})</strong> or if <strong>{driverLabel}</strong> turns supportive.
                      </>
                    )
                  ) : invBull ? (
                    isTr ? (
                      <>
                        <strong>{q25Text} altı ({q25RetText})</strong> veya <strong>{driverLabel}</strong> zayıflarsa.
                      </>
                    ) : (
                      <>
                        <strong>Below {q25Text} ({q25RetText})</strong> or if <strong>{driverLabel}</strong> weakens.
                      </>
                    )
                  ) : isTr ? (
                    <>
                      <strong>{q25Text}–{q75Text}</strong> dışına kırılım veya <strong>{driverLabel}</strong> tarafında net yön.
                    </>
                  ) : (
                    <>
                      Breakout outside <strong>{q25Text}–{q75Text}</strong> or decisive shift in <strong>{driverLabel}</strong>.
                    </>
                  )}
                </p>
              </div>
            );
          })()}
        </div>

        <div className="cm-macro-summary__odds">
          <div className="cm-macro-rating-row">
            <span className={clsx('cm-consensus-readout', stance.textClass)} data-testid="lt-stance-readout">
              <span aria-hidden="true">{stance.glyph}</span>
              <span>{stance.label}</span>
            </span>
            <span className="cm-macro-edge-cue" data-testid="lt-edge-cue">
              {stance.isNeutral ? t('lt.noClearEdge') : t('lt.activeSetup')}
            </span>
          </div>

          <div
            className="cm-tactical-prob-bar"
            role="img"
            aria-label={t('lt.oddsAria', {
              bull: fmt.int(Math.round(bullPct)),
              neu: fmt.int(Math.round(neuPct)),
              bear: fmt.int(Math.round(bearPct)),
            })}
          >
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--bull" style={{ flexGrow: Math.max(0.01, bullPct) }} />
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--flat" style={{ flexGrow: Math.max(0.01, neuPct) }} />
            <span className="cm-tactical-prob-seg cm-tactical-prob-seg--bear" style={{ flexGrow: Math.max(0.01, bearPct) }} />
          </div>

          <div className="cm-macro-odds-meta cm-tabular">
            <span className="cm-tone-good">{t('lt.bullShort')} {fmt.pct(bullPct, 0, { isRatio: false })}</span>
            <span className="cm-tone-copper">{t('lt.neuShort')} {fmt.pct(neuPct, 0, { isRatio: false })}</span>
            <span className="cm-tone-bad">{t('lt.bearShort')} {fmt.pct(bearPct, 0, { isRatio: false })}</span>
          </div>

          <div className="cm-macro-conviction cm-tabular" data-testid="lt-conviction-readout">
            {t('lt.conviction', { label: fmt.upper(localizeConvictionLabel(activeForecast.conviction_label, readyLocale, t)) })} · {fmt.pct(activeForecast.conviction, 0)}
            <small> · ±{fmt.pct(activeForecast.regime_threshold_pct, 1, { isRatio: false })} {t('lt.band')}</small>
          </div>
        </div>
      </div>

      {/* Middle 55% / 45% Split separated by ONE vertical 1px hairline */}
      <div className="cm-macro-split" data-testid="long-term-macro-scorecard">
        <div className="cm-macro-split__left">
          <CopperRadarCard
            scorecard={data.macro_scorecard}
            horizonForecast={activeForecast}
            horizonKey={activeHorizonKey}
          />
        </div>

        <div className="cm-macro-split__right">
          <div className="cm-macro-tables-head">
            <span className="cm-radar-card__eyebrow">{t('lt.macroBackdrop')}</span>
            <h3>{t('lt.fundamentalIndicators')}</h3>
          </div>

          {hasRightTables ? (
            <div className="cm-macro-tables-stack">
              {pillarsWithMetrics.map((pillar) => {
                const pMeta = stanceTone(pillar.stance);
                const pLabel = localizePillarLabel(pillar.key, pillar.label, readyLocale, t);
                return (
                  <div key={pillar.key} className="cm-macro-table-group">
                    <div className="cm-macro-table-group__head">
                      <span>{pLabel}</span>
                      <span className={clsx('cm-tabular', pMeta.textClass)}>
                        {pMeta.glyph} {fmt.int(Math.round(pillar.score_pct))}/100
                      </span>
                    </div>
                    <table className="cm-hairline-table">
                      <caption className="sr-only">{t('lt.metricsCaption', { label: pLabel })}</caption>
                      <tbody>
                        {pillar.metrics.map((metric) => {
                          const mTone = stanceTone(metric.signal);
                          return (
                            <tr key={metric.name}>
                              <th scope="row">{localizeScorecardMetricName(metric.name, readyLocale)}</th>
                              <td className="cm-tabular">{metric.formatted_value}</td>
                              <td className={clsx('cm-hairline-table__sig', mTone.textClass)}>
                                <span aria-hidden="true">{mTone.glyph}</span> {localizeStance(metric.signal, readyLocale, t)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                );
              })}

              {activeForecast.key_drivers.length > 0 && (
                <div className="cm-macro-table-group">
                  <div className="cm-macro-table-group__head">
                    <span>{t('lt.committeeDrivers')}</span>
                    <span className="cm-font-mono">{activeHorizonKey.replace('D', t('chart.daySuffix'))}</span>
                  </div>
                  <table className="cm-hairline-table">
                    <caption className="sr-only">{t('lt.committeeDriversCaption')}</caption>
                    <thead>
                      <tr>
                        <th scope="col">{t('lt.colDriver')}</th>
                        <th scope="col">{t('lt.colZScore')}</th>
                        <th scope="col">{t('lt.colContrib')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeForecast.key_drivers.map((drv) => {
                        const drvMeta = stanceTone(drv.direction);
                        return (
                          <tr key={drv.feature}>
                            <th scope="row" title={drv.feature}>
                              <span className="cm-driver-label">
                                {localizeLongTermDriverLabel(drv.feature, drv.label, readyLocale)}
                              </span>
                              {drv.pillar && <small className="cm-driver-pillar">{localizePillarLabel(drv.pillar, drv.pillar.replace(/_/g, ' '), readyLocale, t)}</small>}
                            </th>
                            <td className="cm-tabular">
                              {fmt.num(drv.z_score, 2, { signed: true })}σ
                            </td>
                            <td className={clsx('cm-tabular cm-hairline-table__sig', drvMeta.textClass)}>
                              {drvMeta.glyph} {formatSignedDecimalReturn(drv.contribution_return)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ) : (
            <p className="cm-macro-empty-note">
              {t('lt.emptyIndicators')}
            </p>
          )}
        </div>
      </div>

      {/* Technical Committee, Validation & Data Provenance disclosure */}
      <details className="cm-chart-table cm-macro-disclosure" data-testid="lt-technical-details">
        <summary>{t('lt.techDetails')}</summary>
        <div className="mt-3 space-y-4">
          <div className="cm-weekly-meta-grid">
            {hasCommitteeBreakdown ? (
              <>
                <div>
                  <span>
                    {isTabmCcc ? 'TabM-CCC' : 'TabM-Quantile'} ({fmt.pct(neuralWeight, 0)})
                  </span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(neuralReturn)}</strong>
                </div>
                <div>
                  <span>
                    {activeTreeLabel} ({fmt.pct(comp.tree_weight ?? 0.35, 0)})
                  </span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(activeTreeReturn)}</strong>
                </div>
                {hasActiveSignMag ? (
                  <div>
                    <span>{t('lt.modelSignMag')} ({fmt.pct(comp.sign_magnitude_weight ?? 0, 0)})</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.sign_magnitude_return)}</strong>
                  </div>
                ) : comp.macro_ridge_weight > 0.01 ? (
                  <div>
                    <span>{t('lt.modelRidgeMacro')} ({fmt.pct(comp.macro_ridge_weight, 0)})</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.macro_ridge_return)}</strong>
                  </div>
                ) : (
                  <div>
                    <span>{t('lt.modelDampedTheta')} ({fmt.pct(comp.theta_weight, 0)})</span>
                    <strong className="cm-tabular">{formatSignedDecimalReturn(comp.theta_damped_return)}</strong>
                  </div>
                )}
                <div>
                  <span>{finite(comp.consensus_agreement) ? t('lt.horizonVolCons') : t('lt.horizonVolAlpha')}</span>
                  <strong className="cm-tabular">
                    {fmt.pct(comp.horizon_vol, 1)}
                    {finite(comp.consensus_agreement)
                      ? ` · ${fmt.pct(comp.consensus_agreement, 0)}`
                      : finite(comp.shrinkage_alpha)
                        ? ` · α=${fmt.num(comp.shrinkage_alpha, 2)}`
                        : ''}
                    {comp.cqr_applied ? ' · CQR' : ''}
                  </strong>
                </div>
              </>
            ) : (
              <>
                <div>
                  <span>{t('lt.modelMacroRidge')} ({fmt.pct(comp.macro_ridge_weight, 0)})</span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(comp.macro_ridge_return)}</strong>
                </div>
                <div>
                  <span>{t('lt.modelDampedTheta')} ({fmt.pct(comp.theta_weight, 0)})</span>
                  <strong className="cm-tabular">{formatSignedDecimalReturn(comp.theta_damped_return)}</strong>
                </div>
                <div>
                  <span>{t('lt.horizonVol')}</span>
                  <strong className="cm-tabular">
                    {fmt.pct(comp.horizon_vol, 1)} · {t('lt.annLabel', { pct: fmt.pct(comp.realized_vol_annualized, 1) })}
                  </strong>
                </div>
              </>
            )}
          </div>

          {activeValidation && (
            <div className="cm-macro-val-strip cm-tabular">
              <span>
                {t('lt.purgedWf', {
                  folds: activeValidation.n_folds,
                  gap: activeValidation.purge_gap_weeks,
                  ann: Math.round(activeValidation.annualisation),
                })}
              </span>
              <span>{t('lt.valMaeNaive')} <strong>{fmt.num(activeValidation.mae_vs_naive_zero, 3)}</strong></span>
              {finite(activeValidation.magnitude_ratio) && (
                <span>{t('lt.valMagRatio')} <strong>{fmt.num(activeValidation.magnitude_ratio, 2)}</strong></span>
              )}
              <span>
                {finite(activeValidation.multi_offset_net_sharpe_4bp) ? t('lt.netSharpe4bp') : 'Sharpe'}{' '}
                <strong>{fmt.num(activeValidation.multi_offset_net_sharpe_4bp ?? activeValidation.sharpe_ratio, 2)}</strong>
              </span>
              {finite(activeValidation.sized_sharpe_ratio) && (
                <span>{t('lt.valSizedSharpe')} <strong>{fmt.num(activeValidation.sized_sharpe_ratio, 2)}</strong></span>
              )}
              {finite(activeValidation.crps_skill) && (
                <span>CRPS <strong>{fmt.pct(activeValidation.crps_skill, 1, { signed: true })}</strong></span>
              )}
              {finite(activeValidation.ccc) && (
                <span>CCC <strong>{fmt.num(activeValidation.ccc, 2, { signed: true })}</strong></span>
              )}
              {finite(activeValidation.scenario_rh40 ?? activeValidation.real_hit_40) && (
                <span>RH40 <strong>{fmt.pct((activeValidation.scenario_rh40 ?? activeValidation.real_hit_40) as number, 0)}</strong></span>
              )}
              {finite(activeValidation.delta_cer_bps) && (
                <span>ΔCER <strong>{fmt.num(activeValidation.delta_cer_bps, 0, { signed: true })}bps</strong></span>
              )}
            </div>
          )}

          {(data.data_window || data.as_of_date) && (() => {
            const dw = data.data_window;
            const missingFeeds: string[] = [];
            if (dw) {
              if (Array.isArray(dw.missing_macro_series) && dw.missing_macro_series.length > 0) {
                missingFeeds.push(...dw.missing_macro_series);
              }
              if (dw.physical_data_enabled === false && dw.fred_series_loaded != null) {
                missingFeeds.push('LME');
              }
              if (dw.cot_positioning_enabled === false && dw.fred_series_loaded != null) {
                missingFeeds.push('COT');
              }
            }
            const fredLabel = dw
              ? (dw.fred_series_loaded != null && dw.fred_series_expected != null
                ? ` · FRED ${fmt.int(dw.fred_series_loaded)}/${fmt.int(dw.fred_series_expected)}`
                : (dw.fred_macro_enabled ? ' · FRED' : ''))
              : '';
            return (
            <div className="cm-macro-provenance cm-tabular">
              <span>
                {dw
                  ? `${t('lt.dataWindow', {
                    start: dw.start_date ?? '—',
                    end: dw.end_date ?? '—',
                    bars: fmt.int(dw.weekly_bars),
                    years: fmt.num(dw.years_covered, 1),
                  })}${fredLabel}${dw.oecd_cli_enabled ? ' · OECD' : ''}${dw.physical_data_enabled ? ' · LME' : ''}${dw.cot_positioning_enabled ? ' · COT' : ''}`
                  : t('lt.weeklyCommittee')}
                {missingFeeds.length > 0 && (
                  <>
                    {' · '}
                    <span className="cm-tone-copper" data-testid="lt-feed-health-warning">
                      {t('lt.feedDegraded', { feeds: missingFeeds.join(', ') })}
                    </span>
                  </>
                )}
              </span>
              <span className="cm-font-mono">
                {data.model_version ?? 'lt_committee_v5'}
                {data.as_of_date ? ` · ${t('lt.asOf', { date: data.as_of_date })}` : ''}
              </span>
            </div>
            );
          })()}
        </div>
      </details>
    </div>
  );
}

export function ConnectedLongTermOutlookPanel({
  symbol = DEFAULT_COPPER_SYMBOL,
  commentary = null,
  livePrice = null,
}: {
  symbol?: string;
  commentary?: CommentaryResponse | null;
  livePrice?: number | null;
}) {
  const { data, isLoading, isError, isFetching, refetch } = useLongTermOutlook(symbol);
  const ltFeed = useMemo(() => ({ longTermOutlook: data ?? null }), [data]);
  useCuprumFeed(ltFeed);
  return (
    <LongTermOutlookPanel
      data={data}
      commentary={commentary}
      livePrice={livePrice}
      isLoading={isLoading}
      isError={isError}
      isFetching={isFetching}
      onRefresh={() => {
        void refetch();
      }}
    />
  );
}
