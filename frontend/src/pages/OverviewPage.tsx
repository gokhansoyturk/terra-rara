import {
  Suspense,
  lazy,
  startTransition,
  useCallback,
  useContext,
  useEffect,
  useMemo,
} from 'react';
import { useLocation, useOutletContext, useSearchParams } from 'react-router-dom';
import { QueryClientContext } from '@tanstack/react-query';
import { AlertTriangle } from 'lucide-react';
import { PriceForecastChart } from '../features/forecast/PriceForecastChart';
import { MapSkeleton, OverviewSkeleton } from '../components/skeletons/OverviewSkeleton';
import { DeskCommandBar } from '../features/dashboard/DeskCommandBar';
import { resolveCatalystEventRiskLevel, Tactical5DTicket } from '../features/dashboard/Tactical5DTicket';
import { ResearchBriefPanel } from '../features/dashboard/ResearchBriefPanel';
import { quoteComparison } from '../utils/quote';
import { usePreferences } from '../contexts/PreferencesContext';
import { useCuprumFeed } from '../contexts/CuprumContext';
import { playObservatoryChime } from '../utils/cosmicVision';
import {
  DESK_COMMAND_EVENT,
  type DeskCommandDetail,
  type DeskTabKey,
} from '../features/dashboard/deskCommands';
import { COPPER_INSTRUMENT, DEFAULT_COPPER_SYMBOL } from '../config/instruments';
import {
  useCommentary,
  useExplain,
  useHistory,
  useLivePrice,
  useLongTermOutlook,
  useSentimentSummary,
  useTFTAnalysis,
  useTftModelSummary,
} from '../hooks/useQueries';

// Lazy-load secondary tab intelligence panels so initial 5D Desk bundle stays lean
const HeatmapPanel = lazy(() =>
  import('../features/heatmap/HeatmapPanel').then((m) => ({ default: m.HeatmapPanel })),
);
const NewsIntelligencePanel = lazy(() =>
  import('../features/news/NewsIntelligencePanel').then((m) => ({ default: m.NewsIntelligencePanel })),
);
const ModelFocusPanel = lazy(() =>
  import('../components/ModelFocusPanel').then((m) => ({ default: m.ModelFocusPanel })),
);
const LongTermOutlookPanel = lazy(() =>
  import('../features/forecast/LongTermOutlookPanel').then((m) => ({ default: m.ConnectedLongTermOutlookPanel })),
);

const VALID_TABS = new Set<DeskTabKey>(['desk', 'macro', 'news', 'map']);

function resolveTabFromHash(hash: string): DeskTabKey | null {
  const clean = hash.replace(/^#/, '').toLowerCase();
  if (!clean) return null;
  if (clean === 'long-term-outlook' || clean === 'neural-analysis' || clean === 'tft-focus') return 'macro';
  if (clean === 'news-intelligence') return 'news';
  if (clean === 'market-map') return 'map';
  if (clean === 'price-forecast' || clean === 'weekly-outlook' || clean === 'research-brief' || clean === 'model-reliability') {
    return 'desk';
  }
  return null;
}

function resolveTabFromLens(lens: string): DeskTabKey {
  if (lens === 'long-term' || lens === 'xai') return 'macro';
  if (lens === 'news') return 'news';
  if (lens === 'map') return 'map';
  return 'desk';
}

function parseTabParam(raw: string | null): DeskTabKey | null {
  if (!raw) return null;
  const norm = raw.toLowerCase() as DeskTabKey;
  return VALID_TABS.has(norm) ? norm : null;
}

interface ShellOutletContext {
  openPalette?: () => void;
}

export const OverviewPage = () => {
  const { readyLocale, t, fmt } = usePreferences();
  const queryClient = useContext(QueryClientContext);
  const outletCtx = useOutletContext<ShellOutletContext | null>() ?? null;
  const location = useLocation();
  const [searchParams, setSearchParams] = useSearchParams();

  const activeTab: DeskTabKey = useMemo(() => {
    return parseTabParam(searchParams.get('tab')) ?? resolveTabFromHash(location.hash) ?? 'desk';
  }, [location.hash, searchParams]);

  const historyQuery = useHistory(DEFAULT_COPPER_SYMBOL, 180);
  const tftQuery = useTFTAnalysis(DEFAULT_COPPER_SYMBOL);
  const explainQuery = useExplain(DEFAULT_COPPER_SYMBOL);
  const commentaryQuery = useCommentary(DEFAULT_COPPER_SYMBOL);
  const livePriceQuery = useLivePrice();
  const longTermOutlookQuery = useLongTermOutlook(COPPER_INSTRUMENT.canonicalSymbol);
  const sentimentSummary = useSentimentSummary(7, 6);
  const tftSummary = useTftModelSummary(DEFAULT_COPPER_SYMBOL);

  const history = historyQuery.data ?? null;
  const tftAnalysis = tftQuery.data ?? null;
  const explain = explainQuery.data ?? null;
  const commentary = commentaryQuery.data ?? null;
  const commentaryLoading = commentaryQuery.isLoading;
  const isInitialLoad = (historyQuery.isLoading || tftQuery.isLoading) && !history && !tftAnalysis;
  const isRefreshing =
    historyQuery.isFetching ||
    tftQuery.isFetching ||
    explainQuery.isFetching ||
    commentaryQuery.isFetching;

  const livePriceRaw = livePriceQuery.data?.price;
  const livePrice =
    typeof livePriceRaw === 'number' && Number.isFinite(livePriceRaw) ? livePriceRaw : null;
  const lastLiveUpdateAt = useMemo(
    () =>
      livePrice !== null && livePriceQuery.dataUpdatedAt > 0
        ? new Date(livePriceQuery.dataUpdatedAt)
        : null,
    [livePrice, livePriceQuery.dataUpdatedAt],
  );

  const loadErrors = useMemo(() => {
    const errs: Record<string, string> = {};
    if (historyQuery.error) errs.history = String(historyQuery.error);
    if (tftQuery.error) errs.forecast = String(tftQuery.error);
    if (explainQuery.error) errs.explain = String(explainQuery.error);
    if (commentaryQuery.error) errs.commentary = String(commentaryQuery.error);
    return errs;
  }, [historyQuery.error, tftQuery.error, explainQuery.error, commentaryQuery.error]);

  const handleTabChange = useCallback((nextTab: DeskTabKey) => {
    void playObservatoryChime({ volume: 0.28 });
    startTransition(() => {
      setSearchParams((prev) => {
        const next = new URLSearchParams(prev);
        if (nextTab === 'desk') next.delete('tab');
        else next.set('tab', nextTab);
        return next;
      }, { replace: true });
    });
  }, [setSearchParams]);

  const handleManualRefresh = useCallback(() => {
    void playObservatoryChime({ volume: 0.35 });
    if (queryClient) {
      void queryClient.invalidateQueries();
    } else {
      void historyQuery.refetch();
      void tftQuery.refetch();
      void explainQuery.refetch();
      void commentaryQuery.refetch();
      void livePriceQuery.refetch();
    }
  }, [queryClient, historyQuery, tftQuery, explainQuery, commentaryQuery, livePriceQuery]);

  const handleOpenPalette = useCallback(() => {
    if (outletCtx?.openPalette) {
      outletCtx.openPalette();
      return;
    }
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '/' }));
  }, [outletCtx]);

  // Listen to global DeskCommandPalette actions
  useEffect(() => {
    const onCommand = (event: Event) => {
      const detail = (event as CustomEvent<DeskCommandDetail>).detail;
      if (!detail) return;
      if (detail.type === 'tab' && VALID_TABS.has(detail.value)) {
        handleTabChange(detail.value);
      } else if (detail.type === 'lens') {
        handleTabChange(resolveTabFromLens(detail.value));
      } else if (detail.type === 'refresh') {
        handleManualRefresh();
      } else if ((detail.type === 'window' || detail.type === 'chart-data') && activeTab !== 'desk') {
        handleTabChange('desk');
      }
    };
    window.addEventListener(DESK_COMMAND_EVENT, onCommand);
    return () => window.removeEventListener(DESK_COMMAND_EVENT, onCommand);
  }, [activeTab, handleManualRefresh, handleTabChange]);

  const latestHistoryPrice = useMemo(() => {
    const rows = history?.data;
    if (!rows?.length) return null;
    for (let index = rows.length - 1; index >= 0; index -= 1) {
      if (rows[index].price != null) return rows[index].price;
    }
    return null;
  }, [history]);

  const quotePrice = livePrice ?? latestHistoryPrice;
  const quoteChange = quoteComparison(livePrice, latestHistoryPrice);

  const tftReturn = tftAnalysis?.primary_forecast_return
    ?? tftAnalysis?.weekly_forecast?.expected_return
    ?? tftAnalysis?.prediction?.weekly_return
    ?? null;
  const tftWeeklyQ10 = tftAnalysis?.primary_forecast_q10
    ?? tftAnalysis?.weekly_forecast?.q10_return
    ?? tftAnalysis?.prediction?.weekly_return_q10_calibrated
    ?? null;
  const tftWeeklyQ90 = tftAnalysis?.primary_forecast_q90
    ?? tftAnalysis?.weekly_forecast?.q90_return
    ?? tftAnalysis?.prediction?.weekly_return_q90_calibrated
    ?? null;
  const tftDegraded = !!tftAnalysis && (
    tftAnalysis.quality_state === 'degraded' ||
    tftAnalysis.model_state === 'retrain_required' ||
    tftAnalysis.is_forecast_healthy === false
  );
  const tftDegradedMessage = tftAnalysis?.message
    ? (readyLocale === 'tr' && /TFT weekly forecast is unavailable/i.test(tftAnalysis.message)
      ? t('overview.degradedDefault')
      : tftAnalysis.message)
    : t('overview.degradedDefault');
  const tftMetrics = tftAnalysis?.model_metadata?.metrics;
  const mergedTftMetrics = useMemo(() => {
    if (!tftMetrics && !tftSummary.data?.metrics) return undefined;
    return {
      ...(tftMetrics ?? {}),
      ...(tftSummary.data?.metrics ?? {}),
    };
  }, [tftMetrics, tftSummary.data?.metrics]);
  const tftQualityGate = tftSummary.data?.quality_gate ?? tftAnalysis?.model_metadata?.quality_gate ?? null;
  const tftDirection = tftAnalysis?.direction;
  const weeklyNeutralBand = (
    tftAnalysis?.weekly_forecast?.neutral_band_pct
    ?? tftAnalysis?.neutral_band_pct
    ?? 0.3
  ) / 100;
  const tactical5d = tftAnalysis?.tactical_5d ?? tftAnalysis?.weekly_forecast?.tactical_5d ?? tftAnalysis?.prediction?.tactical_5d ?? null;
  const tacticalStance = tactical5d?.stance?.toUpperCase() ?? '';
  const tacticalEnabled = Boolean(tactical5d?.enabled);
  const tacticalActive = Boolean(tacticalEnabled && tactical5d?.signal_active && (tacticalStance === 'BULLISH' || tacticalStance === 'BEARISH'));
  const tftSignalDir: 'BULLISH' | 'BEARISH' | 'NEUTRAL' | null = (() => {
    if (tftReturn === null) return null;
    if (tacticalEnabled) {
      return tacticalActive ? (tacticalStance as 'BULLISH' | 'BEARISH') : 'NEUTRAL';
    }
    if (
      tftAnalysis?.has_directional_edge === false ||
      tftAnalysis?.weekly_forecast?.has_directional_edge === false ||
      tftDirection === 'NEUTRAL' ||
      Math.abs(tftReturn) < weeklyNeutralBand
    ) {
      return 'NEUTRAL';
    }
    return tftReturn > 0 ? 'BULLISH' : 'BEARISH';
  })();
  const rawSignalState = (tftAnalysis?.signal_state ?? tftAnalysis?.weekly_forecast?.signal_state)?.toUpperCase();
  const tftSignalState: 'NO_EDGE' | 'SLIGHT_BULLISH' | 'STRONG_BULLISH' | 'SLIGHT_BEARISH' | 'STRONG_BEARISH' | null = (() => {
    if (tftReturn === null) return null;
    if (tftSignalDir === 'NEUTRAL') return 'NO_EDGE';
    const signAligned =
      (tftSignalDir === 'BULLISH' && rawSignalState?.endsWith('_BULLISH')) ||
      (tftSignalDir === 'BEARISH' && rawSignalState?.endsWith('_BEARISH'));
    if (
      signAligned &&
      (rawSignalState === 'STRONG_BULLISH' ||
        rawSignalState === 'SLIGHT_BULLISH' ||
        rawSignalState === 'STRONG_BEARISH' ||
        rawSignalState === 'SLIGHT_BEARISH')
    ) {
      return rawSignalState;
    }
    const strongBand = 0.0085;
    const isStrongSetup = tacticalActive && (tactical5d?.risk_reward_ratio ?? 0) >= 1.5;
    if (tftSignalDir === 'BULLISH') return (Math.abs(tftReturn) >= strongBand || isStrongSetup) ? 'STRONG_BULLISH' : 'SLIGHT_BULLISH';
    if (tftSignalDir === 'BEARISH') return (Math.abs(tftReturn) >= strongBand || isStrongSetup) ? 'STRONG_BEARISH' : 'SLIGHT_BEARISH';
    return 'NO_EDGE';
  })();
  const tftSignalLabel =
    tftSignalState === 'STRONG_BULLISH'
      ? t('overview.signalStrongBull')
      : tftSignalState === 'SLIGHT_BULLISH'
        ? t('overview.signalSlightBull')
        : tftSignalState === 'STRONG_BEARISH'
          ? t('overview.signalStrongBear')
          : tftSignalState === 'SLIGHT_BEARISH'
            ? t('overview.signalSlightBear')
            : tftSignalState === 'NO_EDGE'
              ? t('overview.signalNoEdge')
              : t('common.unavailable');
  const tftBiasHeadline = tacticalEnabled && tftReturn !== null
    ? tacticalActive && tacticalStance === 'BULLISH'
      ? t('ticket.biasBullishSetup')
      : tacticalActive && tacticalStance === 'BEARISH'
        ? t('ticket.biasBearishSetup')
        : t('ticket.biasHoldZone')
    : tftSignalState === 'STRONG_BULLISH'
      ? t('ticket.biasBullish')
      : tftSignalState === 'SLIGHT_BULLISH'
        ? t('ticket.biasBullishTilt')
        : tftSignalState === 'STRONG_BEARISH'
          ? t('ticket.biasBearish')
          : tftSignalState === 'SLIGHT_BEARISH'
            ? t('ticket.biasBearishTilt')
            : tftSignalState === 'NO_EDGE'
              ? t('ticket.biasRangeBound')
              : '—';
  const tftReferencePrice = tftAnalysis?.prediction?.reference_price;
  const tftReferenceDate = tftAnalysis?.prediction?.reference_price_date ?? tftAnalysis?.reference_price_date ?? null;
  const lastDailyForecast = tftAnalysis?.prediction?.daily_forecasts?.[
    (tftAnalysis?.prediction?.daily_forecasts?.length ?? 0) - 1
  ];
  const tftQ10Price =
    tftReferencePrice != null && tftWeeklyQ10 != null
      ? tftReferencePrice * (1 + tftWeeklyQ10)
      : (lastDailyForecast?.price_q10 ?? null);
  const tftQ90Price =
    tftReferencePrice != null && tftWeeklyQ90 != null
      ? tftReferencePrice * (1 + tftWeeklyQ90)
      : (lastDailyForecast?.price_q90 ?? null);
  const tftAnomaly = tftAnalysis?.prediction?.anomaly_detected;
  const tftStalenessDays = tftAnalysis?.baseline_staleness_days ?? tftAnalysis?.prediction?.baseline_staleness_days ?? 0;
  const tftInvalidReasons = tftAnalysis?.snapshot_invalid_reasons ?? [];
  const tftBaselineIsStale = Boolean(tftAnalysis?.is_stale) || tftInvalidReasons.length > 0 || tftStalenessDays >= 3;
  const tftWeeklyDa = tftMetrics?.weekly_directional_accuracy;
  const coneSkewRatio =
    tftAnalysis?.cone_skew_ratio ??
    tftAnalysis?.weekly_forecast?.cone_skew_ratio ??
    (tftWeeklyQ10 != null && tftWeeklyQ90 != null && tftWeeklyQ10 < -1e-4 && tftWeeklyQ90 > 1e-4
      ? tftWeeklyQ90 / -tftWeeklyQ10
      : null);
  const coneSkewBadge =
    coneSkewRatio != null && Number.isFinite(coneSkewRatio)
      ? coneSkewRatio >= 1.15
        ? t('overview.skewUpside', { ratio: fmt.num(coneSkewRatio, 2) })
        : coneSkewRatio <= 0.87
          ? t('overview.skewDownside', { ratio: fmt.num(1 / coneSkewRatio, 2) })
          : t('overview.skewBalanced')
      : null;
  const tftRiskLevel = tftAnalysis?.risk_level;
  const tftRiskPips = tftRiskLevel === 'HIGH' ? 3 : tftRiskLevel === 'MEDIUM' ? 2 : tftRiskLevel === 'LOW' ? 1 : 0;
  const newsSentimentIndex = sentimentSummary.data?.index;
  const catalystRadar = sentimentSummary.data?.catalyst_radar ?? null;
  const volStress = tftAnalysis?.volatility_stress ?? tftAnalysis?.weekly_forecast?.volatility_stress ?? tftAnalysis?.prediction?.volatility_stress ?? null;
  const volStressLabel = volStress?.regime === 'HIGH_STRESS'
    ? t('header.stressHigh')
    : volStress?.regime === 'ELEVATED'
      ? t('header.stressElevated')
      : t('header.stressCalm');
  const eventRiskLevel = resolveCatalystEventRiskLevel(volStress, catalystRadar);
  const eventRiskText =
    eventRiskLevel === 'HIGH'
      ? t('ticket.eventRiskHigh')
      : eventRiskLevel === 'ELEVATED'
        ? t('ticket.eventRiskElevated')
        : null;
  const volStressTooltip = volStress?.enabled
    ? `${eventRiskText ? `${t('ticket.priceStress')}: ` : ''}${volStressLabel}${eventRiskText ? ` · ${eventRiskText}` : ''}${volStress.risk_budget_mult != null ? ` · ${fmt.pct(volStress.risk_budget_mult, 0)} ${fmt.lower(t('ticket.riskBudget'))}` : ''}${volStress.har_vol5_pct != null ? ` · ±${fmt.pct(volStress.har_vol5_pct, 1, { isRatio: false })} ${t('ticket.swing5d')}` : ''}`
    : undefined;
  const volStressRibbonTone: 'good' | 'bad' | 'copper' | 'neutral' =
    volStress?.regime === 'HIGH_STRESS'
      ? 'bad'
      : volStress?.regime === 'ELEVATED'
        ? 'copper'
        : volStress?.enabled
          ? 'good'
          : 'neutral';

  const qMedianMarkerPct =
    tftWeeklyQ10 != null && tftWeeklyQ90 != null && tftWeeklyQ90 > tftWeeklyQ10 && tftReturn != null
      ? Math.max(4, Math.min(96, ((tftReturn - tftWeeklyQ10) / (tftWeeklyQ90 - tftWeeklyQ10)) * 100))
      : 50;
  const qZeroMarkerPct =
    tftWeeklyQ10 != null && tftWeeklyQ90 != null && tftWeeklyQ10 < 0 && tftWeeklyQ90 > 0
      ? Math.max(3, Math.min(97, ((0 - tftWeeklyQ10) / (tftWeeklyQ90 - tftWeeklyQ10)) * 100))
      : null;

  const cuprumConviction = tacticalActive
    ? ((tactical5d?.risk_reward_ratio ?? 0) >= 1.5 ? 'high' : 'medium')
    : (tftDegraded ? null : 'low');
  const cuprumHasHardError = Boolean(
    loadErrors.commentary && loadErrors.forecast && !tftAnalysis && !sentimentSummary.data,
  );
  const cuprumError =
    loadErrors.commentary && !tftAnalysis && !sentimentSummary.data ? loadErrors.commentary : null;
  const cuprumTelemetry = useMemo(
    () => ({
      activeSymbol: COPPER_INSTRUMENT.canonicalSymbol,
      trendPct: tftReturn != null ? tftReturn * 100 : (quoteChange?.percent ?? null),
      conviction: cuprumConviction,
      confidenceScore: tftWeeklyDa ?? null,
      sentimentScore: newsSentimentIndex ?? null,
      regime: tftDegraded ? 'degraded' : tftSignalDir ?? tftDirection ?? null,
      isStale: tftBaselineIsStale,
      hasError: cuprumHasHardError,
      quote: {
        symbol: COPPER_INSTRUMENT.canonicalSymbol,
        price: quotePrice,
        previous_close: latestHistoryPrice,
        change: quoteChange?.delta ?? null,
        change_pct: quoteChange?.percent ?? null,
        currency: 'USD / lb',
        as_of: tftReferenceDate ?? null,
        fetched_at: lastLiveUpdateAt?.toISOString() ?? null,
        market_status: livePrice != null ? 'LIVE' : 'SETTLED',
      },
      forecast: tftAnalysis,
      sentiment: sentimentSummary.data ?? null,
      longTermOutlook: longTermOutlookQuery.data ?? null,
      commentary,
      explain,
      tftAnalysis,
      loading: commentaryLoading || isInitialLoad,
      error: cuprumError,
    }),
    [
      commentary,
      commentaryLoading,
      cuprumConviction,
      cuprumError,
      cuprumHasHardError,
      explain,
      isInitialLoad,
      lastLiveUpdateAt,
      latestHistoryPrice,
      livePrice,
      longTermOutlookQuery.data,
      newsSentimentIndex,
      quoteChange?.delta,
      quoteChange?.percent,
      quotePrice,
      sentimentSummary.data,
      tftAnalysis,
      tftBaselineIsStale,
      tftDegraded,
      tftDirection,
      tftReferenceDate,
      tftReturn,
      tftSignalDir,
      tftWeeklyDa,
    ],
  );
  useCuprumFeed(cuprumTelemetry);

  if (isInitialLoad && !history && !tftAnalysis) {
    return <OverviewSkeleton />;
  }

  const focusFallback = (
    <div className="cm-tab-fallback" role="status">
      {t('overview.loadingFocus')}
    </div>
  );
  const longTermFallback = (
    <div className="cm-tab-fallback" role="status">
      {t('overview.loadingLongTerm')}
    </div>
  );
  const newsFallback = (
    <div className="cm-tab-fallback" role="status">
      <span className="cm-inline-loader" aria-hidden="true" />
      <span>{t('overview.loadingNews')}</span>
    </div>
  );

  const errorLabelMap: Record<string, string> = {
    history: t('overview.err.history'),
    forecast: t('overview.err.forecast'),
    explain: t('overview.err.explain'),
    commentary: t('overview.err.commentary'),
  };

  return (
    <div className="cm-market-dashboard cm-desk-v2" data-cm-dashboard-ready={isInitialLoad ? 'false' : 'true'}>
      {/* Compact 2-Row Entity Header + Metals Ticker + Market Stress + 4 Analytical Tabs */}
      <DeskCommandBar
        symbol={COPPER_INSTRUMENT.canonicalSymbol}
        quotePrice={quotePrice}
        latestHistoryPrice={latestHistoryPrice}
        livePrice={livePrice}
        quoteChange={quoteChange}
        stressValue={volStress?.enabled ? volStressLabel : (tftRiskLevel ? t(`risk.${tftRiskLevel}` as 'risk.LOW' | 'risk.MEDIUM' | 'risk.HIGH') : '—')}
        stressBadge={volStress?.risk_budget_mult != null ? fmt.pct(volStress.risk_budget_mult, 0) : 'RISK'}
        stressTooltip={volStressTooltip}
        stressTone={volStressRibbonTone}
        referenceDate={tftReferenceDate}
        activeTab={activeTab}
        onTabChange={handleTabChange}
        onOpenPalette={handleOpenPalette}
        isRefreshing={isRefreshing}
        onRefresh={handleManualRefresh}
      />

      {Object.keys(loadErrors).length > 0 && (
        <div className="cm-dashboard-alerts" role="status" aria-live="polite" data-cm-route-reveal="surface">
          <AlertTriangle size={14} aria-hidden="true" />
          <strong>{t('overview.alertTitle')}</strong>
          <span>{Object.keys(loadErrors).map((k) => errorLabelMap[k] ?? k).join(' · ')}</span>
        </div>
      )}

      {/* Active Tab Panel */}
      <div className="cm-desk-tabpanel" role="tabpanel" aria-label={activeTab === 'desk' ? t('tab.desk') : activeTab === 'macro' ? t('tab.macro') : activeTab === 'news' ? t('tab.news') : t('tab.map')}>
        {activeTab === 'desk' && (
          <div className="cm-desk-grid" data-cm-route-reveal="surface">
            {/* Left ~66%: Completely Borderless Canvas */}
            <div className="cm-desk-canvas">
              <div id="price-forecast" className="cm-desk-chart-canvas">
                <PriceForecastChart
                  history={history?.data ?? []}
                  forecast={tftAnalysis}
                  historyError={!!loadErrors.history}
                  forecastError={!!loadErrors.forecast}
                  tactical5d={tactical5d}
                  referenceDate={tftReferenceDate}
                />
              </div>

              <hr className="cm-hairline-rule" />

              <ResearchBriefPanel
                commentary={commentary}
                commentaryLoading={commentaryLoading}
                commentaryError={loadErrors.commentary}
                catalystRadar={catalystRadar}
              />
            </div>

            {/* Right ~34%: Single Elevated Bordered Decision Ticket */}
            <Tactical5DTicket
              tftAnalysis={tftAnalysis}
              tftDegraded={tftDegraded}
              tftDegradedMessage={tftDegradedMessage}
              tftSignalDir={tftSignalDir}
              tftSignalLabel={tftSignalLabel}
              tftBiasHeadline={tftBiasHeadline}
              tftReturn={tftReturn}
              tftWeeklyQ10={tftWeeklyQ10}
              tftWeeklyQ90={tftWeeklyQ90}
              tftQ10Price={tftQ10Price}
              tftQ90Price={tftQ90Price}
              tftReferencePrice={tftReferencePrice}
              tftBaselineIsStale={tftBaselineIsStale}
              tftStalenessDays={tftStalenessDays}
              tftInvalidReasons={tftInvalidReasons}
              tftAnomaly={tftAnomaly}
              coneSkewRatio={coneSkewRatio}
              coneSkewBadge={coneSkewBadge}
              tftRiskPips={tftRiskPips}
              qMedianMarkerPct={qMedianMarkerPct}
              qZeroMarkerPct={qZeroMarkerPct}
              volStress={volStress}
              volStressLabel={volStressLabel}
              tactical5d={tactical5d}
              catalystRadar={catalystRadar}
              loadError={loadErrors.forecast}
              mergedTftMetrics={mergedTftMetrics}
              tftQualityGate={tftQualityGate}
              reliabilityUnavailable={!!loadErrors.forecast && !tftSummary.data}
            />
          </div>
        )}

        {activeTab === 'macro' && (
          <div className="cm-macro-tab" data-cm-route-reveal="surface">
            <section id="long-term-outlook" aria-label={t('overview.ltSectionAria')}>
              <Suspense fallback={longTermFallback}>
                <LongTermOutlookPanel
                  symbol={DEFAULT_COPPER_SYMBOL}
                  commentary={commentary}
                />
              </Suspense>
            </section>

            <hr className="cm-hairline-rule" />

            <section id="neural-analysis" className="cm-focus-section" aria-label={t('overview.signalsSectionAria')}>
              <div className="cm-focus-section__head">
                <div>
                  <span className="cm-radar-card__eyebrow">{t('overview.signalsEyebrow')}</span>
                  <h2 className="cm-focus-section__title cm-display-serif">{t('overview.signalsTitle')}</h2>
                </div>
                <span className="cm-focus-disclaimer">
                  {t('overview.signalsDisclaimer')}
                </span>
              </div>
              <div id="tft-focus">
                <Suspense fallback={focusFallback}>
                  <ModelFocusPanel
                    data={explain}
                    error={loadErrors.explain}
                    tftAnalysis={tftAnalysis}
                  />
                </Suspense>
              </div>
            </section>
          </div>
        )}

        {activeTab === 'news' && (
          <div id="news-intelligence" className="cm-news-tab" data-cm-route-reveal="surface">
            <Suspense fallback={newsFallback}>
              <NewsIntelligencePanel
                sentimentSummary={sentimentSummary.data ?? null}
                copperQuote={
                  quoteChange?.percent != null
                    ? { price: quotePrice, changePercent: quoteChange.percent }
                    : null
                }
              />
            </Suspense>
          </div>
        )}

        {activeTab === 'map' && (
          <section
            id="market-map"
            className="cm-map-tab"
            aria-label={t('overview.mapSectionAria')}
            data-cm-route-reveal="surface"
          >
            <Suspense fallback={<MapSkeleton />}>
              <HeatmapPanel />
            </Suspense>
          </section>
        )}
      </div>
    </div>
  );
};
