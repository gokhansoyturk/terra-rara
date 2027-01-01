// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { PreferencesProvider } from '../../contexts/PreferencesContext';
import { isTftAnalysisPayload } from '../../contexts/CuprumContext';
import { loadLocale } from '../../i18n/translations';
import { formatInt, formatNumber, formatPercent, formatPrice } from '../../i18n/format';
import { localizeGateNote } from '../../i18n/domain';
import { Tactical5DTicket } from './Tactical5DTicket';
import { ResearchBriefPanel } from './ResearchBriefPanel';
import { NewsCard } from '../news/NewsCard';
import { NewsIntelligencePanel } from '../news/NewsIntelligencePanel';
import { ModelFocusPanel } from '../../components/ModelFocusPanel';
import { TACTICAL_REGIMES } from '../landing/preview-data';
import { buildCuprumContext, resolveCuprumNode } from '../../utils/cuprumDialogue';
import { relativeChangePercent, synthesizeCommentaryFromTelemetry } from '../../utils/cuprumVoice';
import type { ExplainResponse, NewsItem, TFTAnalysisResponse } from '../../types';

vi.mock('../../hooks/useNews', async () => {
  const actual = await vi.importActual<typeof import('../../hooks/useNews')>('../../hooks/useNews');
  return {
    ...actual,
    useNewsFeed: () => ({
      data: {
        pages: [
          {
            items: [
              {
                id: 77,
                raw_id: 77,
                title: '72h corroborated mine outage update',
                description: 'Multi-source report across 72h.',
                url: 'https://example.com/72h',
                channel: 'google_news',
                source_feed: 'google_news',
                publisher: 'Reuters',
                published_at: '2026-12-31T10:00:00Z',
                fetched_at: '2026-12-31T10:01:00Z',
                language: 'en',
                sentiment: {
                  label: 'BULLISH',
                  final_score: 0.72,
                  impact_score_llm: 0.72,
                  relevance: 0.9,
                  confidence: 0.85,
                  event_type: 'supply_disruption',
                  finbert: { pos: 0.8, neu: 0.1, neg: 0.1 },
                  reasoning: 'Disruption persists.',
                  scored_at: '2026-12-31T10:02:00Z',
                  scoring_mode: 'llm',
                  model_name: null,
                  fallback_reason: null,
                },
              },
            ],
            total: 1,
            has_more: false,
          },
        ],
      },
      isLoading: false,
      isFetching: false,
      isFetchingNextPage: false,
      isError: false,
      hasNextPage: false,
      refetch: vi.fn(),
      fetchNextPage: vi.fn(),
    }),
    useNewsStats: () => ({ data: undefined }),
  };
});

vi.mock('../../hooks/useQueries', async () => {
  const actual = await vi.importActual<typeof import('../../hooks/useQueries')>('../../hooks/useQueries');
  return {
    ...actual,
    useMarketHeatmap: () => ({ data: undefined }),
  };
});

afterEach(() => {
  cleanup();
  window.localStorage.removeItem('cm.locale');
});

describe('Wave E Catalyst Radar, News, Cuprum & XAI contracts', () => {
  it('renders honest distinct_sources_24h and compact non-duplicate Turkish catalyst warning', async () => {
    await loadLocale('tr');
    window.localStorage.setItem('cm.locale', 'tr');
    const tft: TFTAnalysisResponse = {
      symbol: 'HG=F',
      direction: 'NEUTRAL',
      primary_forecast_return: 0.001,
      primary_forecast_q10: -0.03,
      primary_forecast_q90: 0.035,
      prediction: {
        predicted_return_median: 0.001,
        predicted_return_q10: -0.01,
        predicted_return_q90: 0.01,
        predicted_price_median: 5.0,
        predicted_price_q10: 4.95,
        predicted_price_q90: 5.05,
        confidence_band_96: [4.8, 5.2],
        volatility_estimate: 0.015,
        quantiles: { '0.1': -0.03, '0.5': 0.001, '0.9': 0.035 },
        weekly_return: 0.001,
        weekly_price: 5.005,
        prediction_horizon_days: 5,
        reference_price: 5.0,
        daily_forecasts: [],
      },
    };

    render(
      <MemoryRouter>
        <PreferencesProvider>
          <Tactical5DTicket
            tftAnalysis={tft}
            tftDegraded={false}
            tftDegradedMessage=""
            tftSignalDir="NEUTRAL"
            tftSignalLabel="NEUTRAL"
            tftBiasHeadline="HOLD ZONE"
            tftReturn={0.001}
            tftWeeklyQ10={-0.03}
            tftWeeklyQ90={0.035}
            tftQ10Price={4.85}
            tftQ90Price={5.175}
            tftReferencePrice={5.0}
            tftBaselineIsStale={false}
            tftStalenessDays={0}
            tftAnomaly={false}
            coneSkewRatio={1.0}
            coneSkewBadge={null}
            tftRiskPips={1}
            qMedianMarkerPct={46}
            qZeroMarkerPct={46}
            volStress={{ enabled: true, regime: 'CALM', har_vol5_pct: 3.6, stress_ratio: 1.11, risk_budget_mult: 0.94 }}
            volStressLabel="Sakin"
            tactical5d={null}
            catalystRadar={{
              status: 'CATALYST_ACTIVE',
              cone_override_warning: true,
              volatility_risk_tier: 'HIGH',
              cone_warning_message: 'Active supply disruption catalyst corroborated across 7 sources — statistical 5D price cone may understate near-term gap risk.',
              dominant_cluster: {
                event_type: 'supply_disruption',
                label: 'Supply Disruption',
                direction: 'BULLISH',
                article_count_72h: 9,
                article_count_24h: 4,
                distinct_sources: 7,
                distinct_sources_24h: 3,
                avg_impact: 0.78,
                max_abs_impact: 0.88,
                avg_relevance: 0.92,
                avg_confidence: 0.88,
                severity_score: 0.89,
                corroborated: true,
                latest_published_at: '2026-12-31T10:00:00Z',
                top_headlines: [],
              },
              active_clusters: [],
              window_hours: 72,
              active_window_hours: 24,
              total_high_impact_articles: 9,
              generated_at: '2026-12-31T12:00:00Z',
            }}
            tftQualityGate={null}
            reliabilityUnavailable={false}
          />
        </PreferencesProvider>
      </MemoryRouter>,
    );

    const callout = await screen.findByTestId('catalyst-radar-callout');
    expect(callout).toHaveTextContent('3 kaynak / 24s');
    expect(callout).not.toHaveTextContent('7 bağımsız kaynak');
    expect(callout).toHaveTextContent('İstatistiksel 5G fiyat konisi');
  });

  it('shows News Tone prefix, stale badge, and routes breakout item to driver-outlook on ResearchBriefPanel', () => {
    const onAsk = vi.fn();
    render(
      <QueryClientProvider client={new QueryClient()}>
        <PreferencesProvider>
          <ResearchBriefPanel
            commentary={{
              symbol: 'HG=F',
              commentary: 'SYNTHESIS: Balanced.',
              error: null,
              generated_at: '2026-12-30T08:00:00Z',
              ai_stance: 'BULLISH',
              generation_mode: 'ifm_k2',
              sections: {
                synthesis: 'Balanced.',
                opportunities: ['Potential breakout above resistance on tight stocks.'],
                risks: [],
                bias_warning: null,
                xai_brief: null,
              },
            }}
            commentaryLoading={false}
            catalystRadar={{
              status: 'CATALYST_ACTIVE',
              cone_override_warning: true,
              dominant_cluster: {
                event_type: 'supply_disruption',
                label: 'Supply Disruption',
                direction: 'BULLISH',
                article_count_72h: 4,
                article_count_24h: 2,
                distinct_sources: 3,
                distinct_sources_24h: 2,
                avg_impact: 0.75,
                max_abs_impact: 0.85,
                avg_relevance: 0.9,
                avg_confidence: 0.85,
                severity_score: 0.82,
                corroborated: true,
                latest_published_at: '2026-12-31T10:00:00Z',
                top_headlines: [],
              },
              active_clusters: [],
              window_hours: 72,
              active_window_hours: 24,
              total_high_impact_articles: 4,
              generated_at: '2026-12-31T12:00:00Z',
            }}
            onAskCuprum={onAsk}
          />
        </PreferencesProvider>
      </QueryClientProvider>,
    );

    expect(screen.getByText(/News Tone:/i)).toBeVisible();
    expect(screen.getByTestId('brief-stale-badge')).toBeVisible();
    screen.getByRole('button', { name: /Potential breakout above resistance/i }).click();
    expect(onAsk).toHaveBeenCalledWith('driver-outlook');
  });

  it('aligns NewsCard directional badge, corroboration floor >=2, and impact pill tone with sentiment.label', () => {
    const item: NewsItem = {
      id: 1,
      raw_id: 1,
      title: 'Chile copper mine expands capacity',
      description: 'Capacity expansion across Chilean mines.',
      url: 'https://example.com/exp',
      channel: 'google_news',
      source_feed: 'google_news',
      publisher: 'Reuters',
      published_at: '2026-12-31T10:00:00Z',
      fetched_at: '2026-12-31T10:00:30Z',
      language: 'en',
      sentiment: {
        label: 'NEUTRAL',
        final_score: 0.12,
        impact_score_llm: 0.12,
        relevance: 0.9,
        confidence: 0.8,
        event_type: 'supply_expansion',
        finbert: { pos: 0.2, neu: 0.6, neg: 0.2 },
        reasoning: 'Supply expands steadily.',
        scored_at: '2026-12-31T10:01:00Z',
        scoring_mode: 'llm',
        model_name: null,
        fallback_reason: null,
      },
    };
    const { container } = render(
      <PreferencesProvider>
        <NewsCard item={item} onSelect={vi.fn()} corroboratedSources={2} corroboratedWindowHours={24} />
      </PreferencesProvider>,
    );
    expect(screen.getByText('Supply Expansion')).toBeVisible();
    expect(screen.getByTestId('news-corroborated-badge')).toHaveTextContent('Corroborated · 2 src');
    expect(container.querySelector('.cm-news-impact-pill')).toHaveClass('is-flat');
  });

  it('fixes Cuprum T+1 leak, isTftAnalysisPayload, drivers_reply, TR on-demand memoryNotes, exhaustion temper, and abs deltas', async () => {
    const tft: TFTAnalysisResponse = {
      symbol: 'HG=F',
      direction: 'NEUTRAL',
      primary_forecast_return: 0.001,
      tactical_5d: { enabled: true, signal_active: false, stance: 'RANGE_BOUND' },
      prediction: {
        predicted_return_median: 0.02, // legacy T+1 bullish — MUST be ignored!
        predicted_return_q10: -0.01,
        predicted_return_q90: 0.04,
        predicted_price_median: 5.1,
        predicted_price_q10: 4.95,
        predicted_price_q90: 5.2,
        confidence_band_96: [4.8, 5.4],
        volatility_estimate: 0.015,
        quantiles: { '0.1': -0.02, '0.5': 0.001, '0.9': 0.02 },
        weekly_return: 0.001,
        weekly_price: 5.005,
        prediction_horizon_days: 5,
        reference_price: 5.0,
        daily_forecasts: [],
      },
    };
    expect(isTftAnalysisPayload(tft)).toBe(true);
    const shadow = synthesizeCommentaryFromTelemetry({ activeSymbol: 'HG=F', confidenceScore: 0.58 }, tft, 'en');
    expect(shadow?.ai_stance).toBe('NEUTRAL');
    expect(shadow?.companion_state?.confidence_band).toBe('high');

    // Crowded bull exhaustion tempers roaring molten_bull when 5D model is NOT bullish
    const ctx = buildCuprumContext(
      {
        symbol: 'HG=F',
        commentary: 'Balanced.',
        error: null,
        generated_at: '2026-12-31T10:00:00Z',
        ai_stance: 'BULLISH',
        generation_mode: 'ifm_k2',
        companion_state: {
          character: 'Cuprum',
          mood: 'molten_bull',
          stance: 'BULLISH',
          energy: 'calm',
          confidence_band: 'high',
          headline_quote: 'Warm.',
          cuprum_daily: { drivers_reply: 'Custom daily driver briefing.' },
        },
      },
      null,
      tft,
      false,
      undefined,
      null,
      {
        index: 0.4,
        label: 'Bullish',
        source: 'daily_v2',
        components: { llm_impact_avg: 0.4, finbert_pn_avg: 0.2, rule_sign_avg: 0.2, avg_confidence: 0.8, avg_relevance: 0.9, sample_size: 10 },
        trend: [],
        recent_articles: [],
        data_freshness: { newest: null, oldest: null, age_hours: 1, article_count_24h: 10, window_start: '', window_days: 7, article_count_window: 10 },
        catalyst_radar: {
          status: 'WATCH',
          cone_override_warning: true,
          exhaustion_warning: true,
          active_clusters: [],
          window_hours: 72,
          active_window_hours: 24,
          total_high_impact_articles: 4,
          generated_at: '2026-12-31T10:00:00Z',
        },
        generated_at: '2026-12-31T10:00:00Z',
      },
      'en',
    );
    expect(ctx.mood).toBe('tempered_neutral');
    const drvNode = resolveCuprumNode('drivers', ctx, { bond: 0, turn: 1, freshData: false, sameChoiceStreak: 0, lastChoiceId: null, storyStreak: 0, storiesTold: 0 });
    expect(drvNode?.speech).toBe('Custom daily driver briefing.');

    // Turkish on-demand memoryNotes preserved when cuprumDailyLocalized === false
    await loadLocale('tr');
    const trNode = resolveCuprumNode(
      'memory:2026-12-20',
      { ...ctx, cuprumDailyLocalized: false, memoryNotesLocalized: true, memoryNotes: { '2026-12-20': 'Özel Türkçe seans notu.' } },
      { bond: 0, turn: 1, freshData: false, sameChoiceStreak: 0, lastChoiceId: null, storyStreak: 0, storiesTold: 0 },
      'tr',
    );
    expect(trNode?.speech).toBe('Özel Türkçe seans notu.');

    // Stationary abs delta never divides by |last_value| near zero
    expect(relativeChangePercent({ basis: '5 sessions', kind: 'abs', last_value: 0.0001, change: 0.05, change_pct: null, as_of: null })).toBeNull();
  });

  it('renders Other features slice in ModelFocusPanel ribbon and windowEnd on X-axis', () => {
    const explain: ExplainResponse = {
      schema_version: 1,
      symbol: 'HG=F',
      reference_price_date: '2026-12-30',
      generated_at: '2026-12-31T00:00:00Z',
      run_id: 'r1',
      model: { checkpoint: 'tft.ckpt', trained_at: '2026-12-01T00:00:00Z' },
      horizon: { label: '5D', days: 5 },
      layout_hash: { encoder: 'a', decoder: 'b', static: 'c' },
      variable_selection: {
        method: 'vsn',
        encoder: [
          { feature: 'HG=F_ret1', weight: 0.25, label: 'Copper 1D', description: '', category: 'Momentum', time_horizon: '1d' },
          { feature: 'DX_Y_NYB_ret1', weight: 0.15, label: 'DXY 1D', description: '', category: 'Macro', time_horizon: '1d' },
        ],
        decoder: [],
        static: [],
      },
      attention: {
        method: 'tft_attention',
        step: { kind: 'first_forecast_day', horizon_index: 0 },
        window: { start: '2026-12-01', end: '2026-12-30', days: 2 },
        top_days: [],
        series: [
          { date: '2026-12-01', weight: 0.4 },
          { date: '2026-12-30', weight: 0.6 },
        ],
      },
      notes: '',
    };
    render(
      <PreferencesProvider>
        <ModelFocusPanel data={explain} />
      </PreferencesProvider>,
    );
    expect(screen.getByTestId('encoder-attribution-other')).toHaveAttribute('title', expect.stringContaining('Other features'));
    expect(screen.getAllByText('2026-12-30').length).toBeGreaterThanOrEqual(2);
  });

  it('fixes number formatting, Turkish LT gate note localization, and landing bearish stop direction', () => {
    expect(formatNumber('en', -0.004, 2)).toBe('0.00');
    expect(formatPercent('en', -0.00004, 2, { signed: true })).toBe('0.00%');
    expect(formatPrice('en', -1.5, 2)).toBe('-$1.50');
    expect(formatInt('en', 2.6)).toBe('3');
    expect(localizeGateNote('LT[60D] CSCV_PBO=0.62 > 0.50 - overfitting risk', 'tr')).toContain('UV[60D] CSCV PBO');
    expect(localizeGateNote('LT[60D] CSCV_PBO=0.62 > 0.50 - overfitting risk', 'tr')).toContain('aşırı uyum riski');
    expect(Number(TACTICAL_REGIMES.stress.invalidationLevel.replace('$', ''))).toBeGreaterThan(4.62);
  });

  it('handles 72h-only corroborated catalysts (distinct_sources_24h=1) and NEUTRAL cluster styling', () => {
    const tft: TFTAnalysisResponse = {
      symbol: 'HG=F',
      direction: 'NEUTRAL',
      primary_forecast_return: 0.001,
      prediction: {
        predicted_return_median: 0.001,
        predicted_return_q10: -0.01,
        predicted_return_q90: 0.01,
        predicted_price_median: 5.0,
        predicted_price_q10: 4.95,
        predicted_price_q90: 5.05,
        confidence_band_96: [4.8, 5.2],
        volatility_estimate: 0.015,
        quantiles: { '0.1': -0.02, '0.5': 0.001, '0.9': 0.02 },
        weekly_return: 0.001,
        weekly_price: 5.005,
        prediction_horizon_days: 5,
        reference_price: 5.0,
        daily_forecasts: [],
      },
    };
    const radar = {
      status: 'CATALYST_ACTIVE',
      cone_override_warning: true,
      volatility_risk_tier: 'HIGH',
      dominant_cluster: {
        event_type: 'supply_disruption',
        label: 'Supply Disruption',
        direction: 'BULLISH',
        article_count_72h: 3,
        article_count_24h: 1,
        distinct_sources: 3,
        distinct_sources_24h: 1,
        avg_impact: 0.72,
        max_abs_impact: 0.8,
        avg_relevance: 0.9,
        avg_confidence: 0.85,
        severity_score: 0.82,
        corroborated: true,
        latest_published_at: '2026-12-31T10:00:00Z',
        top_headlines: [],
      },
      active_clusters: [
        {
          event_type: 'supply_disruption',
          label: 'Supply Disruption',
          direction: 'BULLISH',
          article_count_72h: 3,
          article_count_24h: 1,
          distinct_sources: 3,
          distinct_sources_24h: 1,
          avg_impact: 0.72,
          max_abs_impact: 0.8,
          avg_relevance: 0.9,
          avg_confidence: 0.85,
          severity_score: 0.82,
          corroborated: true,
          latest_published_at: '2026-12-31T10:00:00Z',
          top_headlines: [],
        },
        {
          event_type: 'policy_support',
          label: 'Policy Support',
          direction: 'NEUTRAL',
          article_count_72h: 2,
          article_count_24h: 2,
          distinct_sources: 2,
          distinct_sources_24h: 2,
          avg_impact: 0.02,
          max_abs_impact: 0.65,
          avg_relevance: 0.85,
          avg_confidence: 0.8,
          severity_score: 0.55,
          corroborated: false,
          latest_published_at: '2026-12-31T09:00:00Z',
          top_headlines: [],
        },
      ],
      window_hours: 72,
      active_window_hours: 24,
      total_high_impact_articles: 5,
      generated_at: '2026-12-31T12:00:00Z',
    };

    const { unmount } = render(
      <MemoryRouter>
        <PreferencesProvider>
          <Tactical5DTicket
            tftAnalysis={tft}
            tftDegraded={false}
            tftDegradedMessage=""
            tftSignalDir="NEUTRAL"
            tftSignalLabel="NEUTRAL"
            tftBiasHeadline="HOLD ZONE"
            tftReturn={0.001}
            tftWeeklyQ10={-0.02}
            tftWeeklyQ90={0.02}
            tftQ10Price={4.9}
            tftQ90Price={5.1}
            tftReferencePrice={5.0}
            tftBaselineIsStale={false}
            tftStalenessDays={0}
            tftAnomaly={false}
            coneSkewRatio={1.0}
            coneSkewBadge={null}
            tftRiskPips={1}
            qMedianMarkerPct={50}
            qZeroMarkerPct={50}
            volStress={{ enabled: true, regime: 'CALM', har_vol5_pct: 3.0, stress_ratio: 1.0, risk_budget_mult: 1.0 }}
            volStressLabel="Calm"
            tactical5d={null}
            catalystRadar={radar}
            tftQualityGate={null}
            reliabilityUnavailable={false}
          />
        </PreferencesProvider>
      </MemoryRouter>,
    );
    expect(screen.getByTestId('catalyst-radar-callout')).toHaveTextContent('3 sources / 72h');
    expect(screen.getByTestId('catalyst-radar-callout')).not.toHaveTextContent('1 sources / 24h');
    unmount();

    const { container } = render(
      <QueryClientProvider client={new QueryClient()}>
        <PreferencesProvider>
          <NewsIntelligencePanel
            sentimentSummary={{
              index: 0.25,
              label: 'Bullish',
              source: 'daily_v2',
              components: { llm_impact_avg: 0.25, finbert_pn_avg: 0.1, rule_sign_avg: 0.1, avg_confidence: 0.8, avg_relevance: 0.9, sample_size: 5 },
              trend: [],
              recent_articles: [],
              data_freshness: { newest: null, oldest: null, age_hours: 1, article_count_24h: 3, window_start: '', window_days: 7, article_count_window: 5 },
              catalyst_radar: radar,
              generated_at: '2026-12-31T12:00:00Z',
            }}
          />
        </PreferencesProvider>
      </QueryClientProvider>,
    );
    // 72h-only corroborated cluster must still show Corroborated · 3 src on NewsCard
    expect(container.querySelector('[data-testid="news-corroborated-badge"]')).toHaveTextContent('Corroborated · 3 src');
    // NEUTRAL cluster severity score (55%) must use neutral tone, NOT cm-tone-bad
    const neutralPct = screen.getByText('55%');
    expect(neutralPct).toHaveClass('cm-tone-neutral');
    expect(neutralPct).not.toHaveClass('cm-tone-bad');
  });
});
