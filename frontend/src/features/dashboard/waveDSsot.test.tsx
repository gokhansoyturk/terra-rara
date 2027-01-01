// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it } from 'vitest';
import { MemoryRouter } from 'react-router-dom';
import { PreferencesProvider } from '../../contexts/PreferencesContext';
import { EN_MESSAGES } from '../../i18n/locales/en';
import { TR_MESSAGES } from '../../i18n/locales/tr';
import { loadLocale } from '../../i18n/translations';
import { preparePriceChart, resolveEffective5DCorridor } from '../forecast/chart-data';
import { ModelFocusPanel } from '../../components/ModelFocusPanel';
import { LongTermOutlookPanel } from '../forecast/LongTermOutlookPanel';
import { CopperRadarCard } from './CopperRadarCard';
import { buildStructuralTakeaways } from './structuralTakeaways';
import { resolveCatalystEventRiskLevel, Tactical5DTicket } from './Tactical5DTicket';
import type { ExplainResponse, LongTermHorizonForecast, LongTermOutlookResponse, TFTAnalysisResponse } from '../../types';

afterEach(() => {
  cleanup();
  window.localStorage.removeItem('cm.locale');
});

describe('Wave D SSOT contracts', () => {
  it('unifies single canonical 5D stop across resolveEffective5DCorridor and Tactical5DTicket', () => {
    const forecast: TFTAnalysisResponse = {
      symbol: 'HG=F',
      direction: 'BULLISH',
      primary_forecast_return: 0.008,
      primary_forecast_q10: -0.04,
      primary_forecast_q90: 0.05,
      weekly_forecast: {
        horizon: '5D',
        expected_return: 0.008,
        q10_return: -0.04,
        q90_return: 0.05,
        calibrated: true,
        directional_corridor: {
          mode: 'bull_target',
          zone_low_return: 0.015,
          zone_high_return: 0.025,
          zone_low_price: 5.075,
          zone_high_price: 5.125,
          // Stale Q25 stop inside cached backend snapshot
          invalidation_return: -0.02,
          invalidation_price: 4.90,
        },
      },
      prediction: {
        predicted_return_median: 0.002,
        predicted_return_q10: -0.01,
        predicted_return_q90: 0.015,
        predicted_price_median: 5.01,
        predicted_price_q10: 4.95,
        predicted_price_q90: 5.075,
        confidence_band_96: [4.75, 5.30],
        volatility_estimate: 0.015,
        quantiles: { '0.1': -0.04, '0.5': 0.008, '0.9': 0.05 },
        weekly_return: 0.008,
        weekly_price: 5.04,
        prediction_horizon_days: 5,
        reference_price: 5.0,
        daily_forecasts: [],
      },
    };
    const tactical5d = {
      enabled: true,
      stance: 'BULLISH',
      signal_active: true,
      prob_bull: 0.58,
      prob_range: 0.24,
      prob_bear: 0.18,
      primary_scenario_return: 0.032,
      primary_scenario_price: 5.16,
      invalidation_return: -0.014,
      invalidation_price: 4.93,
      risk_reward_ratio: 2.29,
    };

    const corridor = resolveEffective5DCorridor(forecast, tactical5d);
    expect(corridor).not.toBeNull();
    expect(corridor?.invalidation_source).toBe('tactical_5d');
    expect(corridor?.invalidation_price).toBeCloseTo(4.93, 4);

    // preparePriceChart must NOT bypass resolveEffective5DCorridor with stale backend stop ($4.90)
    const chartData = preparePriceChart(
      [{ date: '2026-12-30', price: 5.0, sentiment_index: 0, sentiment_news_count: 1 }],
      forecast,
      30,
      tactical5d,
    );
    expect(chartData.corridorSummary?.invalidation_price).toBeCloseTo(4.93, 4);
    expect(chartData.corridorSummary?.invalidation_source).toBe('tactical_5d');

    // Fallback branch (no backendCorridor) rejects wrong-sign tactical stop and computes quantile price
    const noBackendForecast: TFTAnalysisResponse = {
      ...forecast,
      weekly_forecast: { ...forecast.weekly_forecast!, directional_corridor: null },
    };
    const badSignCorridor = resolveEffective5DCorridor(noBackendForecast, {
      ...tactical5d,
      invalidation_return: 0.02, // wrong sign for BULLISH
      invalidation_price: 5.10,
    });
    expect(badSignCorridor?.invalidation_source).toBe('quantile_corridor');
    expect(badSignCorridor?.invalidation_return).toBeLessThan(0);

    // Missing tactical invalidation_price computes from tactical return (never mixes Q25 price)
    const noPxCorridor = resolveEffective5DCorridor(noBackendForecast, {
      ...tactical5d,
      invalidation_return: -0.014,
      invalidation_price: null,
    });
    expect(noPxCorridor?.invalidation_source).toBe('tactical_5d');
    expect(noPxCorridor?.invalidation_price).toBeCloseTo(5.0 * (1 - 0.014), 4);

    // ELEVATED catalyst with cone_override_warning must NOT overstate Event Risk as HIGH
    expect(
      resolveCatalystEventRiskLevel(
        { enabled: true, regime: 'CALM' },
        {
          status: 'WATCH',
          cone_override_warning: true,
          volatility_risk_tier: 'ELEVATED',
          active_clusters: [],
          window_hours: 72,
          active_window_hours: 24,
          total_high_impact_articles: 2,
          generated_at: '2026-12-31T12:00:00Z',
        },
      ),
    ).toBe('ELEVATED');

    render(
      <MemoryRouter>
        <PreferencesProvider>
          <Tactical5DTicket
            tftAnalysis={forecast}
            tftDegraded={false}
            tftDegradedMessage=""
            tftSignalDir="BULLISH"
            tftSignalLabel="BULLISH"
            tftBiasHeadline="+ BULLISH SETUP"
            tftReturn={0.008}
            tftWeeklyQ10={-0.04}
            tftWeeklyQ90={0.05}
            tftQ10Price={4.80}
            tftQ90Price={5.25}
            tftReferencePrice={5.0}
            tftBaselineIsStale={true}
            tftStalenessDays={0}
            tftInvalidReasons={['newer_promoted_model']}
            tftAnomaly={false}
            coneSkewRatio={1.25}
            coneSkewBadge={null}
            tftRiskPips={2}
            qMedianMarkerPct={53}
            qZeroMarkerPct={44}
            volStress={{
              enabled: true,
              regime: 'CALM',
              har_vol5_pct: 3.6,
              stress_ratio: 1.11,
              risk_budget_mult: 0.94,
            }}
            volStressLabel="Calm"
            tactical5d={tactical5d}
            catalystRadar={{
              status: 'CATALYST_ACTIVE',
              cone_override_warning: true,
              volatility_risk_tier: 'HIGH',
              dominant_cluster: {
                event_type: 'supply_disruption',
                label: 'Supply Disruption',
                direction: 'BULLISH',
                article_count_72h: 7,
                article_count_24h: 4,
                distinct_sources: 7,
                avg_impact: 0.8,
                max_abs_impact: 0.9,
                avg_relevance: 0.9,
                avg_confidence: 0.9,
                severity_score: 0.9,
                corroborated: true,
                latest_published_at: '2026-12-31T10:00:00Z',
                top_headlines: [],
              },
              active_clusters: [],
              window_hours: 72,
              active_window_hours: 24,
              total_high_impact_articles: 7,
              generated_at: '2026-12-31T12:00:00Z',
            }}
            tftQualityGate={null}
            reliabilityUnavailable={false}
          />
        </PreferencesProvider>
      </MemoryRouter>,
    );

    // Both corridor strip and scenario card agree on $4.93 (NOT stale $4.90)
    expect(screen.getByTestId('tft-5d-corridor')).toHaveTextContent('Stop $4.93');
    expect(screen.getByTestId('tactical-5d-scenario-readout')).toHaveTextContent('($4.93)');
    // Stale badge renders even when staleness_days === 0 due to invalid_reasons
    expect(screen.getByTestId('tft-stale-badge')).toHaveTextContent('Stale snapshot');
    // Screenshot issue #3: calmly distinguishes Price Stress from Event Risk
    expect(screen.getByTestId('har-gjr-stress-readout')).toHaveTextContent(/Price Stress:\s*Calm/i);
    expect(screen.getByTestId('catalyst-event-risk-badge')).toHaveTextContent(/Event Risk: High/i);
  });

  it('uses ±0.25 deadband for ModelFocusPanel pillar tension pills', () => {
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
        encoder: [{ feature: 'HG=F_ret1', weight: 0.5, label: 'Copper 1D', description: '', category: 'Momentum', time_horizon: '1d' }],
        decoder: [],
        static: [],
      },
      attention: {
        method: 'tft_attention',
        step: { kind: 'first_forecast_day', horizon_index: 0 },
        window: { start: '2026-12-01', end: '2026-12-30', days: 1 },
        top_days: [],
        series: [{ date: '2026-12-30', weight: 1 }],
      },
      notes: '',
    };
    const tft: TFTAnalysisResponse = {
      tactical_5d: {
        enabled: true,
        stance: 'RANGE_BOUND',
        z_dir: 0.26, // > 0.25 -> bullish
        z_phys: -0.09, // inside [-0.25, 0.25] -> flat neutral
      },
    };
    render(
      <PreferencesProvider>
        <ModelFocusPanel data={explain} tftAnalysis={tft} />
      </PreferencesProvider>,
    );
    const finPill = screen.getByText('Financial').closest('.cm-xai-dir-pill');
    const physPill = screen.getByText('Physical').closest('.cm-xai-dir-pill');
    expect(finPill).toHaveClass('is-bull');
    expect(physPill).toHaveClass('is-flat');
  });

  it('highlights the 50/100 equilibrium ring on CopperRadarCard', () => {
    const { container } = render(
      <PreferencesProvider>
        <CopperRadarCard
          scorecard={{
            composite_score: 0.0,
            composite_stance: 'NEUTRAL',
            pillars: {
              trend_structure: { key: 'trend_structure', label: 'Trend', score: 0, score_pct: 50, stance: 'NEUTRAL', summary: '', metrics: [] },
              usd_macro: { key: 'usd_macro', label: 'USD', score: 0, score_pct: 50, stance: 'NEUTRAL', summary: '', metrics: [] },
              china_industrial_demand: { key: 'china_industrial_demand', label: 'China', score: 0, score_pct: 50, stance: 'NEUTRAL', summary: '', metrics: [] },
            },
          }}
        />
      </PreferencesProvider>,
    );
    const rings = container.querySelectorAll('.cm-radar-ring');
    expect(rings).toHaveLength(4);
    expect(rings[1]).toHaveClass('cm-radar-ring--mid');
    expect(rings[2]).not.toHaveClass('cm-radar-ring--mid');
  });

  it('prefers backend SSOT structural takeaways, invalidation_spec, balance band, Net SR 4bp, and feed health warning', async () => {
    await loadLocale('tr');
    const forecast: LongTermHorizonForecast = {
      horizon_key: '60D',
      horizon_label: '1 Quarter (60D)',
      horizon_days: 60,
      horizon_weeks: 12,
      reference_price: 5.0,
      target_price_q50: 5.05,
      expected_return: 0.01,
      expected_return_pct: 1.0,
      expected_log_return: 0.01,
      price_q10: 4.5,
      price_q25: 4.75,
      price_q75: 5.35,
      price_q90: 5.6,
      return_q10: -0.1,
      return_q25: -0.05,
      return_q75: 0.07,
      return_q90: 0.12,
      stance: 'NEUTRAL',
      signal_active: false,
      prob_bullish: 0.35,
      prob_neutral: 0.4,
      prob_bearish: 0.25,
      conviction: 0.18,
      conviction_label: 'LOW',
      regime_threshold_pct: 5.0,
      balance_band_low: 4.82,
      balance_band_high: 5.18,
      invalidation_spec: {
        mode: 'breakout_watch',
        price_low: 4.75,
        price_high: 5.35,
        return_low: -0.05,
        return_high: 0.07,
        driver_feature: 'dxy_ret26',
        driver_label: 'US Dollar 26W Trend',
        driver_direction: 'BEARISH',
      },
      structural_tailwinds: [
        { id: 'tw-1', kind: 'committee_consensus', direction: 'TAILWIND', ratio_num: 3, ratio_den: 3, lean: 'BULLISH', conviction_label: 'MEDIUM' },
      ],
      structural_headwinds: [
        { id: 'hw-1', kind: 'hold_zone', direction: 'HEADWIND', lean: 'NEUTRAL' },
      ],
      components: {
        macro_ridge_return: 0.0,
        theta_damped_return: 0.0,
        macro_ridge_weight: 0.3,
        theta_weight: 0.1,
        realized_vol_annualized: 0.2,
        horizon_vol: 0.1,
        cqr_q10_width: 0.09,
        cqr_q90_width: 0.11,
      },
      key_drivers: [],
    };

    const enTw = buildStructuralTakeaways(forecast, null, 'en', (k) => EN_MESSAGES[k] ?? k);
    expect(enTw.tailwinds[0].text).toContain('3 of 3');
    expect(enTw.headwinds[0].text).toContain('breakout');

    const trTw = buildStructuralTakeaways(forecast, null, 'tr', (k) => TR_MESSAGES[k] ?? k);
    expect(trTw.tailwinds[0].text).toContain("3'ü");

    // Verify Turkish possessive morphology across cardinalities n=2, 3, 4, 5
    const trMulti = buildStructuralTakeaways(
      {
        ...forecast,
        structural_tailwinds: [
          { id: 'c2', kind: 'committee_consensus', direction: 'TAILWIND', ratio_num: 2, ratio_den: 2, lean: 'BULLISH', conviction_label: 'LOW' },
          { id: 'c5', kind: 'committee_consensus', direction: 'TAILWIND', ratio_num: 5, ratio_den: 5, lean: 'BULLISH', conviction_label: 'HIGH' },
        ],
        structural_headwinds: [
          { id: 'p3', kind: 'pillars_balance', direction: 'HEADWIND', ratio_num: 3, ratio_den: 5, feature_keys: ['usd_macro'], labels: ['USD & Macro'] },
          { id: 'p4', kind: 'pillars_balance', direction: 'HEADWIND', ratio_num: 4, ratio_den: 5, feature_keys: ['usd_macro'], labels: ['USD & Macro'] },
          { id: 'p5', kind: 'pillars_balance', direction: 'HEADWIND', ratio_num: 5, ratio_den: 5, feature_keys: ['usd_macro'], labels: ['USD & Macro'] },
        ],
      },
      null,
      'tr',
      (k) => TR_MESSAGES[k] ?? k,
    );
    expect(trMulti.tailwinds[0].text).toContain("2'si");
    expect(trMulti.tailwinds[1].text).toContain("5'i");
    expect(trMulti.headwinds[0].text).toContain("3'ü");
    expect(trMulti.headwinds[1].text).toContain("4'ü");
    expect(trMulti.headwinds[2].text).toContain("5'i");

    const outlook: LongTermOutlookResponse = {
      status: 'ok',
      symbol: 'HG=F',
      as_of_date: '2026-12-30',
      model_version: 'lt_committee_v5',
      source: 'snapshot',
      current_price: 5.0,
      available_horizons: ['60D'],
      default_horizon: '60D',
      data_window: {
        start_date: '2012-01-06',
        end_date: '2026-12-30',
        weekly_bars: 780,
        years_covered: 15.0,
        fred_macro_enabled: true,
        oecd_cli_enabled: true,
        fred_series_loaded: 6,
        fred_series_expected: 7,
        missing_macro_series: ['INDPRO'],
        physical_data_enabled: true,
        cot_positioning_enabled: true,
        symbols_used: ['HG=F'],
      },
      horizons: { '60D': forecast },
      validation: {
        '60D': {
          horizon_key: '60D',
          horizon_weeks: 12,
          purge_gap_weeks: 12,
          annualisation: 4,
          n_folds: 10,
          n_purged_oos_samples: 400,
          n_non_overlapping_samples: 35,
          directional_accuracy: 0.55,
          non_overlapping_da: 0.54,
          mae_vs_naive_zero: 0.99,
          mae_vs_theta: 0.98,
          theta_directional_accuracy: 0.5,
          sharpe_ratio: 0.1,
          multi_offset_net_sharpe_4bp: 0.42,
          non_overlapping_sharpe: 0.1,
          pi80_coverage: 0.8,
          pi50_coverage: 0.5,
          pinball_loss_mean: 0.02,
          pinball_skill_vs_empirical: 0.03,
          brier_score: 0.2,
          regime_accuracy: 0.5,
          quantile_crossing_rate: 0.0,
          folds: [],
        },
      },
    };

    render(
      <PreferencesProvider>
        <LongTermOutlookPanel data={outlook} />
      </PreferencesProvider>,
    );
    expect(screen.getByText('$4.82 – $5.18')).toBeInTheDocument();
    expect(screen.getByTestId('lt-invalidation-trigger')).toHaveTextContent('Breakout Watch');
    expect(screen.getByTestId('lt-invalidation-trigger')).toHaveTextContent('US Dollar 26W Trend');
    expect(screen.getByTestId('long-term-validation-badge')).toHaveTextContent('Net SR (4bp) 0.42');
    const details = screen.getByTestId('lt-technical-details') as HTMLDetailsElement;
    details.open = true;
    expect(screen.getByTestId('lt-feed-health-warning')).toHaveTextContent('INDPRO');
    expect(details).toHaveTextContent('FRED 6/7 · OECD');
  });
});
