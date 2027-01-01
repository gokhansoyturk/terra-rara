// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { PreferencesProvider } from '../../contexts/PreferencesContext';
import { loadLocale } from '../../i18n/translations';
import { resolveSpotQuote } from '../../utils/quote';
import { DeskCommandBar } from './DeskCommandBar';
import { MetalsTickerStrip } from './MetalsTickerStrip';
import { preparePriceChart } from '../forecast/chart-data';
import { aggregateTinyLeaves, formatTilePrice, type HeatmapData, type HeatmapNode } from '../heatmap/heatmap-layout';
import {
  formatYahooQuoteTicker,
  getColorForChange,
  getInstrumentMarketSession,
} from '../heatmap/heatmap-utils';
import { Sparkline } from '../heatmap/Sparkline';
import * as api from '../../api';
import type { TFTAnalysisResponse } from '../../types';

vi.mock('../../api', async () => {
  const actual = await vi.importActual<typeof import('../../api')>('../../api');
  return {
    ...actual,
    fetchMarketHeatmap: vi.fn(),
    fetchMarketPrices: vi.fn(),
  };
});

beforeEach(() => {
  vi.clearAllMocks();
  window.localStorage.clear();
});

afterEach(() => {
  cleanup();
  window.localStorage.removeItem('cm.locale');
});

describe('Wave F live quote, ticker fallback, chart bridge, and heatmap rigor', () => {
  it('resolves honest spot quote status, true delta, 2-bar settled fallback, and quote-only asOf', () => {
    const history = [
      { date: '2026-12-29', price: 4.5 },
      { date: '2026-12-30', price: 4.6 },
    ];

    const live = resolveSpotQuote(
      {
        symbol: 'HG=F',
        price: 4.72,
        previous_close: 4.62,
        change: 0.1,
        change_pct: 2.1645,
        as_of: '2026-12-31T14:20:00Z',
        source: 'yfinance_info',
        quote_status: 'LIVE',
        delay_minutes: 0,
        unit: 'USD/lb',
        error: null,
      },
      history,
    );
    expect(live.status).toBe('LIVE');
    expect(live.asOf).toBe('2026-12-31T14:20:00Z');
    expect(live.previousClose).toBeCloseTo(4.62);
    expect(live.change?.percent).toBeCloseTo(2.1645);
    expect(live.unit).toBe('USD/lb');

    // Settled DB close matching last history bar must compute 2-bar delta vs 4.50, never 0.00%
    const settled = resolveSpotQuote(
      {
        symbol: 'HG=F',
        price: 4.6,
        quote_status: 'SETTLED',
        source: 'db_close',
        as_of: '2026-12-30',
        error: null,
      },
      history,
    );
    expect(settled.status).toBe('SETTLED');
    expect(settled.previousClose).toBeCloseTo(4.5);
    expect(settled.change?.percent).toBeCloseTo((4.6 / 4.5 - 1) * 100);
    expect(settled.asOf).toBe('2026-12-30');

    // Same-day ingested live payload compares against prevHist, not itself
    const sameDay = resolveSpotQuote(
      {
        symbol: 'HG=F',
        price: 4.6,
        as_of: '2026-12-30T16:00:00Z',
        error: null,
      },
      history,
    );
    expect(sameDay.status).toBe('DELAYED');
    expect(sameDay.previousClose).toBeCloseTo(4.5);

    // Null live price falls back to settled 2-bar close
    const histFallback = resolveSpotQuote(null, history);
    expect(histFallback.status).toBe('SETTLED');
    expect(histFallback.price).toBeCloseTo(4.6);
    expect(histFallback.previousClose).toBeCloseTo(4.5);
    expect(histFallback.asOf).toBe('2026-12-30');
  });

  it('renders honest beacons and Model Ref prefix in DeskCommandBar (EN & TR)', async () => {
    vi.mocked(api.fetchMarketHeatmap).mockResolvedValue({ children: [] });
    vi.mocked(api.fetchMarketPrices).mockResolvedValue({ symbols: {} });

    const renderBar = (status: 'LIVE' | 'DELAYED' | 'SETTLED' | 'STALE') => {
      const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      return render(
        <QueryClientProvider client={qc}>
          <MemoryRouter>
            <PreferencesProvider>
              <DeskCommandBar
                symbol="HG=F"
                quotePrice={4.72}
                latestHistoryPrice={4.6}
                livePrice={4.72}
                quoteChange={{ delta: 0.12, percent: 2.61, tone: 'positive' }}
                quoteStatus={status}
                quoteAsOf="2026-12-31T14:20:00Z"
                unitLabel="USD/lb"
                stressValue="Calm"
                stressBadge="100%"
                stressTone="good"
                referenceDate="2026-12-30"
                activeTab="desk"
                onTabChange={vi.fn()}
                isRefreshing={false}
                onRefresh={vi.fn()}
              />
            </PreferencesProvider>
          </MemoryRouter>
        </QueryClientProvider>,
      );
    };

    const { unmount } = renderBar('DELAYED');
    expect(screen.getByText('DELAYED')).toBeInTheDocument();
    expect(screen.getByText('Model Ref 2026-12-30 UTC')).toBeInTheDocument();
    unmount();

    renderBar('STALE');
    expect(screen.getByText('STALE')).toHaveClass('cm-tone-bad');
    cleanup();

    await loadLocale('tr');
    window.localStorage.setItem('cm.locale', 'tr');
    renderBar('DELAYED');
    expect(screen.getByText('GECİKMELİ')).toBeInTheDocument();
    expect(screen.getByText('Model Ref 2026-12-30 UTC')).toBeInTheDocument();
  });

  it('merges partial heatmap quotes with /api/market-prices fallback and formats DXY without $', async () => {
    vi.mocked(api.fetchMarketHeatmap).mockResolvedValue({
      children: [
        { name: 'GC=F', price: 2945.2, changePercent: 0.85 },
        { name: 'DX-Y.NYB', price: 104.1, changePercent: -0.25 },
      ],
    });
    vi.mocked(api.fetchMarketPrices).mockResolvedValue({
      symbols: {
        'SI=F': { price: 32.45, change: -1.1, date: '2026-12-31T14:00:00Z' },
        'CL=F': { price: 69.8, change: 0.42, date: '2026-12-31T14:00:00Z' },
      },
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <PreferencesProvider>
          <MetalsTickerStrip />
        </PreferencesProvider>
      </QueryClientProvider>,
    );

    await waitFor(() => {
      expect(api.fetchMarketPrices).toHaveBeenCalledTimes(1);
      expect(screen.getAllByText('Silver').length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.getAllByText('$2,945').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('$32.45').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('104.10').length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText('$104.10')).not.toBeInTheDocument();
  });

  it('anchors the forecast bridge point to prediction.reference_price when present', () => {
    const history = [
      { date: '2026-12-29', price: 4.5, sentiment_index: null, sentiment_news_count: null },
      { date: '2026-12-30', price: 4.6, sentiment_index: null, sentiment_news_count: null },
    ];
    const forecast: TFTAnalysisResponse = {
      symbol: 'HG=F',
      direction: 'BULLISH',
      prediction: {
        predicted_return_median: 0.01,
        predicted_return_q10: -0.01,
        predicted_return_q90: 0.03,
        predicted_price_median: 4.7,
        predicted_price_q10: 4.6,
        predicted_price_q90: 4.8,
        confidence_band_96: [4.5, 4.9],
        volatility_estimate: 0.01,
        quantiles: {},
        weekly_return: 0.02,
        weekly_price: 4.75,
        prediction_horizon_days: 5,
        reference_price: 4.65,
        reference_price_date: '2026-12-30',
        daily_forecasts: [
          {
            day: 5,
            forecast_date: '2027-01-06',
            daily_return: 0.004,
            cumulative_return: 0.02,
            price_median: 4.743,
            price_q10: 4.55,
            price_q90: 4.92,
            price_q02: 4.4,
            price_q98: 5.05,
          },
        ],
      },
    };
    const chart = preparePriceChart(history, forecast, 30);
    const bridge = chart.rows[1];
    expect(bridge.price).toBe(4.6); // observed close preserved
    expect(bridge.priceMedian).toBe(4.65); // forecast bridge anchored to reference_price
    expect(bridge.priceQ10).toBe(4.65);
    expect(bridge.priceQ90).toBe(4.65);
  });

  it('formats heatmap prices by instrument unit/currency and fixes Yahoo international URLs', () => {
    expect(formatTilePrice(4.25, 'en', { name: '^TNX', quoteUnit: 'yield_pct' })).toBe('4.25%');
    expect(formatTilePrice(104.1, 'en', { name: 'DX-Y.NYB', quoteUnit: 'index_pts' })).toBe('104.10');
    expect(formatTilePrice(0.6543, 'en', { name: 'AUDUSD=X', quoteUnit: 'fx_rate' })).toBe('0.6543');
    expect(formatTilePrice(385.5, 'en', { name: 'GLEN.L' })).toBe('385.5p');
    expect(formatTilePrice(18.4, 'en', { name: 'LUN.TO' })).toBe('C$18.40');
    expect(formatTilePrice(16.2, 'en', { name: '2899.HK' })).toBe('HK$16.20');
    expect(formatTilePrice(3.55, 'en', { name: 'S32.AX' })).toBe('A$3.55');
    expect(formatTilePrice(142.5, 'en', { name: 'KGH.WA' })).toBe('142.50 zł');
    expect(formatTilePrice(321.4, 'en', { name: 'BOL.ST' })).toBe('321.40 kr');
    expect(formatTilePrice(4.65, 'en', { name: 'HG=F', currency: 'USD', quoteUnit: 'currency' })).toBe('$4.65');

    expect(formatYahooQuoteTicker('BRK.B')).toBe('BRK-B');
    expect(formatYahooQuoteTicker('GLEN.L')).toBe('GLEN.L');
    expect(formatYahooQuoteTicker('LUN.TO')).toBe('LUN.TO');
    expect(formatYahooQuoteTicker('2899.HK')).toBe('2899.HK');
    expect(formatYahooQuoteTicker('S32.AX')).toBe('S32.AX');
    expect(formatYahooQuoteTicker('KGH.WA')).toBe('KGH.WA');
    expect(formatYahooQuoteTicker('BOL.ST')).toBe('BOL.ST');
    expect(formatYahooQuoteTicker('DX-Y.NYB')).toBe('DX-Y.NYB');
  });

  it('colors 3M Sparkline by its own 3M trajectory and scales heatmap colors by daily vol', () => {
    const { container, rerender } = render(<Sparkline values={[100, 102, 108]} positive={false} />);
    expect(container.querySelector('polyline')?.getAttribute('stroke')).toBe('#34d399');

    rerender(<Sparkline values={[100, 96, 92]} positive />);
    expect(container.querySelector('polyline')?.getAttribute('stroke')).toBe('#fb7185');

    rerender(<Sparkline values={[100, 100.01, 100.02]} positive />);
    expect(container.querySelector('polyline')?.getAttribute('stroke')).toBe('#94a3b8');

    // Low-vol SHY (+0.4%, sigma=0.16) saturates at full green; high-vol miner (+0.4%, sigma=3.5) stays muted
    const lowVol = getColorForChange(0.4, 'regular', 0.16);
    const highVol = getColorForChange(0.4, 'regular', 3.5);
    expect(lowVol).toBe('rgb(18,196,91)');
    expect(highVol).not.toBe(lowVol);
    expect(getColorForChange(0.002, 'regular', 0.5)).toBe('#3a4452');
  });

  it('tracks venue-specific trading sessions for futures, FX, and London equities', () => {
    // Wednesday 02:00 UTC (Tuesday 21:00 ET): NYSE closed, COMEX Globex futures & FX active
    const wedNightUtc = new Date('2026-11-11T02:00:00Z');
    expect(getInstrumentMarketSession({ name: 'HG=F', instrumentType: 'future' }, wedNightUtc)).toBe('regular');
    expect(getInstrumentMarketSession({ name: 'GC=F', instrumentType: 'future' }, wedNightUtc)).toBe('regular');
    expect(getInstrumentMarketSession({ name: 'AUDUSD=X', instrumentType: 'currency' }, wedNightUtc)).toBe('regular');
    expect(getInstrumentMarketSession({ name: 'FCX', instrumentType: 'equity' }, wedNightUtc)).toBe('closed');

    // Wednesday 10:00 UTC (10:00 London, 05:00 ET): London open, NYSE pre-market
    const lonOpen = new Date('2026-11-11T10:00:00Z');
    expect(getInstrumentMarketSession({ name: 'GLEN.L', instrumentType: 'equity' }, lonOpen)).toBe('regular');
    expect(getInstrumentMarketSession({ name: 'FCX', instrumentType: 'equity' }, lonOpen)).toBe('pre');
  });

  it('computes exact weighted average in aggregateTinyLeaves when total leaf weight < 1', () => {
    const tree: HeatmapNode = {
      id: 'root',
      name: 'Root',
      children: [
        {
          id: 'g',
          name: 'Group',
          children: [
            {
              id: 'sg',
              name: 'Sub',
              children: [
                { id: 'big', name: 'BIG', weight: 100, changePercent: 0 },
                { id: 't1', name: 'T1', weight: 0.1, changePercent: 10 },
                { id: 't2', name: 'T2', weight: 0.1, changePercent: 20 },
              ],
            },
          ],
        },
      ],
    };
    const out = aggregateTinyLeaves(tree, 100, 100, 50);
    const sub = (out.children![0] as HeatmapNode).children![0] as HeatmapNode;
    const agg = (sub.children as HeatmapData[]).find((c) => Boolean(c.aggregateCount))!;
    expect(agg.weight).toBeCloseTo(0.2);
    expect(agg.changePercent).toBeCloseTo(15.0);
  });
});
