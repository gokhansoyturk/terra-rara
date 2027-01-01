import { useEffect, useState } from 'react';
import type { LivePriceResponse } from '../api';
import { DEFAULT_COPPER_SYMBOL } from '../config/instruments';
import { useLivePrice } from './useQueries';

const MAX_RECONNECT_ATTEMPTS = 3;
const RECONNECT_BACKOFF_MS = [3_000, 6_000, 12_000] as const;

export function resolveLivePriceWsUrl(symbol: string = DEFAULT_COPPER_SYMBOL): string | null {
  const query = `symbol=${encodeURIComponent(symbol)}`;
  const rawBase = (import.meta.env.VITE_API_URL as string | undefined) || '/api';
  if (/^https?:\/\//i.test(rawBase)) {
    const wsBase = rawBase.replace(/^http/i, 'ws').replace(/\/api\/?$/i, '').replace(/\/$/, '');
    return `${wsBase}/ws/live-price?${query}`;
  }
  if (typeof window === 'undefined' || !window.location) return null;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}/ws/live-price?${query}`;
}

interface WsTickPayload {
  symbol?: string;
  price?: number | null;
  previous_close?: number | null;
  change?: number | null;
  change_pct?: number | null;
  change_percent?: number | null;
  as_of?: string | null;
  timestamp?: number | null;
  received_at?: string | null;
  source?: string | null;
  quote_status?: string | null;
  delay_minutes?: number | null;
  unit?: string | null;
  error?: string | null;
}

/**
 * Streams canonical futures quotes over `/ws/live-price` with fail-open HTTP
 * `/api/live-price` baseline and bounded reconnection backoff.
 */
export function useLiveCopperQuote(symbol: string = DEFAULT_COPPER_SYMBOL) {
  const httpQuery = useLivePrice();
  const [wsQuote, setWsQuote] = useState<LivePriceResponse | null>(null);
  const [wsUpdatedAt, setWsUpdatedAt] = useState<number>(0);

  useEffect(() => {
    if (
      typeof window === 'undefined' ||
      typeof WebSocket === 'undefined' ||
      import.meta.env.MODE === 'test'
    ) {
      return undefined;
    }

    const wsUrl = resolveLivePriceWsUrl(symbol);
    if (!wsUrl) return undefined;

    let cancelled = false;
    let attempts = 0;
    let socket: WebSocket | null = null;
    let retryTimer: number | null = null;

    const clearRetry = () => {
      if (retryTimer !== null) {
        window.clearTimeout(retryTimer);
        retryTimer = null;
      }
    };

    const connect = () => {
      if (cancelled) return;
      try {
        socket = new WebSocket(wsUrl);
      } catch {
        return;
      }

      socket.onmessage = (event) => {
        if (cancelled) return;
        try {
          const msg = JSON.parse(String(event.data)) as WsTickPayload;
          if (typeof msg.price !== 'number' || !Number.isFinite(msg.price) || msg.price <= 0) {
            return;
          }
          attempts = 0;
          const derivedAsOf =
            msg.as_of ??
            (typeof msg.timestamp === 'number' && Number.isFinite(msg.timestamp) && msg.timestamp > 0
              ? new Date(msg.timestamp).toISOString()
              : msg.received_at ?? null);
          const nextStatus =
            msg.quote_status ??
            (msg.source === 'yahoo_finance_websocket' ? 'LIVE' : undefined);
          setWsQuote({
            symbol: msg.symbol || symbol,
            price: msg.price,
            previous_close:
              typeof msg.previous_close === 'number' && Number.isFinite(msg.previous_close)
                ? msg.previous_close
                : null,
            change:
              typeof msg.change === 'number' && Number.isFinite(msg.change) ? msg.change : null,
            change_pct:
              typeof msg.change_pct === 'number' && Number.isFinite(msg.change_pct)
                ? msg.change_pct
                : typeof msg.change_percent === 'number' && Number.isFinite(msg.change_percent)
                  ? msg.change_percent
                  : null,
            as_of: derivedAsOf,
            source: msg.source ?? null,
            quote_status: nextStatus ?? null,
            delay_minutes:
              typeof msg.delay_minutes === 'number' && Number.isFinite(msg.delay_minutes)
                ? msg.delay_minutes
                : null,
            unit: msg.unit ?? null,
            error: msg.error ?? null,
          });
          setWsUpdatedAt(Date.now());
        } catch {
          // Ignore malformed WS frames and keep current quote intact.
        }
      };

      socket.onerror = () => {
        if (cancelled) return;
        setWsQuote(null);
      };

      socket.onclose = () => {
        if (cancelled) return;
        setWsQuote(null);
        if (attempts < MAX_RECONNECT_ATTEMPTS) {
          const delay = RECONNECT_BACKOFF_MS[attempts] ?? RECONNECT_BACKOFF_MS[RECONNECT_BACKOFF_MS.length - 1];
          attempts += 1;
          clearRetry();
          retryTimer = window.setTimeout(connect, delay);
        }
      };
    };

    connect();

    return () => {
      cancelled = true;
      clearRetry();
      if (socket) {
        try {
          socket.close();
        } catch {
          // Ignore close errors during teardown.
        }
        socket = null;
      }
      setWsQuote(null);
    };
  }, [symbol]);

  return {
    data: wsQuote ?? httpQuery.data,
    dataUpdatedAt: wsQuote ? wsUpdatedAt : httpQuery.dataUpdatedAt,
    refetch: httpQuery.refetch,
    isFetching: httpQuery.isFetching,
  };
}
