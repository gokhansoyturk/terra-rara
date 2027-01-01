const TOOLTIP_WIDTH = 292;
const TOOLTIP_HEIGHT = 154;
const TOOLTIP_GAP = 14;
export const HEATMAP_PANEL_WIDTH = 300;
export const HEATMAP_PANEL_DEFAULT_HEIGHT = 316;
export const HEATMAP_PANEL_MAX_HEIGHT = 360;
const PANEL_GAP = 18;
const PANEL_POINTER_Y_OFFSET = 48;

export type MarketSession = 'regular' | 'pre' | 'after' | 'closed';

export interface MarketSessionInfo {
  session: MarketSession;
  isRegularOpen: boolean;
  label: string;
}

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'] as const;
const NY_CLOCK = new Intl.DateTimeFormat('en-US', {
  timeZone: 'America/New_York',
  weekday: 'short',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23',
});

const ZONE_FORMATTERS = new Map<string, Intl.DateTimeFormat>();

function getZoneClock(timeZone: string, now: Date) {
  let formatter = ZONE_FORMATTERS.get(timeZone);
  if (!formatter) {
    formatter = new Intl.DateTimeFormat('en-US', {
      timeZone,
      weekday: 'short',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    });
    ZONE_FORMATTERS.set(timeZone, formatter);
  }
  const parts = Object.fromEntries(formatter.formatToParts(now).map((part) => [part.type, part.value]));
  return {
    dow: WEEKDAYS.indexOf(parts.weekday as (typeof WEEKDAYS)[number]),
    year: Number(parts.year),
    month: Number(parts.month),
    day: Number(parts.day),
    minutes: (Number(parts.hour) % 24) * 60 + Number(parts.minute),
  };
}

function isGoodFriday(year: number, month: number, day: number): boolean {
  const a = year % 19;
  const b = Math.floor(year / 100);
  const c = year % 100;
  const d = Math.floor(b / 4);
  const e = b % 4;
  const f = Math.floor((b + 8) / 25);
  const g = Math.floor((b - f + 1) / 3);
  const h = (19 * a + b - d - g + 15) % 30;
  const i = Math.floor(c / 4);
  const k = c % 4;
  const l = (32 + 2 * e + 2 * i - h - k) % 7;
  const m = Math.floor((a + 11 * h + 22 * l) / 451);
  const easterMonth = Math.floor((h + l - 7 * m + 114) / 31);
  const easterDay = ((h + l - 7 * m + 114) % 31) + 1;
  const goodFriday = new Date(Date.UTC(year, easterMonth - 1, easterDay - 2));
  return goodFriday.getUTCMonth() + 1 === month && goodFriday.getUTCDate() === day;
}

function isCmeHoliday(year: number, month: number, day: number, dow: number): boolean {
  if (month === 1 && day === 1) return true;
  if (month === 12 && day === 25) return true;
  if (month === 12 && day === 31 && dow === 5) return true;
  return isGoodFriday(year, month, day);
}

function isNyseHoliday(year: number, month: number, day: number, dow: number): boolean {
  // Observed fixed holidays: New Year's (including Dec 31 if Jan 1 falls on Sat), Juneteenth, July 4, Christmas
  if (month === 12 && day === 31 && dow === 5) return true;
  for (const [m, d] of [[1, 1], [6, 19], [7, 4], [12, 25]] as const) {
    const baseDow = new Date(Date.UTC(year, m - 1, d)).getUTCDay();
    const obsDay = baseDow === 6 ? d - 1 : baseDow === 0 ? d + 1 : d;
    const obs = new Date(Date.UTC(year, m - 1, obsDay));
    if (obs.getUTCFullYear() === year && obs.getUTCMonth() + 1 === month && obs.getUTCDate() === day) return true;
  }
  // Floating weekday holidays: MLK (3rd Mon Jan), Presidents (3rd Mon Feb), Memorial (last Mon May), Labor (1st Mon Sep), Thanksgiving (4th Thu Nov)
  if (month === 1 && dow === 1 && day >= 15 && day <= 21) return true;
  if (month === 2 && dow === 1 && day >= 15 && day <= 21) return true;
  if (month === 5 && dow === 1 && day >= 25) return true;
  if (month === 9 && dow === 1 && day <= 7) return true;
  if (month === 11 && dow === 4 && day >= 22 && day <= 28) return true;
  return isGoodFriday(year, month, day);
}

/**
 * Classifies the US cash equity market clock (`America/New_York`, 09:30-16:00 regular session).
 * Extended / closed hours render the matte Milky Way palette; open hours boost tile vibrancy.
 */
export function getMarketSessionState(now: Date = new Date()): MarketSessionInfo {
  const parts = Object.fromEntries(NY_CLOCK.formatToParts(now).map((part) => [part.type, part.value]));
  const dow = WEEKDAYS.indexOf(parts.weekday as (typeof WEEKDAYS)[number]);
  const year = Number(parts.year);
  const month = Number(parts.month);
  const day = Number(parts.day);
  const hour = Number(parts.hour) % 24;
  const minute = Number(parts.minute);

  if (dow <= 0 || dow === 6 || isNyseHoliday(year, month, day, dow)) {
    return { session: 'closed', isRegularOpen: false, label: 'Market closed · Muted palette' };
  }

  const minutes = hour * 60 + minute;
  if (minutes >= 570 && minutes < 960) {
    return { session: 'regular', isRegularOpen: true, label: 'Market open · Live palette' };
  }
  if (minutes >= 240 && minutes < 570) {
    return { session: 'pre', isRegularOpen: false, label: 'Pre-market · Muted palette' };
  }
  if (minutes >= 960 && minutes < 1200) {
    return { session: 'after', isRegularOpen: false, label: 'After-hours · Muted palette' };
  }
  return { session: 'closed', isRegularOpen: false, label: 'Market closed · Muted palette' };
}

export function isNonUsCashInstrument(instrument: { name?: string | null; instrumentType?: string | null }): boolean {
  const sym = (instrument.name || '').trim().toUpperCase();
  const type = (instrument.instrumentType || '').trim().toLowerCase();
  if (sym.endsWith('=F') || sym.endsWith('=X') || sym === 'DX-Y.NYB') return true;
  if (type === 'future' || type === 'currency') return true;
  return /\.(L|ST|WA|HK|AX)$/.test(sym);
}

/**
 * Classifies session status by the instrument's primary venue clock (23h Globex
 * futures, 24x5 FX, London/Stockholm/Warsaw/HK/Sydney cash equities, NYSE default).
 */
export function getInstrumentMarketSession(
  instrument: { name?: string | null; instrumentType?: string | null },
  now: Date = new Date(),
): MarketSession {
  const sym = (instrument.name || '').trim().toUpperCase();
  const type = (instrument.instrumentType || '').trim().toLowerCase();

  if (sym.endsWith('=F') || type === 'future') {
    const ny = getZoneClock('America/New_York', now);
    if (isCmeHoliday(ny.year, ny.month, ny.day, ny.dow)) return 'closed';
    if (ny.dow === 6) return 'closed';
    if (ny.dow === 0) return ny.minutes >= 1080 ? 'regular' : 'closed';
    if (ny.dow === 5 && ny.minutes >= 1020) return 'closed';
    if (ny.minutes >= 1020 && ny.minutes < 1080) return 'after';
    return 'regular';
  }

  if (sym.endsWith('=X') || sym === 'DX-Y.NYB' || type === 'currency') {
    const ny = getZoneClock('America/New_York', now);
    if (ny.dow === 6) return 'closed';
    if (ny.dow === 0 && ny.minutes < 1020) return 'closed';
    if (ny.dow === 5 && ny.minutes >= 1020) return 'closed';
    return 'regular';
  }

  if (sym.endsWith('.L')) {
    const clk = getZoneClock('Europe/London', now);
    return clk.dow >= 1 && clk.dow <= 5 && clk.minutes >= 480 && clk.minutes < 990 ? 'regular' : 'closed';
  }
  if (sym.endsWith('.ST')) {
    const clk = getZoneClock('Europe/Stockholm', now);
    return clk.dow >= 1 && clk.dow <= 5 && clk.minutes >= 540 && clk.minutes < 1050 ? 'regular' : 'closed';
  }
  if (sym.endsWith('.WA')) {
    const clk = getZoneClock('Europe/Warsaw', now);
    return clk.dow >= 1 && clk.dow <= 5 && clk.minutes >= 540 && clk.minutes < 1020 ? 'regular' : 'closed';
  }
  if (sym.endsWith('.HK')) {
    const clk = getZoneClock('Asia/Hong_Kong', now);
    const inSession =
      (clk.minutes >= 570 && clk.minutes < 720) || (clk.minutes >= 780 && clk.minutes < 960);
    return clk.dow >= 1 && clk.dow <= 5 && inSession ? 'regular' : 'closed';
  }
  if (sym.endsWith('.AX')) {
    const clk = getZoneClock('Australia/Sydney', now);
    return clk.dow >= 1 && clk.dow <= 5 && clk.minutes >= 600 && clk.minutes < 960 ? 'regular' : 'closed';
  }

  return getMarketSessionState(now).session;
}

export function getGlobalSessionSummary(now: Date = new Date()) {
  const usSession = getMarketSessionState(now);
  const futuresOpen = getInstrumentMarketSession({ name: 'HG=F', instrumentType: 'future' }, now) === 'regular';
  return { usSession, futuresOpen };
}

const rgb = (hex: string) => [1, 3, 5].map((offset) => parseInt(hex.slice(offset, offset + 2), 16));
const mix = (from: string, to: string, amount: number) => {
  const a = rgb(from);
  const b = rgb(to);
  return `rgb(${a.map((channel, index) => Math.round(channel + (b[index] - channel) * amount)).join(',')})`;
};

export function getColorForChange(
  change?: number,
  session: MarketSession = 'closed',
  dailyVolPct?: number | null,
): string {
  const live = session === 'regular';
  if (change == null || !Number.isFinite(change)) return live ? '#333d4b' : '#283140';
  if (Math.abs(change) < 0.005) return live ? '#3a4452' : '#2d3645';
  const sigma =
    dailyVolPct != null && Number.isFinite(dailyVolPct) && dailyVolPct > 0
      ? Math.max(0.15, Math.min(10.0, dailyVolPct))
      : null;
  const strength = sigma !== null
    ? Math.min(1, Math.abs(change) / (2.5 * sigma))
    : Math.min(1, Math.abs(change) / 4.5);
  if (change > 0) {
    return live
      ? mix('#225c42', '#12c45b', 0.26 + strength * 0.74)
      : mix('#233a35', '#52b896', 0.24 + strength * 0.76);
  }
  return live
    ? mix('#612834', '#eb344b', 0.26 + strength * 0.74)
    : mix('#3f2630', '#c96279', 0.24 + strength * 0.76);
}

export function clampTooltipPosition(
  x: number,
  y: number,
  viewportWidth: number,
  viewportHeight: number,
  width = TOOLTIP_WIDTH,
  height = TOOLTIP_HEIGHT,
) {
  const left = x + TOOLTIP_GAP + width <= viewportWidth - 8 ? x + TOOLTIP_GAP : x - width - TOOLTIP_GAP;
  const top = y + TOOLTIP_GAP + height <= viewportHeight - 8 ? y + TOOLTIP_GAP : y - height - TOOLTIP_GAP;
  return {
    left: Math.max(8, Math.min(left, viewportWidth - width - 8)),
    top: Math.max(8, Math.min(top, viewportHeight - height - 8)),
  };
}

interface RectBounds {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export function computePanelPosition(
  anchor: RectBounds,
  bounds: RectBounds,
  viewportWidth: number,
  viewportHeight: number,
) {
  if (viewportWidth <= 640) {
    return { mode: 'sheet' as const, left: 0, top: 0, width: viewportWidth, maxHeight: Math.min(HEATMAP_PANEL_MAX_HEIGHT, viewportHeight * 0.78) };
  }
  const margin = 10;
  const width = Math.min(HEATMAP_PANEL_WIDTH, Math.max(240, bounds.width - margin * 2));
  const roomRight = bounds.right - anchor.right - margin;
  const roomLeft = anchor.left - bounds.left - margin;
  let left = roomRight >= width || roomRight >= roomLeft ? anchor.right + margin : anchor.left - width - margin;
  left = Math.max(bounds.left + margin, Math.min(left, bounds.right - width - margin));
  const maxHeight = Math.min(HEATMAP_PANEL_MAX_HEIGHT, bounds.height - margin * 2, viewportHeight - margin * 2);
  let top = Math.max(bounds.top + margin, anchor.top);
  if (top + maxHeight > Math.min(bounds.bottom, viewportHeight) - margin) {
    top = Math.max(bounds.top + margin, Math.min(bounds.bottom, viewportHeight) - maxHeight - margin);
  }
  return { mode: 'float' as const, left, top, width, maxHeight };
}

export function computePointerPanelPosition(
  x: number,
  y: number,
  bounds: RectBounds,
  viewportWidth: number,
  viewportHeight: number,
  panelWidth = HEATMAP_PANEL_WIDTH,
  panelHeight = HEATMAP_PANEL_DEFAULT_HEIGHT,
  avoidRect?: RectBounds,
) {
  if (viewportWidth <= 640) {
    return { mode: 'sheet' as const, left: 0, top: 0, width: viewportWidth, maxHeight: Math.min(HEATMAP_PANEL_MAX_HEIGHT, viewportHeight * 0.78) };
  }
  const margin = 10;
  const rightEdge = Math.min(bounds.right, viewportWidth);
  const bottomEdge = Math.min(bounds.bottom, viewportHeight);
  const width = Math.min(panelWidth, Math.max(240, bounds.width - margin * 2));
  const height = Math.min(panelHeight, Math.max(160, bottomEdge - bounds.top - margin * 2));
  // The stock rect chooses a stable opening side, while the pointer drives the
  // actual position at a 1:1 rate. Anchoring to the far edge of a large stock
  // made the card feel detached; scaling the cell into a short lane made it
  // visibly lag behind the pointer.
  const sideAnchor = avoidRect || { left: x, right: x };
  const roomRight = rightEdge - sideAnchor.right - PANEL_GAP;
  const roomLeft = sideAnchor.left - bounds.left - PANEL_GAP;
  const opensRight = roomRight >= roomLeft;
  let left = opensRight ? x + PANEL_GAP : x - width - PANEL_GAP;
  // Stock cards sit beside the pointer instead of diagonally below it. Keep
  // the legacy category positioning because its larger anchor is already
  // stable and intentionally flips at the viewport edge.
  let top = avoidRect ? y - PANEL_POINTER_Y_OFFSET : y + PANEL_GAP;
  if (!avoidRect && top + height > bottomEdge - margin) top = y - height - PANEL_GAP;
  left = Math.max(bounds.left + margin, Math.min(left, rightEdge - width - margin));
  top = Math.max(bounds.top + margin, Math.min(top, bottomEdge - height - margin));
  return { mode: 'float' as const, left, top, width, maxHeight: Math.min(HEATMAP_PANEL_MAX_HEIGHT, bottomEdge - bounds.top - margin * 2) };
}

export function normalizeLogoTicker(ticker: string): string {
  return ticker.trim().toUpperCase().replace(/\./g, '-');
}

/**
 * Formats ticker symbols for Yahoo Finance quote URLs: only US share-class dots
 * (e.g. BRK.B -> BRK-B) become hyphens while international exchange suffixes stay intact.
 */
export function formatYahooQuoteTicker(ticker: string): string {
  const clean = ticker.trim().toUpperCase();
  const shareClass = clean.match(/^([A-Z]{1,5})\.([AB])$/);
  return shareClass ? `${shareClass[1]}-${shareClass[2]}` : clean;
}

export function logoUrl(ticker: string): string | null {
  const token = import.meta.env.VITE_LOGO_DEV_PUBLISHABLE_KEY as string | undefined;
  if (!token || !ticker) return null;
  return `https://img.logo.dev/ticker/${encodeURIComponent(normalizeLogoTicker(ticker))}?token=${encodeURIComponent(token)}&size=128&retina=true`;
}
