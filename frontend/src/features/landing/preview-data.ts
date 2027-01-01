/**
 * Deterministic landing fixtures.
 *
 * Strictly zero network/API calls on `/`. Every illustrative UI fixture is
 * surfaced with an explicit "Illustrative preview" badge.
 */

export type StructuralHorizonKey = '20D' | '60D' | '120D';
export type TacticalRegimeKey = 'calm' | 'stress';
export type CuprumMoodKey = 'bull' | 'neutral' | 'bear';

export interface QuantilePoint {
  step: string;
  q10: number;
  q25: number;
  q50: number;
  q75: number;
  q90: number;
}

interface TacticalRegimeFixture {
  key: TacticalRegimeKey;
  label: string;
  stressBadge: string;
  stressMultiplier: number;
  skewTilt: number;
  k80Lo: number;
  k80Hi: number;
  pBreakout: number;
  pBullCond: number;
  pBearCond: number;
  condBullPct: number;
  condBearPct: number;
  expectedUncondPct: number;
  invalidationLevel: string;
  invalidationMult: string;
  cone: QuantilePoint[];
  summary: string;
}

export const TACTICAL_REGIMES: Record<TacticalRegimeKey, TacticalRegimeFixture> = {
  calm: {
    key: 'calm',
    label: 'Calm (0.85×)',
    stressBadge: 'EWMA-0.94 + HAR-YZ · Calm Regime',
    stressMultiplier: 0.85,
    skewTilt: 0.18,
    k80Lo: 0.92,
    k80Hi: 1.14,
    pBreakout: 44,
    pBullCond: 58,
    pBearCond: 42,
    condBullPct: 2.35,
    condBearPct: 1.80,
    expectedUncondPct: 0.27,
    invalidationLevel: '$4.52',
    invalidationMult: '1.05× barrier',
    cone: [
      { step: 'T+0', q10: 4.62, q25: 4.62, q50: 4.62, q75: 4.62, q90: 4.62 },
      { step: 'T+1', q10: 4.58, q25: 4.60, q50: 4.623, q75: 4.65, q90: 4.68 },
      { step: 'T+2', q10: 4.56, q25: 4.60, q50: 4.626, q75: 4.68, q90: 4.72 },
      { step: 'T+3', q10: 4.55, q25: 4.60, q50: 4.628, q75: 4.70, q90: 4.75 },
      { step: 'T+4', q10: 4.54, q25: 4.60, q50: 4.631, q75: 4.72, q90: 4.78 },
      { step: 'T+5', q10: 4.54, q25: 4.61, q50: 4.633, q75: 4.74, q90: 4.80 },
    ],
    summary: 'Low realized quarticity compresses lower-tail CQR scaling while keeping upside breakout convexity intact.',
  },
  stress: {
    key: 'stress',
    label: 'Stress Spike (1.45× HAR-YZ-Rough)',
    stressBadge: 'HAR-YZ-Rough · High Stress',
    stressMultiplier: 1.45,
    skewTilt: -0.34,
    k80Lo: 1.38,
    k80Hi: 1.06,
    pBreakout: 71,
    pBullCond: 46,
    pBearCond: 54,
    condBullPct: 3.90,
    condBearPct: 4.35,
    expectedUncondPct: -0.39,
    invalidationLevel: '$4.74',
    invalidationMult: '1.05× barrier',
    cone: [
      { step: 'T+0', q10: 4.62, q25: 4.62, q50: 4.62, q75: 4.62, q90: 4.62 },
      { step: 'T+1', q10: 4.50, q25: 4.56, q50: 4.616, q75: 4.66, q90: 4.71 },
      { step: 'T+2', q10: 4.44, q25: 4.53, q50: 4.613, q75: 4.68, q90: 4.75 },
      { step: 'T+3', q10: 4.39, q25: 4.51, q50: 4.609, q75: 4.70, q90: 4.79 },
      { step: 'T+4', q10: 4.35, q25: 4.49, q50: 4.606, q75: 4.71, q90: 4.82 },
      { step: 'T+5', q10: 4.31, q25: 4.47, q50: 4.602, q75: 4.72, q90: 4.85 },
    ],
    summary: 'Asymmetric Split CQR widens the downside band via k_80_lo = 1.38× as overnight gaps lift HAR-YZ-Rough variance.',
  },
};

interface CommitteeWeight {
  model: string;
  weight: number;
  note: string;
}

export interface RadarPillarPoint {
  label: string;
  shortLabel: string;
  score: number;
  note: string;
}

interface StructuralCommitteeFixture {
  key: StructuralHorizonKey;
  label: string;
  window: string;
  weights: CommitteeWeight[];
  spreadRole: string;
  radar: readonly RadarPillarPoint[];
  compositeScore: number;
  auditNote: string;
}

export const STRUCTURAL_COMMITTEES: Record<StructuralHorizonKey, StructuralCommitteeFixture> = {
  '20D': {
    key: '20D',
    label: '20D · 1 Month',
    window: '4-week cumulative log return',
    weights: [
      { model: 'TabM-Quantile', weight: 0.50, note: 'PLR + BatchEnsemble (k=8)' },
      { model: 'LightGBM', weight: 0.20, note: 'Fold-causal MRMR tree leg' },
      { model: 'RidgeCV / Theta', weight: 0.30, note: 'RidgeCV 30% macro anchor' },
    ],
    spreadRole: 'Cash–3M transition (−1 on 5D → +1 on 60D–120D)',
    compositeScore: 68,
    radar: [
      { label: 'Trend Structure', shortLabel: 'Trend', score: 72, note: 'Price above 20D mean' },
      { label: 'USD & Macro', shortLabel: 'USD/Macro', score: 61, note: 'Mild real-yield drag' },
      { label: 'China Demand', shortLabel: 'China', score: 64, note: 'EWY / HG constructive' },
      { label: 'Cross-Asset', shortLabel: 'Cross-Asset', score: 78, note: 'COMEX–LME arb lead' },
      { label: 'Physical & Positioning', shortLabel: 'Physical', score: 66, note: '4,036 weekday LME rows' },
    ],
    auditNote: '17/25 non-overlapping slices · Gate 85.6 (0 warns)',
  },
  '60D': {
    key: '60D',
    label: '60D · 1 Quarter',
    window: '12-week cumulative log return',
    weights: [
      { model: 'TabM-Quantile', weight: 0.30, note: 'PLR + BatchEnsemble (k=8)' },
      { model: 'LightGBM', weight: 0.55, note: 'Dominant nonlinear regime leg' },
      { model: 'RidgeCV / Theta', weight: 0.15, note: 'Theta 15% damped trend (φ=0.90)' },
    ],
    spreadRole: 'Cash–3M Spread: +1 (tight physical carry)',
    compositeScore: 73,
    radar: [
      { label: 'Trend Structure', shortLabel: 'Trend', score: 69, note: 'Structural momentum constructive' },
      { label: 'USD & Macro', shortLabel: 'USD/Macro', score: 58, note: 'USD/CNH neutral' },
      { label: 'China Demand', shortLabel: 'China', score: 70, note: 'Grid orders resilient' },
      { label: 'Cross-Asset', shortLabel: 'Cross-Asset', score: 74, note: 'SI / HG breadth firm' },
      { label: 'Physical & Positioning', shortLabel: 'Physical', score: 86, note: 'Scarcity carry + COT' },
    ],
    auditNote: '12/12 positive weekly offsets · 2Y R² +0.152',
  },
  '120D': {
    key: '120D',
    label: '120D · 6 Months',
    window: '26-week cumulative log return',
    weights: [
      { model: 'TabM-Quantile', weight: 0.35, note: 'PLR + BatchEnsemble (k=8)' },
      { model: 'LightGBM', weight: 0.35, note: 'Fold-causal MRMR tree leg' },
      { model: 'RidgeCV / Theta', weight: 0.30, note: 'RidgeCV 30% cycle anchor' },
    ],
    spreadRole: 'Cash–3M Spread: +1 (structural cycle)',
    compositeScore: 76,
    radar: [
      { label: 'Trend Structure', shortLabel: 'Trend', score: 71, note: '6M cycle expanding' },
      { label: 'USD & Macro', shortLabel: 'USD/Macro', score: 82, note: 'OECD SDMX CLI 2026-11' },
      { label: 'China Demand', shortLabel: 'China', score: 74, note: 'SMH / EWY cycle lead' },
      { label: 'Cross-Asset', shortLabel: 'Cross-Asset', score: 77, note: 'NFCI & HYG calm' },
      { label: 'Physical & Positioning', shortLabel: 'Physical', score: 75, note: 'Exchange draws steady' },
    ],
    auditNote: 'Replaced discontinued FRED (2024-01) · Gate 100.0',
  },
};

interface CuprumStateFixture {
  key: CuprumMoodKey;
  label: string;
  assetStem: string;
  toneLabel: string;
  toneTone: 'positive' | 'neutral' | 'negative';
  headline: string;
  source: string;
  horizon: string;
  eventType: string;
  impactScoreLlm: string;
  finalScore: string;
  confidence: string;
  finbert: { pos: number; neu: number; neg: number };
  rationale: string;
  cuprumLine: string;
}

export const CUPRUM_STATES: Record<CuprumMoodKey, CuprumStateFixture> = {
  bull: {
    key: 'bull',
    label: 'Molten Bull',
    assetStem: 'cuprum-molten-bull',
    toneLabel: 'BULLISH',
    toneTone: 'positive',
    headline: 'Concentrate tightness narrows spot smelter treatment charges',
    source: 'DETERMINISTIC DEMO · 0–72H RADAR',
    horizon: '1–5D HG=F EXOGENOUS RISK',
    eventType: 'supply_disruption',
    impactScoreLlm: '+0.46',
    finalScore: '+0.41',
    confidence: '0.68',
    finbert: { pos: 0.68, neu: 0.22, neg: 0.10 },
    rationale: 'Lower treatment charges signal tighter refined feedstock over the next several sessions, reinforcing constructive positioning without entering neural weights.',
    cuprumLine: 'Physical supply friction aligns with constructive multi-horizon structure. Watch LME draws to verify follow-through.',
  },
  neutral: {
    key: 'neutral',
    label: 'Tempered Neutral',
    assetStem: 'cuprum-tempered-neutral',
    toneLabel: 'BALANCED',
    toneTone: 'neutral',
    headline: 'Mixed China grid orders offset firmer dollar funding conditions',
    source: 'DETERMINISTIC DEMO · 0–72H RADAR',
    horizon: '1–5D HG=F EXOGENOUS RISK',
    eventType: 'macro_crosswind',
    impactScoreLlm: '+0.04',
    finalScore: '+0.02',
    confidence: '0.54',
    finbert: { pos: 0.31, neu: 0.44, neg: 0.25 },
    rationale: 'Offsetting demand and FX wires point to range-bound price discovery; risk bands remain centered near baseline volatility.',
    cuprumLine: 'Signals are tempered and cross-currents balance each other. Let the 5D asymmetric cone frame risk rather than chasing noise.',
  },
  bear: {
    key: 'bear',
    label: 'Patina Bear',
    assetStem: 'cuprum-patina-bear',
    toneLabel: 'DEFENSIVE',
    toneTone: 'negative',
    headline: 'Exchange warehouse inflows coincide with firmer real yields',
    source: 'DETERMINISTIC DEMO · 0–72H RADAR',
    horizon: '1–5D HG=F EXOGENOUS RISK',
    eventType: 'inventory_build',
    impactScoreLlm: '−0.48',
    finalScore: '−0.43',
    confidence: '0.71',
    finbert: { pos: 0.09, neu: 0.24, neg: 0.67 },
    rationale: 'Rising visible stocks alongside USD headwinds raise near-term downside tail risk; monitor invalidation barriers closely.',
    cuprumLine: 'Downside pressure dominates the wire right now. Defensive CQR lower bounds matter more than median upside hopes.',
  },
};

export const CUPRUM_MOOD_ORDER: readonly CuprumMoodKey[] = ['bull', 'neutral', 'bear'];
