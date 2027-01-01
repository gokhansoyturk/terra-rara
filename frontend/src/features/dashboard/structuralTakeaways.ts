import {
  localizeConvictionLabel,
  localizeLongTermDriverLabel,
  localizePillarLabel,
  localizeScorecardMetricName,
} from '../../i18n/domain';
import type { Locale } from '../../i18n/translations';
import type { TranslationKey } from '../../i18n/locales/en';
import type {
  LongTermHorizonForecast,
  LongTermMacroPillar,
  LongTermMacroScorecard,
  LongTermTakeawayItem,
} from '../../types';

export interface StructuralTakeawayItem {
  id: string;
  text: string;
  lead?: string;
}

export interface StructuralTakeaways {
  tailwinds: StructuralTakeawayItem[];
  headwinds: StructuralTakeawayItem[];
}

type Translator = (k: TranslationKey, p?: Record<string, string | number>) => string;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function activeModelReturns(forecast: LongTermHorizonForecast): number[] {
  const c = forecast.components;
  const list: number[] = [];
  const push = (ret: number | null | undefined, weight: number | null | undefined) => {
    if (finite(ret) && finite(weight) && weight > 0.01) list.push(ret);
  };
  push(c.macro_ridge_return, c.macro_ridge_weight);
  push(c.theta_damped_return, c.theta_weight);
  push(c.tabm_quantile_return ?? c.mlp_plr_return, c.tabm_weight ?? c.mlp_weight);
  const treeWeight = c.tree_weight ?? c.lgbm_weight ?? 0;
  if (finite(c.catboost_return) && finite(c.lgbm_quantile_return ?? c.xgboost_return) && treeWeight > 0.01) {
    list.push(c.catboost_return);
    list.push((c.lgbm_quantile_return ?? c.xgboost_return) as number);
  } else {
    push(c.lgbm_quantile_return ?? c.xgboost_return ?? c.catboost_return, treeWeight);
  }
  push(c.sign_magnitude_return, c.sign_magnitude_weight);
  return list;
}

function joinPair(items: string[], locale: Locale): string {
  if (items.length === 0) return '';
  if (items.length === 1) return items[0];
  return locale === 'tr' ? `${items[0]} ve ${items[1]}` : `${items[0]} and ${items[1]}`;
}

/** Turkish 3rd-person possessive suffix for cardinal numerals (`2'si`, `3'ü`, `4'ü`, `5'i`, `6'sı`, ...). */
function trPossessive(n: number): string {
  const abs = Math.abs(Math.trunc(n));
  const unit = abs % 10;
  if (unit === 1 || unit === 5 || unit === 8) return "'i";
  if (unit === 2 || unit === 7) return "'si";
  if (unit === 3 || unit === 4) return "'ü";
  if (unit === 6) return "'sı";
  if (unit === 9) return "'u";
  // Multiples of 10 (10, 20, 30, ...)
  const tens = abs % 100;
  if (tens === 10 || tens === 30) return "'u";
  if (tens === 20 || tens === 50) return "'si";
  if (tens === 40 || tens === 60 || tens === 90) return "'ı";
  if (tens === 70 || tens === 80) return "'i";
  return "'i";
}

function localizeBackendTakeaway(
  item: LongTermTakeawayItem,
  locale: Locale,
  t: Translator,
): StructuralTakeawayItem {
  const isTr = locale === 'tr';
  const keys = item.feature_keys ?? [];
  const rawLabels = item.labels ?? [];

  if (item.kind === 'drivers' || item.kind === 'drivers_extra') {
    const names = rawLabels.map((lbl, idx) =>
      localizeLongTermDriverLabel(keys[idx] ?? null, lbl, locale),
    );
    const joined = joinPair(names, locale);
    if (item.kind === 'drivers') {
      if (item.direction === 'TAILWIND') {
        return {
          id: item.id,
          lead: joined,
          text: isTr
            ? `${joined} bu vadede bakırı destekleyen ana yapısal ${names.length > 1 ? 'güçler' : 'güç'}.`
            : `${joined} ${names.length > 1 ? 'act' : 'acts'} as the main structural support in this horizon.`,
        };
      }
      return {
        id: item.id,
        lead: joined,
        text: isTr
          ? `${joined} fiyat üzerinde ana baskıyı oluşturuyor.`
          : `${joined} ${names.length > 1 ? 'are' : 'is'} the primary structural drag on this horizon.`,
      };
    }
    return {
      id: item.id,
      lead: joined,
      text:
        item.direction === 'TAILWIND'
          ? isTr
            ? `${joined} ek destek sinyali üretiyor.`
            : `${joined} adds secondary upside support.`
          : isTr
            ? `${joined} aşağı yönlü baskıyı pekiştiriyor.`
            : `${joined} reinforces downside pressure from another pillar.`,
    };
  }

  if (item.kind === 'committee_consensus') {
    const n = item.ratio_num ?? item.ratio_den ?? 0;
    const d = item.ratio_den ?? n;
    const ratio = `${n}/${d}`;
    const isBull = item.lean === 'BULLISH' || item.direction === 'TAILWIND';
    const convText = localizeConvictionLabel(item.conviction_label ?? 'MEDIUM', locale, t).toLocaleLowerCase(
      isTr ? 'tr-TR' : 'en-US',
    );
    return {
      id: item.id,
      lead: ratio,
      text: isTr
        ? `Aktif ${d} modelin ${n}${trPossessive(n)} de ${isBull ? 'yükseliş' : 'düşüş'} yönünde hemfikir (${convText} güven).`
        : `All ${n} of ${d} active models lean ${isBull ? 'higher' : 'lower'} (${convText} conviction).`,
    };
  }

  if (item.kind === 'committee_split') {
    return {
      id: item.id,
      text: isTr
        ? 'Makro ve nöral modeller farklı yönlere baktığı için komite görüşü bölünmüş durumda.'
        : 'Macro and neural models point in different directions, keeping conviction muted.',
    };
  }

  if (item.kind === 'pillars_balance') {
    const n = item.ratio_num ?? 0;
    const d = item.ratio_den ?? 5;
    const ratio = `${n}/${d}`;
    const names = rawLabels.map((lbl, idx) =>
      localizePillarLabel(keys[idx] ?? lbl, lbl, locale, t, true),
    );
    const joined = joinPair(names, locale);
    const isBull = item.direction === 'TAILWIND';
    return {
      id: item.id,
      lead: ratio,
      text: isTr
        ? `${d} makro sütunun ${n}${trPossessive(n)} ${isBull ? 'yapıcı' : 'zayıf'} bölgede; ${isBull ? 'öne çıkanlar' : 'özellikle'} ${joined}${isBull ? '.' : ' baskı yapıyor.'}`
        : `${n} of ${d} macro pillars ${isBull ? 'read constructive' : 'sit weak'}, led by ${joined}.`,
    };
  }

  if (item.kind === 'selective_metric') {
    const names = rawLabels.map((lbl) => localizeScorecardMetricName(lbl, locale));
    const joined = joinPair(names, locale);
    return {
      id: item.id,
      lead: joined,
      text: isTr
        ? `Genel tablo temkinli olsa da ${joined} tarafında seçici destek sürüyor.`
        : `Despite the cautious backdrop, ${joined} still offers selective support.`,
    };
  }

  return {
    id: item.id,
    text: isTr
      ? 'Olasılıklar dengeli dağıldığı için net yön yok; belirgin bir kırılım bekleniyor.'
      : 'Probabilities remain balanced with no clear edge; waiting for a decisive breakout.',
  };
}

/**
 * Build concise, low-number-clutter Structural Tailwinds & Headwinds for the
 * active Long-Term horizon (20D / 60D / 120D). Prefers backend SSOT items when
 * present; falls back cleanly for legacy snapshots with vol-scaled consensus.
 */
export function buildStructuralTakeaways(
  forecast: LongTermHorizonForecast,
  scorecard: LongTermMacroScorecard | null | undefined,
  locale: Locale,
  t: Translator,
): StructuralTakeaways {
  const hasBackendTw = Array.isArray(forecast.structural_tailwinds) && forecast.structural_tailwinds.length > 0;
  const hasBackendHw = Array.isArray(forecast.structural_headwinds) && forecast.structural_headwinds.length > 0;
  if (hasBackendTw || hasBackendHw) {
    return {
      tailwinds: (forecast.structural_tailwinds ?? []).slice(0, 3).map((item) => localizeBackendTakeaway(item, locale, t)),
      headwinds: (forecast.structural_headwinds ?? []).slice(0, 3).map((item) => localizeBackendTakeaway(item, locale, t)),
    };
  }

  const tailwinds: StructuralTakeawayItem[] = [];
  const headwinds: StructuralTakeawayItem[] = [];
  const isTr = locale === 'tr';

  const sortedDrivers = [...(forecast.key_drivers ?? [])].sort(
    (a, b) => Math.abs(b.contribution_return) - Math.abs(a.contribution_return),
  );
  const bullDrivers = sortedDrivers.filter((d) => d.direction === 'BULLISH');
  const bearDrivers = sortedDrivers.filter((d) => d.direction === 'BEARISH');

  if (bullDrivers.length > 0) {
    const names = bullDrivers
      .slice(0, 2)
      .map((d) => localizeLongTermDriverLabel(d.feature, d.label, locale));
    const joined = joinPair(names, locale);
    tailwinds.push({
      id: 'drivers-bull',
      lead: joined,
      text: isTr
        ? `${joined} bu vadede bakırı destekleyen ana yapısal ${names.length > 1 ? 'güçler' : 'güç'}.`
        : `${joined} ${names.length > 1 ? 'act' : 'acts'} as the main structural support in this horizon.`,
    });
    const topPillars = new Set(bullDrivers.slice(0, 2).map((d) => d.pillar));
    const extraBull = bullDrivers.slice(2).find((d) => d.pillar && !topPillars.has(d.pillar));
    if (extraBull) {
      const extraLabel = localizeLongTermDriverLabel(extraBull.feature, extraBull.label, locale);
      tailwinds.push({
        id: 'drivers-bull-extra',
        lead: extraLabel,
        text: isTr
          ? `${extraLabel} ek destek sinyali üretiyor.`
          : `${extraLabel} adds secondary upside support.`,
      });
    }
  }

  if (bearDrivers.length > 0) {
    const names = bearDrivers
      .slice(0, 2)
      .map((d) => localizeLongTermDriverLabel(d.feature, d.label, locale));
    const joined = joinPair(names, locale);
    headwinds.push({
      id: 'drivers-bear',
      lead: joined,
      text: isTr
        ? `${joined} fiyat üzerinde ana baskıyı oluşturuyor.`
        : `${joined} ${names.length > 1 ? 'are' : 'is'} the primary structural drag on this horizon.`,
    });
    const topPillars = new Set(bearDrivers.slice(0, 2).map((d) => d.pillar));
    const extraBear = bearDrivers.slice(2).find((d) => d.pillar && !topPillars.has(d.pillar));
    if (extraBear) {
      const extraLabel = localizeLongTermDriverLabel(extraBear.feature, extraBear.label, locale);
      headwinds.push({
        id: 'drivers-bear-extra',
        lead: extraLabel,
        text: isTr
          ? `${extraLabel} aşağı yönlü baskıyı pekiştiriyor.`
          : `${extraLabel} reinforces downside pressure from another pillar.`,
      });
    }
  }

  // Model committee consensus using vol-scaled directional significance threshold
  const modelRets = activeModelReturns(forecast);
  if (modelRets.length >= 2) {
    const hVol = finite(forecast.components.horizon_vol) && forecast.components.horizon_vol > 0
      ? forecast.components.horizon_vol
      : 0.04;
    const sigThr = Math.max(0.002, 0.05 * hVol);
    const allBull = modelRets.every((r) => r > sigThr);
    const allBear = modelRets.every((r) => r < -sigThr);
    const convText = localizeConvictionLabel(forecast.conviction_label, locale, t).toLocaleLowerCase(
      isTr ? 'tr-TR' : 'en-US',
    );
    if (allBull || allBear) {
      const n = modelRets.length;
      const ratio = `${n}/${n}`;
      const item: StructuralTakeawayItem = {
        id: 'committee-consensus',
        lead: ratio,
        text: isTr
          ? `Aktif ${n} modelin ${n}${trPossessive(n)} de ${allBull ? 'yükseliş' : 'düşüş'} yönünde hemfikir (${convText} güven).`
          : `All ${n} of ${n} active models lean ${allBull ? 'higher' : 'lower'} (${convText} conviction).`,
      };
      if (allBull) tailwinds.push(item);
      else headwinds.push(item);
    } else {
      headwinds.push({
        id: 'committee-split',
        text: isTr
          ? 'Makro ve nöral modeller farklı yönlere baktığı için komite görüşü bölünmüş durumda.'
          : 'Macro and neural models point in different directions, keeping conviction muted.',
      });
    }
  }

  // 5-Pillar Macro Scorecard balance
  const pillars = Object.values(scorecard?.pillars ?? {}).filter(
    (p): p is LongTermMacroPillar => Boolean(p && finite(p.score_pct)),
  );
  if (pillars.length >= 3) {
    const bearPillars = pillars.filter((p) => p.stance === 'BEARISH');
    const bullPillars = pillars.filter((p) => p.stance === 'BULLISH');
    if (bearPillars.length >= 3) {
      const weakest = [...bearPillars]
        .sort((a, b) => a.score_pct - b.score_pct)
        .slice(0, 2)
        .map((p) => localizePillarLabel(p.key, p.label, locale, t, true));
      const ratio = `${bearPillars.length}/${pillars.length}`;
      headwinds.push({
        id: 'pillars-bear',
        lead: ratio,
        text: isTr
          ? `${pillars.length} makro sütunun ${bearPillars.length}${trPossessive(bearPillars.length)} zayıf bölgede; özellikle ${joinPair(weakest, locale)} baskı yapıyor.`
          : `${bearPillars.length} of ${pillars.length} macro pillars sit weak, led by ${joinPair(weakest, locale)}.`,
      });
    } else if (bullPillars.length >= 3) {
      const strongest = [...bullPillars]
        .sort((a, b) => b.score_pct - a.score_pct)
        .slice(0, 2)
        .map((p) => localizePillarLabel(p.key, p.label, locale, t, true));
      const ratio = `${bullPillars.length}/${pillars.length}`;
      tailwinds.push({
        id: 'pillars-bull',
        lead: ratio,
        text: isTr
          ? `${pillars.length} makro sütunun ${bullPillars.length}${trPossessive(bullPillars.length)} yapıcı bölgede; öne çıkanlar ${joinPair(strongest, locale)}.`
          : `${bullPillars.length} of ${pillars.length} macro pillars read constructive, led by ${joinPair(strongest, locale)}.`,
      });
    }
  }

  // Balanced fallback note when tailwinds are empty but at least one underlying metric is bullish
  if (tailwinds.length === 0 && pillars.length > 0) {
    const supportiveMetrics = pillars
      .flatMap((p) => p.metrics ?? [])
      .filter((m) => m.signal === 'BULLISH')
      .slice(0, 2)
      .map((m) => localizeScorecardMetricName(m.name, locale));
    if (supportiveMetrics.length > 0) {
      tailwinds.push({
        id: 'selective-metric-support',
        lead: joinPair(supportiveMetrics, locale),
        text: isTr
          ? `Genel tablo temkinli olsa da ${joinPair(supportiveMetrics, locale)} tarafında seçici destek sürüyor.`
          : `Despite the cautious backdrop, ${joinPair(supportiveMetrics, locale)} still offers selective support.`,
      });
    }
  }

  // Neutral / Hold-Zone plain-language context
  if (forecast.stance === 'NEUTRAL' && !forecast.signal_active && headwinds.length < 3) {
    headwinds.push({
      id: 'hold-zone-wait',
      text: isTr
        ? 'Olasılıklar dengeli dağıldığı için net yön yok; belirgin bir kırılım bekleniyor.'
        : 'Probabilities remain balanced with no clear edge; waiting for a decisive breakout.',
    });
  }

  return {
    tailwinds: tailwinds.slice(0, 3),
    headwinds: headwinds.slice(0, 3),
  };
}
