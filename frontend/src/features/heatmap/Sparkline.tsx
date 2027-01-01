import { memo, useMemo } from 'react';

interface Props {
  values?: number[] | null;
  positive?: boolean;
  tone?: 'positive' | 'negative' | 'neutral';
  width?: number;
  height?: number;
}

export const Sparkline = memo(function Sparkline({ values, positive, tone, width = 72, height = 24 }: Props) {
  const points = useMemo(() => {
    if (!values || values.length < 2) return '';
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = Math.max(0.0001, max - min);
    return values.map((value, index) => {
      const x = (index / (values.length - 1)) * (width - 2) + 1;
      const y = height - 2 - ((value - min) / span) * (height - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }, [height, values, width]);
  if (!points) return <span className="block" style={{ width, height }} aria-hidden="true" />;

  let resolvedTone: 'positive' | 'negative' | 'neutral';
  if (tone) {
    resolvedTone = tone;
  } else if (values && values.length >= 2) {
    const diff = values[values.length - 1] - values[0];
    resolvedTone = Math.abs(diff) < 0.05 ? 'neutral' : diff > 0 ? 'positive' : 'negative';
  } else {
    resolvedTone = positive === true ? 'positive' : positive === false ? 'negative' : 'neutral';
  }
  const stroke =
    resolvedTone === 'positive'
      ? '#34d399'
      : resolvedTone === 'negative'
        ? '#fb7185'
        : '#94a3b8';

  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <polyline
        points={points}
        fill="none"
        stroke={stroke}
        strokeWidth="1.4"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
});
