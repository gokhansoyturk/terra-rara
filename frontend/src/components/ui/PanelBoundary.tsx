import { Component, type ErrorInfo, type ReactNode } from 'react';
import { RefreshCw } from 'lucide-react';

interface PanelBoundaryProps {
  label?: string;
  children: ReactNode;
}

interface PanelBoundaryState {
  hasError: boolean;
}

/**
 * Panel-level fail-open error boundary so a runtime error inside a lazy or
 * enrichment widget never takes down the entire workspace route.
 */
export class PanelBoundary extends Component<PanelBoundaryProps, PanelBoundaryState> {
  state: PanelBoundaryState = { hasError: false };

  static getDerivedStateFromError(): PanelBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    if (import.meta.env.DEV) {
      console.error(`[PanelBoundary:${this.props.label ?? 'panel'}]`, error, info.componentStack);
    }
  }

  private handleRetry = () => {
    this.setState({ hasError: false });
  };

  render() {
    if (!this.state.hasError) return this.props.children;
    const isTr =
      typeof document !== 'undefined' &&
      document.documentElement.lang?.toLowerCase().startsWith('tr');
    const title = this.props.label
      ? isTr
        ? `${this.props.label} yüklenemedi`
        : `${this.props.label} unavailable`
      : isTr
        ? 'Bu panel şu anda yüklenemedi'
        : 'This panel could not be rendered';
    const retryLabel = isTr ? 'Yeniden dene' : 'Retry';

    return (
      <div
        role="status"
        className="flex items-center justify-between gap-3 rounded-xl border border-[var(--cm-border)] bg-[var(--cm-surface-subtle)] px-4 py-3 text-xs text-[var(--cm-muted)]"
      >
        <span>{title}</span>
        <button
          type="button"
          onClick={this.handleRetry}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--cm-border-strong)] bg-[var(--cm-surface)] px-2.5 py-1 font-medium text-[var(--cm-text)] transition hover:border-[var(--cm-copper)]"
        >
          <RefreshCw size={12} aria-hidden="true" />
          <span>{retryLabel}</span>
        </button>
      </div>
    );
  }
}
