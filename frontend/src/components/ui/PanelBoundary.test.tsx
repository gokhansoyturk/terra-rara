// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { describe, expect, it, vi, afterEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { PanelBoundary } from './PanelBoundary';
import { RouteBoundary } from './RouteBoundary';

function Boom({ shouldThrow }: { shouldThrow: boolean }) {
  if (shouldThrow) {
    throw new Error('simulated panel crash');
  }
  return <div>Healthy content</div>;
}

describe('PanelBoundary & RouteBoundary', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('isolates panel errors and recovers on retry', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    let fail = true;
    function ToggleBoom() {
      if (fail) throw new Error('boom');
      return <div>Recovered panel</div>;
    }

    render(
      <div>
        <div>Sibling healthy</div>
        <PanelBoundary label="News">
          <ToggleBoom />
        </PanelBoundary>
      </div>,
    );

    expect(screen.getByText('Sibling healthy')).toBeInTheDocument();
    expect(screen.getByText('News unavailable')).toBeInTheDocument();

    fail = false;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(screen.getByText('Recovered panel')).toBeInTheDocument();
  });

  it('renders RouteBoundary fallback on render error and resets when resetKey changes', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined);

    const { rerender } = render(
      <RouteBoundary resetKey="/dashboard">
        <Boom shouldThrow />
      </RouteBoundary>,
    );

    expect(screen.getByRole('alert')).toBeInTheDocument();

    rerender(
      <RouteBoundary resetKey="/models">
        <Boom shouldThrow={false} />
      </RouteBoundary>,
    );

    expect(screen.getByText('Healthy content')).toBeInTheDocument();
  });
});
