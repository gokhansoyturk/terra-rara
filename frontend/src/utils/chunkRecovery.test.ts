// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest';
import vercelConfig from '../../vercel.json';
import {
  clearStaleChunkGuard,
  installChunkRecoveryListeners,
  isStaleChunkError,
  recoverFromStaleChunk,
} from './chunkRecovery';

function makeMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => {
      store.set(k, v);
    },
    removeItem: (k: string) => {
      store.delete(k);
    },
  };
}

describe('chunkRecovery', () => {
  it('detects Vite, Chromium, Firefox, Safari, and CSS chunk-load errors without false positives', () => {
    expect(isStaleChunkError(new TypeError('Failed to fetch dynamically imported module: https://terra-rara.vercel.app/assets/OverviewPage-old.js'))).toBe(true);
    expect(isStaleChunkError(new Error('Importing a module script failed.'))).toBe(true);
    expect(isStaleChunkError(new Error('error loading dynamically imported module'))).toBe(true);
    expect(isStaleChunkError(new Error('Unable to preload CSS for /assets/AppShell-old.css'))).toBe(true);
    expect(isStaleChunkError({ name: 'ChunkLoadError', message: 'Loading chunk 42 failed' })).toBe(true);

    expect(isStaleChunkError(new TypeError("Cannot read properties of undefined (reading 'stance')"))).toBe(false);
    expect(isStaleChunkError(null)).toBe(false);
  });

  it('reloads once on stale chunk error and blocks loops during cooldown', () => {
    const storage = makeMemoryStorage();
    const reload = vi.fn();

    expect(recoverFromStaleChunk({ now: 1_000, storage, reload })).toBe(true);
    expect(reload).toHaveBeenCalledTimes(1);

    // Within 15s cooldown: must not loop
    expect(recoverFromStaleChunk({ now: 5_000, storage, reload })).toBe(false);
    expect(reload).toHaveBeenCalledTimes(1);

    // After cooldown expires: allowed again
    expect(recoverFromStaleChunk({ now: 20_000, storage, reload })).toBe(true);
    expect(reload).toHaveBeenCalledTimes(2);

    // Explicit clear allows immediate retry
    clearStaleChunkGuard(storage);
    expect(recoverFromStaleChunk({ now: 20_500, storage, reload })).toBe(true);
    expect(reload).toHaveBeenCalledTimes(3);
  });

  it('attaches and cleans up vite:preloadError listener', () => {
    const addSpy = vi.spyOn(window, 'addEventListener');
    const removeSpy = vi.spyOn(window, 'removeEventListener');
    const cleanup = installChunkRecoveryListeners(window);
    expect(addSpy).toHaveBeenCalledWith('vite:preloadError', expect.any(Function));
    cleanup();
    expect(removeSpy).toHaveBeenCalledWith('vite:preloadError', expect.any(Function));
    addSpy.mockRestore();
    removeSpy.mockRestore();
  });
});

describe('vercel.json SPA rewrite and cache contract', () => {
  it('never rewrites /assets/* to workspace.html and marks HTML routes must-revalidate', () => {
    const cfg = vercelConfig as {
      rewrites: Array<{ source: string; destination: string }>;
      headers: Array<{ source: string; headers: Array<{ key: string; value: string }> }>;
    };

    const workspaceRewrite = cfg.rewrites.find((r) => r.destination === '/workspace.html');
    expect(workspaceRewrite).toBeDefined();
    const re = new RegExp(`^${workspaceRewrite!.source}$`);
    expect(re.test('/dashboard')).toBe(true);
    expect(re.test('/models')).toBe(true);
    expect(re.test('/assets/OverviewPage-old.js')).toBe(false);
    expect(re.test('/assets/AppShell-old.css')).toBe(false);
    expect(re.test('/fonts/figtree-latin-wght-normal.woff2')).toBe(false);
    expect(re.test('/favicon.svg')).toBe(false);

    const rootHeaders = cfg.headers.find((h) => h.source === '/(.*)');
    const assetHeaders = cfg.headers.find((h) => h.source === '/assets/(.*)');
    expect(rootHeaders?.headers.find((h) => h.key === 'Cache-Control')?.value).toContain('must-revalidate');
    expect(assetHeaders?.headers.find((h) => h.key === 'Cache-Control')?.value).toContain('immutable');
    // Assets header must come AFTER root /(.*) header so immutable overrides must-revalidate for real hashed assets
    expect(cfg.headers.indexOf(assetHeaders!)).toBeGreaterThan(cfg.headers.indexOf(rootHeaders!));
  });
});
