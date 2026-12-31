const RELOAD_GUARD_KEY = 'cm.chunkReloadAt';
const RELOAD_COOLDOWN_MS = 15_000;

const STALE_CHUNK_PATTERNS: readonly RegExp[] = [
  /failed to fetch dynamically imported module/i,
  /importing a module script failed/i,
  /error loading dynamically imported module/i,
  /loading chunk [\w-]+ failed/i,
  /loading css chunk [\w-]+ failed/i,
  /unable to preload css/i,
  /chunkloaderror/i,
];

export function isStaleChunkError(error: unknown): boolean {
  if (!error) return false;
  const parts: string[] = [];
  if (typeof error === 'string') {
    parts.push(error);
  } else if (typeof error === 'object') {
    const rec = error as { name?: unknown; message?: unknown };
    if (typeof rec.name === 'string') parts.push(rec.name);
    if (typeof rec.message === 'string') parts.push(rec.message);
  }
  const combined = parts.join(' ');
  return STALE_CHUNK_PATTERNS.some((pattern) => pattern.test(combined));
}

export interface ChunkRecoveryOptions {
  now?: number;
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null;
  reload?: () => void;
}

/**
 * Trigger a single guarded reload when an open tab tries to lazy-load a hashed
 * chunk that was superseded by a newer deployment. A short sessionStorage
 * cooldown prevents infinite reload loops during offline/outage states.
 */
export function recoverFromStaleChunk(options: ChunkRecoveryOptions = {}): boolean {
  const now = options.now ?? Date.now();
  const storage =
    options.storage !== undefined
      ? options.storage
      : typeof window !== 'undefined'
        ? window.sessionStorage
        : null;
  const reload =
    options.reload ??
    (() => {
      if (typeof window !== 'undefined') window.location.reload();
    });

  try {
    const lastAttemptRaw = storage?.getItem(RELOAD_GUARD_KEY);
    const lastAttempt = lastAttemptRaw ? Number(lastAttemptRaw) : NaN;
    if (Number.isFinite(lastAttempt) && now - lastAttempt < RELOAD_COOLDOWN_MS) {
      return false;
    }
    storage?.setItem(RELOAD_GUARD_KEY, String(now));
  } catch {
    // If sessionStorage is blocked (private browsing / strict sandbox), still avoid looping by bailing.
    return false;
  }

  reload();
  return true;
}

export function clearStaleChunkGuard(
  storage: Pick<Storage, 'removeItem'> | null = typeof window !== 'undefined' ? window.sessionStorage : null,
): void {
  try {
    storage?.removeItem(RELOAD_GUARD_KEY);
  } catch {
    // Ignore storage access errors.
  }
}

/**
 * Listen for Vite's official `vite:preloadError` event fired when a dynamic
 * import or CSS preload fails after a fresh deployment replaces chunk hashes.
 */
export function installChunkRecoveryListeners(
  target: Pick<Window, 'addEventListener' | 'removeEventListener'> = window,
): () => void {
  const onPreloadError = (event: Event) => {
    const payload = (event as CustomEvent<unknown> & { payload?: unknown }).payload ?? event;
    if (recoverFromStaleChunk()) {
      event.preventDefault();
    } else if (payload) {
      console.error('Stale chunk recovery skipped (cooldown active)', payload);
    }
  };
  target.addEventListener('vite:preloadError', onPreloadError);
  return () => {
    target.removeEventListener('vite:preloadError', onPreloadError);
  };
}
