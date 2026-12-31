# Fonts

The live product UI self-hosts and preloads variable WOFF2 fonts from this directory (`index.html`):

- **Figtree** (`figtree-latin-wght-normal.woff2`, `figtree-latin-ext-wght-normal.woff2`) — UI text, labels, and tabular financial values (`Figtree-OFL.txt`).
- **Source Serif 4** (`source-serif-4-latin-opsz-normal.woff2`, `source-serif-4-latin-ext-opsz-normal.woff2`) — editorial display headlines (`SourceSerif4-OFL.txt`).

**Note:** `geist-sans-v1.7.2.woff2` and `Geist-OFL.txt` were moved to `frontend/scripts/assets/` because Geist Sans is used offline only by `scripts/render-brand-assets.mjs` for PNG social card generation and is no longer served to browsers.
