# Accessibility Statement

Terra Rara · CopperMind is committed to making its web interface (`https://terra-rara.vercel.app`) accessible and readable across devices, assistive technologies, and motion preferences.

## Commitment & Standards

We strive to follow **WCAG 2.1 Level AA** guidelines across the landing page (`/`) and interactive analytical workspaces (`/dashboard`, `/models`, `/validation`, `/system`).

## Accessibility Practices in This Project

- **Semantic structure & keyboard navigation:** Core pages maintain semantic landmarks (`header`, `nav`, `main`, `footer`), logical heading hierarchy, visible focus rings, keyboard-operable controls, and `Escape` key + focus restoration for modals and drawers.
- **Reduced motion & bandwidth respect:** Animations are wrapped in `MotionConfig reducedMotion="user"` and degrade cleanly to static, readable layouts when `prefers-reduced-motion: reduce` or `Save-Data` is enabled.
- **Non-color-only financial indicators:** Directional indicators (bullish / bearish / neutral) are paired with explicit signs (`+` / `-`) or text labels rather than relying on color alone.
- **Readable numeric presentation:** Financial figures use high-contrast surfaces and `tabular-nums` alignment so dense tables and forecasts remain legible and scannable.
- **Accessible data inspection:** Underlying forecast values and quantile ranges are preserved in inspectable tables/disclosures rather than locked exclusively inside canvas/SVG visuals.

## Known Limitations

- Dense interactive financial charts (such as multi-horizon trajectories and the treemap heatmap) can still be challenging to explore purely via screen readers on small viewports. We continue improving keyboard-accessible tabular summaries alongside visual charts.

## Reporting an Accessibility Barrier

If you encounter an accessibility issue or barrier on Terra Rara, please let us know so we can fix it:

- Open an issue using our [Bug Report form](https://github.com/gokhansoyturk/terra-rara/issues/new?template=bug_report.yml) and select **Frontend UI / Accessibility**.
- Include the page URL (e.g., `/dashboard`), your browser/OS, any assistive technology used, and a brief description of the barrier.
