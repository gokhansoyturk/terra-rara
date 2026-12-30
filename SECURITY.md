# Security Policy

## Supported Versions

Security fixes are applied to the active `main` branch deployed to production (`terra-rara.vercel.app` and the Hugging Face Space backend).

| Branch / Version | Supported |
| --- | :---: |
| `main` (production) | Yes |
| Older commits / forks | No |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Instead, report vulnerabilities confidentially using GitHub Private Vulnerability Reporting:

- **Preferred channel:** [Report a vulnerability via GitHub Security Advisories](https://github.com/gokhansoyturk/terra-rara/security/advisories/new)

When submitting a report, please include:
- A clear description of the vulnerability and its potential impact.
- Affected component(s) (e.g., FastAPI endpoint, worker job, Supabase SQL/RLS migration, GitHub Actions workflow, or frontend route).
- Step-by-step reproduction instructions or a minimal proof of concept.
- Any suggested remediation, if known.

### Response Expectations

- **Initial acknowledgement:** Within 72 hours.
- **Triage & status update:** Within 7 days, including confirmation of severity and planned remediation steps.
- **Coordinated disclosure:** Please allow reasonable time for a fix to be verified and deployed before public disclosure.

---

## Scope & Architecture Notes

Areas in scope include:
- **Backend API & Worker (`backend/`):** Authentication on `POST /api/pipeline/trigger`, input validation, SQL safety, SSRF/external feed handling, and secret redaction in logs.
- **Database & Migrations (`backend/migrations/`, `supabase/`):** PostgreSQL / Supabase Row Level Security (RLS) enforcement and privilege boundaries.
- **Frontend (`frontend/`):** XSS, unsafe HTML rendering, and client-side credential exposure.
- **CI/CD (`/.github/workflows/`):** Secret handling, artifact integrity, and workflow permission scoping.

Out of scope:
- Forecast accuracy, market volatility, or financial outcomes (Terra Rara is an informational research platform and does not provide trading signals or financial advice).
- Denial-of-service testing against live hosted infrastructure (Vercel, Hugging Face Spaces, Supabase, or upstream data providers).
- Vulnerabilities requiring compromised maintainer credentials or already-public publishable keys (such as `VITE_LOGO_DEV_PUBLISHABLE_KEY`).

For operational security and hardening details, see [docs/operations-and-security.md](docs/operations-and-security.md).
