# Phish (`Whim/Phish-v0`)

Triage 8 incoming corporate emails by inspecting SMTP headers and true hover URLs, then approving legitimate mail and quarantining subtle phishing spoofs.

## Why it's hard

- Legitimate emails include real urgency, external SaaS domains (`docusign.net`, `stripe.com`, `github.com`, `okta.com`), and attachments — blindly quarantining urgent or external mail fails.
- Phishing emails span 6 realistic attack vectors:
  1. Lookalike domains (`northvvind.io`, `kestre1.dev`) that pass their own SPF/DKIM/DMARC.
  2. Subdomain-spoofed hover URLs (`https://na4.docusign.net.verify-docu.co/...`).
  3. CFO/CEO display-name impersonation from personal `@gmail.com` accounts.
  4. `Reply-To` / `Return-Path` mismatches with `SPF`/`DKIM`/`DMARC` failures.
  5. Double-extension HTML credential-harvester attachments (`.pdf.html`).
  6. Hijacked internal threads from lookalike cousin domains harvesting SSO logins.
- SMTP headers and true hover URLs are hidden until you explicitly `inspect <id>`, and during the episode they are shown in neutral monospace without color hints.

## Usage

```python
import gymnasium as gym
import worlds
from worlds.phish import solve

env = gym.make("Whim/Phish-v0")
obs, info = env.reset(seed=0)
for action in solve(env.unwrapped):
    obs, reward, terminated, truncated, info = env.step(action)
```

## Replay video

```bash
uv run python -m worlds.phish.film phish.mp4 --seed 0
```
