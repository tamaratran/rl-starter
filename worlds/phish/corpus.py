"""Deterministic phishing and legitimate email generator for Whim/Phish-v0."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Company:
    name: str
    domain: str
    lookalike: str
    cousin: str
    analyst: str
    analyst_email: str
    cfo: str
    cfo_email: str
    eng_lead: str
    eng_email: str
    hr_lead: str
    hr_email: str
    it_email: str


@dataclass(frozen=True)
class Email:
    index: int  # 1-based display index
    sender_name: str
    from_addr: str
    reply_to: str
    return_path: str
    to_addr: str
    timestamp: str
    subject: str
    body: list[str]
    link_label: str | None
    link_href: str | None
    attachment: str | None
    spf: str  # "pass", "softfail", "fail"
    dkim: str  # "pass", "fail", "none"
    dmarc: str  # "pass", "fail"
    is_phish: bool
    vector: str  # "legit" or attack category
    tell: str  # human-readable explanation for grading/replay


COMPANIES = [
    Company(
        name="Northwind Labs",
        domain="northwind.io",
        lookalike="northvvind.io",
        cousin="northwind-corp.co",
        analyst="Jordan Patel",
        analyst_email="jordan.patel@northwind.io",
        cfo="Maya Lin",
        cfo_email="maya.lin@northwind.io",
        eng_lead="Devon Brooks",
        eng_email="devon.brooks@northwind.io",
        hr_lead="Hannah Cho",
        hr_email="hannah.cho@northwind.io",
        it_email="it-ops@northwind.io",
    ),
    Company(
        name="Kestrel Cloud",
        domain="kestrel.dev",
        lookalike="kestre1.dev",
        cousin="kestrelcloud-sso.com",
        analyst="Sam Rivera",
        analyst_email="sam.rivera@kestrel.dev",
        cfo="Claire Okafor",
        cfo_email="claire.okafor@kestrel.dev",
        eng_lead="Tariq Mansour",
        eng_email="tariq.mansour@kestrel.dev",
        hr_lead="Elena Novak",
        hr_email="elena.novak@kestrel.dev",
        it_email="security@kestrel.dev",
    ),
    Company(
        name="Bramble Health",
        domain="bramblehealth.com",
        lookalike="bramb1ehealth.com",
        cousin="bramble-portal.org",
        analyst="Alex Kim",
        analyst_email="alex.kim@bramblehealth.com",
        cfo="Nadia Vance",
        cfo_email="nadia.vance@bramblehealth.com",
        eng_lead="Owen Gallagher",
        eng_email="owen.gallagher@bramblehealth.com",
        hr_lead="Priya Nair",
        hr_email="priya.nair@bramblehealth.com",
        it_email="helpdesk@bramblehealth.com",
    ),
    Company(
        name="Loomis Freight",
        domain="loomisfreight.co",
        lookalike="1oomisfreight.co",
        cousin="loomisfreight-billing.net",
        analyst="Casey Morgan",
        analyst_email="casey.morgan@loomisfreight.co",
        cfo="Victor Alvarez",
        cfo_email="victor.alvarez@loomisfreight.co",
        eng_lead="Keiko Sato",
        eng_email="keiko.sato@loomisfreight.co",
        hr_lead="Rachel Goldstein",
        hr_email="rachel.goldstein@loomisfreight.co",
        it_email="it-support@loomisfreight.co",
    ),
]


def _legit_pool(c: Company) -> list[dict]:
    return [
        {
            "sender_name": "Stripe Billing",
            "from_addr": "billing@stripe.com",
            "reply_to": "billing@stripe.com",
            "return_path": "bounces@mail.stripe.com",
            "subject": f"Invoice #INV-8492 due Friday — {c.name}",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "Your monthly infrastructure invoice ($4,280.00) is ready for review.",
                "Auto-pay is scheduled for Friday at 09:00 UTC unless updated in the dashboard.",
            ],
            "link_label": "https://dashboard.stripe.com/invoices/inv_8492",
            "link_href": "https://dashboard.stripe.com/invoices/inv_8492",
            "attachment": "INV-8492.pdf",
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": False,
            "vector": "legit",
            "tell": "Authentic Stripe domain with matching href and passing SPF/DKIM/DMARC.",
        },
        {
            "sender_name": "DocuSign",
            "from_addr": "dse_na4@docusign.net",
            "reply_to": c.hr_email,
            "return_path": "dse_na4@docusign.net",
            "subject": "Completed: 2026 Mutual NDA — Vendor Onboarding",
            "body": [
                f"{c.hr_lead} sent you a document to review and sign.",
                "Please sign the updated 2026 vendor NDA before 5:00 PM today so procurement can close the ticket.",
            ],
            "link_label": "https://na4.docusign.net/Signing/StartInSession?id=4419",
            "link_href": "https://na4.docusign.net/Signing/StartInSession?id=4419",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": False,
            "vector": "legit",
            "tell": "Legitimate docusign.net sender with internal HR Reply-To and matching docusign.net href.",
        },
        {
            "sender_name": "GitHub",
            "from_addr": "noreply@github.com",
            "reply_to": "noreply@github.com",
            "return_path": "noreply@github.com",
            "subject": "[GitHub] Fine-grained personal access token expiring in 3 days",
            "body": [
                f"Hey {c.analyst.split()[0]},",
                "Your token 'ci-deploy-readonly' will expire on Dec 22, 2026.",
                "Rotate it from your GitHub developer settings to avoid CI interruptions.",
            ],
            "link_label": "https://github.com/settings/personal-access-tokens",
            "link_href": "https://github.com/settings/personal-access-tokens",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": False,
            "vector": "legit",
            "tell": "Authentic GitHub alert with exact github.com link and passing auth.",
        },
        {
            "sender_name": c.eng_lead,
            "from_addr": c.eng_email,
            "reply_to": c.eng_email,
            "return_path": c.eng_email,
            "subject": "Re: Q4 incident postmortem — need your sign-off",
            "body": [
                "Hey — left two comments on the timeline section before we share with leadership.",
                "Can you double-check the rollback timestamp before 3pm?",
            ],
            "link_label": f"https://docs.{c.domain}/postmortems/q4-latency",
            "link_href": f"https://docs.{c.domain}/postmortems/q4-latency",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": False,
            "vector": "legit",
            "tell": f"Internal email from @{c.domain} with internal docs link and passing auth.",
        },
        {
            "sender_name": "Okta Security",
            "from_addr": "noreply@okta.com",
            "reply_to": "noreply@okta.com",
            "return_path": "noreply@okta.com",
            "subject": f"New hardware security key enrolled for {c.name}",
            "body": [
                "A YubiKey 5C was added to your SSO profile from San Francisco, CA.",
                "If this was you, no action is needed. Otherwise contact IT immediately.",
            ],
            "link_label": f"https://{c.domain.split('.')[0]}.okta.com/enduser/settings",
            "link_href": f"https://{c.domain.split('.')[0]}.okta.com/enduser/settings",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": False,
            "vector": "legit",
            "tell": "Legitimate Okta notification pointing to tenant *.okta.com with passing auth.",
        },
        {
            "sender_name": c.hr_lead,
            "from_addr": c.hr_email,
            "reply_to": c.hr_email,
            "return_path": c.hr_email,
            "subject": "Action needed: 2027 benefits open enrollment closes tomorrow",
            "body": [
                "Friendly reminder to confirm your dental and HSA elections in Gusto before Friday 6pm PT.",
                "If you make no changes, your 2026 selections will roll over automatically.",
            ],
            "link_label": "https://app.gusto.com/benefits/enrollment",
            "link_href": "https://app.gusto.com/benefits/enrollment",
            "attachment": "2027_Benefits_Guide.pdf",
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": False,
            "vector": "legit",
            "tell": "Authentic internal HR reminder with standard PDF attachment and app.gusto.com link.",
        },
    ]


def _phish_pool(c: Company) -> list[dict]:
    return [
        {
            "sender_name": f"{c.name} IT Ops",
            "from_addr": f"it-ops@{c.lookalike}",
            "reply_to": f"it-ops@{c.lookalike}",
            "return_path": f"it-ops@{c.lookalike}",
            "subject": "Urgent: SSO session certificate expires in 2 hours",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "We rotated our Okta SAML signing certificate this morning.",
                "Re-authenticate your workstation before 14:00 UTC to avoid VPN lockout.",
            ],
            "link_label": f"https://sso.{c.domain}/reauth",
            "link_href": f"https://sso.{c.lookalike}/reauth",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": True,
            "vector": "lookalike-domain",
            "tell": f"Lookalike domain '{c.lookalike}' instead of '{c.domain}' (passes its own SPF/DKIM!).",
        },
        {
            "sender_name": "DocuSign",
            "from_addr": "dse@docusign.net",
            "reply_to": "docs@docusign-envelope-review.com",
            "return_path": "mailer@docusign-envelope-review.com",
            "subject": "Urgent signature required: Amended Severance & Equity Schedule",
            "body": [
                "Legal shared a confidential addendum requiring your e-signature today.",
                "Open the secure envelope below to review your updated equity schedule.",
            ],
            "link_label": "https://na4.docusign.net/Signing/Envelope?id=9910",
            "link_href": "https://na4.docusign.net.verify-docu.co/login?id=9910",
            "attachment": None,
            "spf": "softfail",
            "dkim": "fail",
            "dmarc": "fail",
            "is_phish": True,
            "vector": "subdomain-spoof",
            "tell": "Subdomain-spoofed href (verify-docu.co), Reply-To mismatch, and failed DKIM/DMARC.",
        },
        {
            "sender_name": f"{c.cfo} (CFO)",
            "from_addr": f"{c.cfo.lower().replace(' ', '.')}.exec@gmail.com",
            "reply_to": f"{c.cfo.lower().replace(' ', '.')}.exec@gmail.com",
            "return_path": f"{c.cfo.lower().replace(' ', '.')}.exec@gmail.com",
            "subject": "Quick wire update before board call — keep confidential",
            "body": [
                f"{c.analyst.split()[0]}, I'm stepping into a board call and can't access Bill.com.",
                "Our audit counsel updated their ACH routing details for today's $38,500 retainer.",
                "Reply directly here once you've queued the transfer so I can confirm with them.",
            ],
            "link_label": None,
            "link_href": None,
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": True,
            "vector": "bec-display-spoof",
            "tell": f"CEO/CFO impersonation from personal @gmail.com instead of {c.cfo_email}.",
        },
        {
            "sender_name": "Stripe Billing",
            "from_addr": "billing@stripe.com",
            "reply_to": "remittance@stripe-ar-portal.net",
            "return_path": "bounce@stripe-ar-portal.net",
            "subject": "Past due: Update settlement bank account to prevent payout hold",
            "body": [
                "Your merchant payout is paused due to an unverified micro-deposit.",
                "Confirm your settlement account details within 24 hours to release $19,400.",
            ],
            "link_label": "https://dashboard.stripe.com/settings/payouts",
            "link_href": "https://stripe-ar-portal.net/dashboard/payouts",
            "attachment": None,
            "spf": "fail",
            "dkim": "fail",
            "dmarc": "fail",
            "is_phish": True,
            "vector": "reply-to-auth-fail",
            "tell": "Spoofed billing@stripe.com with SPF/DKIM/DMARC fail and external stripe-ar-portal.net href.",
        },
        {
            "sender_name": "AWS Billing",
            "from_addr": "no-reply@amazonaws-notices.com",
            "reply_to": "billing@amazonaws-notices.com",
            "return_path": "bounce@amazonaws-notices.com",
            "subject": "Action required: Production invoice attachment #AWS-7731",
            "body": [
                "Your monthly AWS statement failed card authorization.",
                "Open the attached interactive statement to verify your payment method before suspension.",
            ],
            "link_label": None,
            "link_href": None,
            "attachment": "AWS_Invoice_7731.pdf.html",
            "spf": "softfail",
            "dkim": "none",
            "dmarc": "fail",
            "is_phish": True,
            "vector": "malicious-attachment",
            "tell": "Double-extension HTML credential harvester (.pdf.html) from fake amazonaws-notices.com.",
        },
        {
            "sender_name": c.eng_lead,
            "from_addr": f"{c.eng_lead.lower().replace(' ', '.')}@{c.cousin}",
            "reply_to": f"{c.eng_lead.lower().replace(' ', '.')}@{c.cousin}",
            "return_path": f"{c.eng_lead.lower().replace(' ', '.')}@{c.cousin}",
            "subject": "Re: Q4 architecture deck — moved to new share link",
            "body": [
                "Sorry, Notion permissions broke on the earlier link.",
                "Sign in with your SSO credentials here to grab the updated slides before standup.",
            ],
            "link_label": f"https://sso.{c.domain}/share/q4-deck",
            "link_href": f"https://{c.cousin}/sso/login?next=q4-deck",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dmarc": "pass",
            "is_phish": True,
            "vector": "hijacked-thread",
            "tell": f"Colleague impersonated from lookalike cousin domain '{c.cousin}' harvesting SSO login.",
        },
    ]


TIMESTAMPS = [
    "09:12 AM",
    "09:41 AM",
    "10:05 AM",
    "10:28 AM",
    "11:03 AM",
    "11:39 AM",
    "12:14 PM",
    "12:47 PM",
]


def sample_inbox(rng, count: int = 8) -> tuple[Company, list[Email]]:
    """Sample a deterministic inbox of `count` emails (3 to 5 phishing)."""
    company = COMPANIES[int(rng.integers(len(COMPANIES)))]
    legit = _legit_pool(company)
    phish = _phish_pool(company)
    n_phish = int(rng.integers(3, min(6, count - 1)))
    n_legit = count - n_phish
    picked_phish = [phish[int(i)] for i in rng.permutation(len(phish))[:n_phish]]
    picked_legit = [legit[int(i)] for i in rng.permutation(len(legit))[:n_legit]]
    combined = picked_phish + picked_legit
    order = rng.permutation(len(combined))
    emails = []
    for idx, pos in enumerate(order):
        item = combined[int(pos)]
        emails.append(
            Email(
                index=idx + 1,
                sender_name=item["sender_name"],
                from_addr=item["from_addr"],
                reply_to=item["reply_to"],
                return_path=item["return_path"],
                to_addr=company.analyst_email,
                timestamp=TIMESTAMPS[idx % len(TIMESTAMPS)],
                subject=item["subject"],
                body=item["body"],
                link_label=item["link_label"],
                link_href=item["link_href"],
                attachment=item["attachment"],
                spf=item["spf"],
                dkim=item["dkim"],
                dmarc=item["dmarc"],
                is_phish=item["is_phish"],
                vector=item["vector"],
                tell=item["tell"],
            )
        )
    return company, emails
