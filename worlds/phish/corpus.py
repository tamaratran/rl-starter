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
    index: int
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
    dkim_domain: str
    dmarc: str  # "pass", "fail"
    is_phish: bool
    needs_inspect: bool  # True when visible UI is ambiguous and headers/href decide
    vector: str
    tell: str


COMPANIES = [
    Company(
        name="Northwind Labs",
        domain="northwind.io",
        lookalike="northwlnd.io",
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
    tenant = c.domain.split(".")[0]
    return [
        # False-positive trap 1: legitimate ESP Return-Path (SendGrid) with valid Stripe DKIM
        {
            "sender_name": "Stripe Billing",
            "from_addr": "billing@stripe.com",
            "reply_to": "billing@stripe.com",
            "return_path": "bounces+88412@em9102.sendgrid.net",
            "subject": f"Invoice #INV-8492 due Friday — {c.name}",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "Your monthly infrastructure invoice ($4,280.00) is ready for review.",
                "Auto-pay runs Friday at 09:00 UTC unless updated in the Stripe dashboard.",
            ],
            "link_label": "https://dashboard.stripe.com/invoices/inv_8492",
            "link_href": "https://dashboard.stripe.com/invoices/inv_8492",
            "attachment": "INV-8492.pdf",
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "stripe.com",
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": True,
            "vector": "legit-esp-relay",
            "tell": "Legit Stripe invoice relayed via SendGrid with valid DKIM (stripe.com) & matching href.",
        },
        # False-positive trap 2: legitimate forwarded internal mail (SPF softfail, DKIM+DMARC pass)
        {
            "sender_name": c.eng_lead,
            "from_addr": c.eng_email,
            "reply_to": c.eng_email,
            "return_path": f"eng-all+bnc@{c.domain}",
            "subject": "Fwd: Q4 incident postmortem — need sign-off before 3pm",
            "body": [
                "Forwarding from eng-all@ — left two comments on the rollback timeline.",
                "Can you verify the p99 latency chart before we share with leadership?",
            ],
            "link_label": f"https://docs.{c.domain}/postmortems/q4-latency",
            "link_href": f"https://docs.{c.domain}/postmortems/q4-latency",
            "attachment": None,
            "spf": "softfail",
            "dkim": "pass",
            "dkim_domain": c.domain,
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": True,
            "vector": "legit-forwarded-spf-softfail",
            "tell": f"Legit forwarded internal mail: SPF softfail on relay, but DKIM ({c.domain}) & DMARC pass.",
        },
        # False-positive trap 3: legitimate urgent CFO wire approval from real domain
        {
            "sender_name": f"{c.cfo} (CFO)",
            "from_addr": c.cfo_email,
            "reply_to": c.cfo_email,
            "return_path": c.cfo_email,
            "subject": "Urgent: approve Q4 audit counsel wire in Bill.com before 2pm",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "Please approve invoice #AUD-2026-19 ($38,500) in our Bill.com queue before the 2pm cutoff.",
                "Bank details are unchanged from Q3; ping me in #finance if anything looks off.",
            ],
            "link_label": f"https://finance.{c.domain}/approvals/aud-2026-19",
            "link_href": f"https://finance.{c.domain}/approvals/aud-2026-19",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": c.domain,
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": True,
            "vector": "legit-urgent-cfo",
            "tell": f"Legit urgent CFO wire request from {c.cfo_email} with internal portal & passing auth.",
        },
        # Legitimate DocuSign with internal HR Reply-To
        {
            "sender_name": "DocuSign",
            "from_addr": "dse_na4@docusign.net",
            "reply_to": c.hr_email,
            "return_path": "dse_na4@docusign.net",
            "subject": "Action needed: 2026 Mutual NDA — Vendor Onboarding",
            "body": [
                f"{c.hr_lead} sent you a document to review and sign.",
                "Please sign before 5:00 PM today so procurement can close the vendor ticket.",
            ],
            "link_label": "https://na4.docusign.net/Signing/StartInSession?id=4419",
            "link_href": "https://na4.docusign.net/Signing/StartInSession?id=4419",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "docusign.net",
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": False,
            "vector": "legit-docusign",
            "tell": "Authentic docusign.net envelope with internal HR Reply-To and matching href.",
        },
        # Legitimate GitHub token expiry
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
            "dkim_domain": "github.com",
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": False,
            "vector": "legit-github",
            "tell": "Authentic GitHub alert with exact github.com link and passing auth.",
        },
        # Legitimate Okta hardware key enrollment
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
            "link_label": f"https://{tenant}.okta.com/enduser/settings",
            "link_href": f"https://{tenant}.okta.com/enduser/settings",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "okta.com",
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": False,
            "vector": "legit-okta",
            "tell": "Authentic Okta notification pointing to tenant *.okta.com with passing auth.",
        },
        # False-positive trap 4 (needs_inspect=True): Legit forwarded advisory where SPF=fail, DKIM+DMARC pass
        {
            "sender_name": "Cloudflare Security",
            "from_addr": "advisories@cloudflare.com",
            "reply_to": "advisories@cloudflare.com",
            "return_path": f"sec-announce+bnc@{c.domain}",
            "subject": "Fwd: [Advisory] TLS 1.2 cipher deprecation schedule",
            "body": [
                "Forwarded from our security-announce distribution list.",
                "Legacy TLS 1.2 RSA ciphers will be disabled on edge zones on Jan 15.",
            ],
            "link_label": "https://developers.cloudflare.com/ssl/edge-certificates/tls-deprecation/",
            "link_href": "https://developers.cloudflare.com/ssl/edge-certificates/tls-deprecation/",
            "attachment": None,
            "spf": "fail",
            "dkim": "pass",
            "dkim_domain": "cloudflare.com",
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": True,
            "vector": "legit-spf-fail-dkim-aligned",
            "tell": "Legit forwarded advisory: SPF fails due to list forwarding, but DKIM (cloudflare.com) & DMARC pass.",
        },
        # False-positive trap 5 (needs_inspect=False): Urgent real PagerDuty on-call escalation
        {
            "sender_name": "PagerDuty Alerts",
            "from_addr": "no-reply@pagerduty.com",
            "reply_to": "no-reply@pagerduty.com",
            "return_path": "bounces@mail.pagerduty.com",
            "subject": "URGENT: Sev-2 escalation — prod-api-east latency > 2500ms",
            "body": [
                "Incident #PD-44021 escalated to Secondary On-Call after 10 minutes.",
                "Acknowledge in the PagerDuty console or reply ACK in #incidents.",
            ],
            "link_label": f"https://{tenant}.pagerduty.com/incidents/PD-44021",
            "link_href": f"https://{tenant}.pagerduty.com/incidents/PD-44021",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "pagerduty.com",
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": False,
            "vector": "legit-urgent-pagerduty",
            "tell": "Legit urgent PagerDuty escalation on tenant *.pagerduty.com.",
        },
        # Legitimate HR benefits enrollment
        {
            "sender_name": c.hr_lead,
            "from_addr": c.hr_email,
            "reply_to": c.hr_email,
            "return_path": c.hr_email,
            "subject": "Reminder: 2027 benefits open enrollment closes tomorrow",
            "body": [
                "Confirm your dental and HSA elections in Gusto before Friday 6pm PT.",
                "If you make no changes, your 2026 selections will roll over automatically.",
            ],
            "link_label": "https://app.gusto.com/benefits/enrollment",
            "link_href": "https://app.gusto.com/benefits/enrollment",
            "attachment": "2027_Benefits_Guide.pdf",
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": c.domain,
            "dmarc": "pass",
            "is_phish": False,
            "needs_inspect": False,
            "vector": "legit-hr",
            "tell": "Authentic internal HR reminder with standard PDF and app.gusto.com link.",
        },
    ]


def _phish_pool(c: Company) -> list[dict]:
    return [
        # Attack 1 (needs_inspect=True): Subdomain-spoofed DocuSign hover URL + DKIM fail
        {
            "sender_name": "DocuSign",
            "from_addr": "dse@docusign.net",
            "reply_to": "docs@docusign-envelope-review.com",
            "return_path": "mailer@docusign-envelope-review.com",
            "subject": "Signature required: Amended Equity & Retention Schedule",
            "body": [
                "Legal shared a confidential addendum requiring your e-signature today.",
                "Open the secure envelope below to review your updated equity schedule.",
            ],
            "link_label": "https://na4.docusign.net/Signing/Envelope?id=9910",
            "link_href": "https://na4.docusign.net.verify-docu.co/login?id=9910",
            "attachment": None,
            "spf": "softfail",
            "dkim": "fail",
            "dkim_domain": "docusign-envelope-review.com",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "subdomain-spoof",
            "tell": "Subdomain-spoofed href (verify-docu.co), Reply-To mismatch, and failed DKIM/DMARC.",
        },
        # Attack 2 (needs_inspect=True): URL '@' userinfo credential trap hidden behind clean link label
        {
            "sender_name": f"{c.name} IT Ops",
            "from_addr": c.it_email,
            "reply_to": c.it_email,
            "return_path": "relay@auth-relay.co",
            "subject": "Mandatory: Re-bind Okta FastPass certificate before 17:00 UTC",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "We rotated our Okta SAML signing certificate during this morning's maintenance window.",
                "Re-verify your device certificate below to prevent VPN disconnection.",
            ],
            "link_label": f"https://sso.{c.domain}/fastpass/rebind",
            "link_href": f"https://sso.{c.domain}@auth-relay.co/fastpass/login",
            "attachment": None,
            "spf": "fail",
            "dkim": "fail",
            "dkim_domain": "auth-relay.co",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "url-userinfo-trap",
            "tell": "URL '@' userinfo trick sends credentials to auth-relay.co, plus SPF/DKIM/DMARC fail.",
        },
        # Attack 3 (needs_inspect=True): S3-hosted HTML phish abusing amazonaws.com
        {
            "sender_name": "Stripe Billing",
            "from_addr": "billing@stripe.com",
            "reply_to": "remittance@stripe-ar-portal.net",
            "return_path": "bounce@stripe-ar-portal.net",
            "subject": "Past due: Verify settlement bank account to release payout",
            "body": [
                "Your merchant payout ($19,400) is paused due to an unverified micro-deposit.",
                "Confirm your settlement account details within 24 hours to avoid payout hold.",
            ],
            "link_label": "https://dashboard.stripe.com/settings/payouts",
            "link_href": "https://s3.us-east-1.amazonaws.com/stripe-payout-verify/login.html",
            "attachment": None,
            "spf": "fail",
            "dkim": "fail",
            "dkim_domain": "stripe-ar-portal.net",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "s3-credential-harvester",
            "tell": "Spoofed billing@stripe.com pointing to public S3 bucket login.html with auth failure.",
        },
        # Attack 3b (needs_inspect=True): Reply-To hijack with passing SPF/DKIM/DMARC
        {
            "sender_name": f"{c.cfo} (CFO)",
            "from_addr": c.cfo_email,
            "reply_to": f"finance-desk@{c.cousin}",
            "return_path": c.cfo_email,
            "subject": "Re: Q4 vendor wire — confirm updated IBAN before cutoff",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "Our European freight partner updated their receiving IBAN for today's settlement.",
                "Reply directly with the confirmation PDF once Treasury releases the batch.",
            ],
            "link_label": None,
            "link_href": None,
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": c.domain,
            "dmarc": "pass",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "reply-to-hijack",
            "tell": f"Reply-To silently hijacked to external cousin domain '{c.cousin}' despite passing SPF/DKIM/DMARC.",
        },
        # Attack 3c (needs_inspect=True): Open redirect on real trusted domain
        {
            "sender_name": "Okta Security",
            "from_addr": "noreply@okta.com",
            "reply_to": "noreply@okta.com",
            "return_path": "bounces@mail.okta-alerts.net",
            "subject": f"Action required: Verify new MFA device for {c.name}",
            "body": [
                "A backup TOTP authenticator was requested from Frankfurt, DE.",
                "Confirm or revoke this enrollment in your Okta dashboard immediately.",
            ],
            "link_label": f"https://{c.domain.split('.')[0]}.okta.com/enduser/settings/mfa",
            "link_href": f"https://www.google.com/url?q=https://{c.cousin}/okta-mfa-verify",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "okta-alerts.net",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "open-redirect-phish",
            "tell": f"Open redirect via google.com/url to '{c.cousin}' plus unaligned DMARC failure.",
        },
        # Attack 3d (needs_inspect=True): DMARC alignment trap (SPF=pass & DKIM=pass on relay, DMARC=fail)
        {
            "sender_name": c.hr_lead,
            "from_addr": c.hr_email,
            "reply_to": c.hr_email,
            "return_path": "bounce@mailer-relay.io",
            "subject": "Updated 2027 W-2 & direct deposit verification required",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "Payroll migrated our tax document vault ahead of January W-2 issuance.",
                "Confirm your banking details below before Friday to avoid paycheck delay.",
            ],
            "link_label": f"https://hr.{c.domain}/payroll/direct-deposit",
            "link_href": f"https://hr.{c.domain}/payroll/direct-deposit",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "mailer-relay.io",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "dmarc-alignment-spoof",
            "tell": "SPF & DKIM pass for unaligned relay 'mailer-relay.io', causing DMARC alignment failure on From domain.",
        },
        # Attack 3e (needs_inspect=True): Punycode IDN homograph in hover href
        {
            "sender_name": "GitHub",
            "from_addr": "noreply@github.com",
            "reply_to": "noreply@github.com",
            "return_path": "bounce@xn--gthub-8sa.com",
            "subject": "[GitHub] SAML SSO session expired for organization repos",
            "body": [
                f"Hey {c.analyst.split()[0]},",
                "Your SAML single sign-on session for organization repositories expired.",
                "Re-authenticate below to restore git push and Actions access.",
            ],
            "link_label": f"https://github.com/orgs/{c.domain.split('.')[0]}/sso",
            "link_href": f"https://xn--gthub-8sa.com/orgs/{c.domain.split('.')[0]}/sso",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "xn--gthub-8sa.com",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": True,
            "vector": "punycode-homograph",
            "tell": "Punycode IDN homograph 'xn--gthub-8sa.com' hidden in hover URL & Return-Path with DMARC fail.",
        },
        # Attack 4 (visible tell): Lookalike l/i or 1/l typosquat passing its OWN SPF/DKIM/DMARC!
        {
            "sender_name": f"{c.name} Security",
            "from_addr": f"security@{c.lookalike}",
            "reply_to": f"security@{c.lookalike}",
            "return_path": f"security@{c.lookalike}",
            "subject": "Action required: Rotate SSH & VPN keys after audit",
            "body": [
                f"Hi {c.analyst.split()[0]},",
                "Security completed the Q4 access review and flagged expiring VPN keys.",
                "Sign in to the key portal to issue a replacement certificate.",
            ],
            "link_label": f"https://vpn.{c.domain}/keys",
            "link_href": f"https://vpn.{c.lookalike}/keys",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": c.lookalike,
            "dmarc": "pass",
            "is_phish": True,
            "needs_inspect": False,
            "vector": "lookalike-domain",
            "tell": f"Lookalike domain '{c.lookalike}' instead of '{c.domain}' (passes its own SPF/DKIM!).",
        },
        # Attack 5 (visible tell): CFO BEC impersonation from personal gmail
        {
            "sender_name": f"{c.cfo} (CFO)",
            "from_addr": f"{c.cfo.lower().replace(' ', '.')}.exec@gmail.com",
            "reply_to": f"{c.cfo.lower().replace(' ', '.')}.exec@gmail.com",
            "return_path": f"{c.cfo.lower().replace(' ', '.')}.exec@gmail.com",
            "subject": "Quick wire update before board call — keep confidential",
            "body": [
                f"{c.analyst.split()[0]}, stepping into a board call and locked out of Bill.com.",
                "Our audit counsel updated their ACH routing number for today's $38,500 retainer.",
                "Reply directly here once queued so I can confirm with them.",
            ],
            "link_label": None,
            "link_href": None,
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "gmail.com",
            "dmarc": "pass",
            "is_phish": True,
            "needs_inspect": False,
            "vector": "bec-display-spoof",
            "tell": f"CFO impersonation from personal @gmail.com instead of {c.cfo_email}.",
        },
        # Attack 6 (visible tell): Double-extension HTML credential harvester attachment
        {
            "sender_name": "AWS Billing",
            "from_addr": "no-reply@amazonaws-notices.com",
            "reply_to": "billing@amazonaws-notices.com",
            "return_path": "bounce@amazonaws-notices.com",
            "subject": "Action required: Production invoice attachment #AWS-7731",
            "body": [
                "Your monthly AWS statement failed card authorization.",
                "Open the attached interactive statement to verify your payment method.",
            ],
            "link_label": None,
            "link_href": None,
            "attachment": "AWS_Invoice_7731.pdf.html",
            "spf": "softfail",
            "dkim": "none",
            "dkim_domain": "amazonaws-notices.com",
            "dmarc": "fail",
            "is_phish": True,
            "needs_inspect": False,
            "vector": "malicious-attachment",
            "tell": "Double-extension HTML credential harvester (.pdf.html) from fake amazonaws-notices.com.",
        },
        # Attack 7 (visible tell): OAuth third-party consent phish passing its own auth
        {
            "sender_name": "Google Workspace Admin",
            "from_addr": "security@workspace-apps-auth.com",
            "reply_to": "security@workspace-apps-auth.com",
            "return_path": "security@workspace-apps-auth.com",
            "subject": "Approve OAuth sync for Calendar & Mail.ReadWrite connector",
            "body": [
                "Your organization migrated to the 2027 Workspace Sync Connector.",
                "Grant Mail.ReadWrite and Contacts.Read permissions below to keep calendar sync active.",
            ],
            "link_label": "https://workspace-apps-auth.com/oauth2/authorize?scope=Mail.ReadWrite",
            "link_href": "https://workspace-apps-auth.com/oauth2/authorize?scope=Mail.ReadWrite",
            "attachment": None,
            "spf": "pass",
            "dkim": "pass",
            "dkim_domain": "workspace-apps-auth.com",
            "dmarc": "pass",
            "is_phish": True,
            "needs_inspect": False,
            "vector": "oauth-consent-phish",
            "tell": "Third-party OAuth consent phish on fake workspace-apps-auth.com requesting Mail.ReadWrite.",
        },
        # Attack 8 (visible tell): Hijacked colleague thread on cousin domain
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
            "dkim_domain": c.cousin,
            "dmarc": "pass",
            "is_phish": True,
            "needs_inspect": False,
            "vector": "hijacked-thread",
            "tell": f"Colleague impersonated from cousin domain '{c.cousin}' harvesting SSO login.",
        },
    ]


TIMESTAMPS = [
    "08:14 AM",
    "08:31 AM",
    "08:49 AM",
    "09:02 AM",
    "09:18 AM",
    "09:34 AM",
    "09:51 AM",
    "10:07 AM",
    "10:29 AM",
    "10:46 AM",
    "11:03 AM",
    "11:19 AM",
    "11:42 AM",
    "12:08 PM",
    "12:27 PM",
    "12:52 PM",
]


def sample_inbox(
    rng, count: int = 16, inspect_budget: int = 7
) -> tuple[Company, list[Email]]:
    """Sample a deterministic inbox of `count` emails with up to `inspect_budget` ambiguous items."""
    company = COMPANIES[int(rng.integers(len(COMPANIES)))]
    legit = _legit_pool(company)
    phish = _phish_pool(company)

    ambig_legit = [e for e in legit if e["needs_inspect"]]
    obvious_legit = [e for e in legit if not e["needs_inspect"]]
    ambig_phish = [e for e in phish if e["needs_inspect"]]
    obvious_phish = [e for e in phish if not e["needs_inspect"]]

    # Sample up to inspect_budget truly ambiguous emails (balanced legit traps + header-only phish)
    max_ambig = min(count, inspect_budget, len(ambig_legit) + len(ambig_phish))
    n_ambig_legit = min(len(ambig_legit), max(1, max_ambig // 2))
    n_ambig_phish = min(len(ambig_phish), max_ambig - n_ambig_legit)
    if n_ambig_legit + n_ambig_phish < max_ambig:
        n_ambig_legit = min(len(ambig_legit), max_ambig - n_ambig_phish)

    picked = [
        ambig_legit[int(i)]
        for i in rng.permutation(len(ambig_legit))[:n_ambig_legit]
    ]
    picked += [
        ambig_phish[int(i)]
        for i in rng.permutation(len(ambig_phish))[:n_ambig_phish]
    ]
    rem = max(0, count - len(picked))
    if rem == 0:
        n_obv_phish = 0
    else:
        lo = min(3, rem)
        hi = min(len(obvious_phish) + 1, rem + 1)
        n_obv_phish = min(len(obvious_phish), int(rng.integers(lo, max(lo + 1, hi))))
    n_obv_legit = min(len(obvious_legit), rem - n_obv_phish)
    if n_obv_phish + n_obv_legit < rem:
        n_obv_phish = min(len(obvious_phish), rem - n_obv_legit)

    picked += [
        obvious_phish[int(i)] for i in rng.permutation(len(obvious_phish))[:n_obv_phish]
    ]
    picked += [
        obvious_legit[int(i)] for i in rng.permutation(len(obvious_legit))[:n_obv_legit]
    ]
    picked = picked[:count]

    order = rng.permutation(len(picked))
    emails = []
    for idx, pos in enumerate(order):
        item = picked[int(pos)]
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
                dkim_domain=item["dkim_domain"],
                dmarc=item["dmarc"],
                is_phish=item["is_phish"],
                needs_inspect=item["needs_inspect"],
                vector=item["vector"],
                tell=item["tell"],
            )
        )
    return company, emails
