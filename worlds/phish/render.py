"""Render the corporate email client UI for Whim/Phish-v0 observations."""

from __future__ import annotations

import textwrap

from PIL import Image, ImageDraw

from worlds.fonts import sans, typeface

from .corpus import Company, Email

WIDTH, HEIGHT = 960, 740

TOP_BG = (17, 24, 39)
SIDEBAR_BG = (248, 250, 252)
PANE_BG = (255, 255, 255)
BORDER = (226, 232, 240)
INK = (15, 23, 42)
MUTED = (100, 116, 139)
SUBTLE = (241, 245, 249)
SELECT_BG = (239, 246, 255)
SELECT_BAR = (37, 99, 235)
GREEN = (22, 163, 74)
GREEN_BG = (220, 252, 231)
RED = (220, 38, 38)
RED_BG = (254, 226, 226)
AMBER = (217, 119, 6)
HEADER_BG = (248, 250, 252)


def _mono(size: int):
    return typeface("DejaVuSansMono.ttf", size)


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def render_client(
    company: Company,
    emails: list[Email],
    selected: int,
    inspected: set[int],
    decisions: dict[int, str],
    step: int,
    limit: int,
    inspect_budget: int = 6,
    status_note: str = "",
    reveal_truth: bool = False,
) -> Image.Image:
    """Render a 960x620 corporate mail client image."""
    img = Image.new("RGB", (WIDTH, HEIGHT), PANE_BG)
    draw = ImageDraw.Draw(img)

    # Top chrome bar
    draw.rectangle([0, 0, WIDTH, 46], fill=TOP_BG)
    draw.text(
        (16, 13),
        f"{company.name} Mail  ·  @{company.domain}",
        fill=(248, 250, 252),
        font=sans(14, bold=True),
    )
    insp_left = max(0, inspect_budget - len(inspected))
    right_label = (
        f"INSPECTS {insp_left}/{inspect_budget}  ·  "
        f"TRIAGED {len(decisions)}/{len(emails)}  ·  STEP {step}/{limit}"
    )
    rw = draw.textlength(right_label, font=_mono(11))
    draw.text((WIDTH - rw - 16, 16), right_label, fill=(148, 163, 184), font=_mono(11))

    # Left inbox list (12 compact rows)
    sidebar_w = 324
    draw.rectangle([0, 46, sidebar_w, HEIGHT], fill=SIDEBAR_BG)
    draw.line([sidebar_w, 46, sidebar_w, HEIGHT], fill=BORDER, width=1)

    row_h = (HEIGHT - 46) // len(emails)
    for i, mail in enumerate(emails):
        y0 = 46 + i * row_h
        y1 = y0 + row_h
        is_sel = mail.index == selected
        if is_sel:
            draw.rectangle([0, y0, sidebar_w - 1, y1], fill=SELECT_BG)
            draw.rectangle([0, y0, 4, y1], fill=SELECT_BAR)
        draw.line([0, y1 - 1, sidebar_w, y1 - 1], fill=BORDER, width=1)

        # Row top: #id + sender + triage pill
        draw.text(
            (10, y0 + 6),
            f"#{mail.index}",
            fill=SELECT_BAR if is_sel else MUTED,
            font=_mono(10),
        )
        draw.text(
            (34, y0 + 5),
            _truncate(mail.sender_name, 20),
            fill=INK,
            font=sans(11, bold=True),
        )

        dec = decisions.get(mail.index)
        if dec == "approve":
            badge_bg, badge_fg, badge_txt = GREEN_BG, GREEN, "APPROVE"
        elif dec == "quarantine":
            badge_bg, badge_fg, badge_txt = RED_BG, RED, "QUARANTINE"
        else:
            badge_bg, badge_fg, badge_txt = SUBTLE, MUTED, "PENDING"
        bw = int(draw.textlength(badge_txt, font=sans(8, bold=True))) + 10
        bx = sidebar_w - bw - 8
        draw.rounded_rectangle([bx, y0 + 5, bx + bw, y0 + 18], radius=3, fill=badge_bg)
        draw.text((bx + 5, y0 + 6), badge_txt, fill=badge_fg, font=sans(8, bold=True))

        # Row bottom: subject preview + inspected/truth mark
        draw.text(
            (10, y0 + 24),
            _truncate(mail.subject, 34),
            fill=(71, 85, 105),
            font=sans(10),
        )
        if reveal_truth:
            expected = "quarantine" if mail.is_phish else "approve"
            ok = dec == expected
            mark = "OK" if ok else "MISS"
            mcol = GREEN if ok else RED
            mw = draw.textlength(mark, font=sans(9, bold=True))
            draw.text(
                (sidebar_w - mw - 8, y0 + 24), mark, fill=mcol, font=sans(9, bold=True)
            )
        elif mail.index in inspected:
            iw = draw.textlength("hdr", font=_mono(9))
            draw.text(
                (sidebar_w - iw - 8, y0 + 24), "hdr", fill=SELECT_BAR, font=_mono(9)
            )

    # Right reading pane
    px = sidebar_w + 22
    pw = WIDTH - px - 22
    mail = emails[selected - 1]

    y = 62
    for line in textwrap.wrap(mail.subject, width=54)[:2]:
        draw.text((px, y), line, fill=INK, font=sans(16, bold=True))
        y += 22

    y += 4
    draw.text((px, y), "From:", fill=MUTED, font=sans(11, bold=True))
    draw.text(
        (px + 42, y),
        f"{mail.sender_name} <{mail.from_addr}>",
        fill=INK,
        font=sans(11),
    )
    y += 18
    draw.text((px, y), "To:", fill=MUTED, font=sans(11, bold=True))
    draw.text(
        (px + 42, y), f"{company.analyst} <{mail.to_addr}>", fill=MUTED, font=sans(11)
    )
    tw = draw.textlength(mail.timestamp, font=sans(11))
    draw.text((WIDTH - tw - 22, y), mail.timestamp, fill=MUTED, font=sans(11))
    y += 20
    draw.line([px, y, WIDTH - 22, y], fill=BORDER, width=1)
    y += 14

    for para in mail.body:
        for line in textwrap.wrap(para, width=74):
            draw.text((px, y), line, fill=(30, 41, 59), font=sans(12))
            y += 18
        y += 6

    if mail.link_label:
        y += 2
        draw.rounded_rectangle(
            [px, y, px + pw, y + 34],
            radius=6,
            fill=(239, 246, 255),
            outline=(191, 219, 254),
            width=1,
        )
        draw.text((px + 12, y + 9), "Link:", fill=SELECT_BAR, font=sans(11, bold=True))
        draw.text(
            (px + 50, y + 10),
            _truncate(mail.link_label, 66),
            fill=SELECT_BAR,
            font=_mono(11),
        )
        y += 44

    if mail.attachment:
        chip_w = min(pw, int(draw.textlength(mail.attachment, font=_mono(11))) + 110)
        draw.rounded_rectangle(
            [px, y, px + chip_w, y + 30],
            radius=6,
            fill=SUBTLE,
            outline=BORDER,
            width=1,
        )
        draw.text((px + 12, y + 8), "Attachment:", fill=MUTED, font=sans(11, bold=True))
        draw.text((px + 94, y + 8), mail.attachment, fill=INK, font=_mono(11))
        y += 38

    # Headers & Link Inspector drawer
    drawer_y = 408
    drawer_h = 166
    draw.rounded_rectangle(
        [px, drawer_y, px + pw, drawer_y + drawer_h],
        radius=8,
        fill=HEADER_BG,
        outline=BORDER,
        width=1,
    )
    draw.text(
        (px + 14, drawer_y + 10),
        f"SMTP HEADERS & LINK INSPECTOR  ({insp_left}/{inspect_budget} INSPECTIONS LEFT)",
        fill=MUTED,
        font=sans(10, bold=True),
    )

    if mail.index in inspected or reveal_truth:
        hy = drawer_y + 32
        rows = [
            ("Return-Path:", mail.return_path),
            ("Reply-To:", mail.reply_to),
            (
                "Auth-Results:",
                f"spf={mail.spf}; dkim={mail.dkim} header.d={mail.dkim_domain}",
            ),
            ("DMARC:", f"dmarc={mail.dmarc}"),
            ("Hover URL:", mail.link_href or "(none)"),
            ("Attachment:", mail.attachment or "(none)"),
        ]
        for label, val in rows:
            draw.text((px + 14, hy), label, fill=MUTED, font=_mono(10))
            val_color = INK
            if (
                reveal_truth
                and mail.is_phish
                and (
                    (label == "DMARC:" and mail.dmarc == "fail")
                    or (label == "Hover URL:" and mail.link_href != mail.link_label)
                    or (label == "Reply-To:" and mail.reply_to != mail.from_addr)
                    or (
                        label == "Attachment:"
                        and mail.attachment
                        and mail.attachment.endswith(".html")
                    )
                )
            ):
                val_color = RED
            draw.text(
                (px + 114, hy), _truncate(val, 60), fill=val_color, font=_mono(10)
            )
            hy += 21
    else:
        draw.text(
            (px + 14, drawer_y + 62),
            f"Headers hidden. Send  inspect {mail.index}  to inspect Return-Path, Reply-To,",
            fill=MUTED,
            font=_mono(11),
        )
        draw.text(
            (px + 14, drawer_y + 82),
            f"Authentication-Results, and true hover URL ({insp_left} inspections left).",
            fill=MUTED,
            font=_mono(11),
        )

    if status_note:
        draw.text(
            (px, HEIGHT - 28),
            _truncate(status_note, 84),
            fill=AMBER
            if any(w in status_note.lower() for w in ("invalid", "need", "exhausted"))
            else MUTED,
            font=_mono(11),
        )

    return img
