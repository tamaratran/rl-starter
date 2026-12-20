"""Realistic UI mockups and planted CSS layout bugs for PixelDiff."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from .layout import Node

PANEL_SIZE = (450, 420)

ACCENTS = (
    ("#2563eb", "#dbeafe", "#1d4ed8"),  # blue
    ("#059669", "#d1fae5", "#047857"),  # emerald
    ("#7c3aed", "#ede9fe", "#6d28d9"),  # violet
    ("#dc2626", "#fee2e2", "#b91c1c"),  # crimson
)


@dataclass
class Scene:
    name: str
    title: str
    root: Node
    target_styles: dict[str, dict[str, str]]
    bug_pool: list[
        tuple[str, str, str, str]
    ]  # (selector, prop, broken_val, target_val)


def pricing_scene(accent: tuple[str, str, str]) -> Scene:
    primary, soft, dark = accent
    root = Node(
        "page",
        "div",
        children=[
            Node(
                "navbar",
                "header",
                children=[
                    Node("brand", "span", "Acme Cloud"),
                    Node(
                        "nav-links",
                        "nav",
                        children=[
                            Node("nav-item", "span", "Docs"),
                            Node("nav-item", "span", "Pricing"),
                            Node("nav-cta", "button", "Sign in"),
                        ],
                    ),
                ],
            ),
            Node(
                "hero",
                "section",
                children=[
                    Node("hero-title", "h1", "Simple, transparent pricing"),
                    Node("hero-sub", "p", "Start free and scale when your team grows."),
                ],
            ),
            Node(
                "cards",
                "div",
                children=[
                    Node(
                        "card",
                        "div",
                        children=[
                            Node("tier", "div", "Starter"),
                            Node("price", "div", "$0"),
                            Node("meta", "div", "Up to 3 projects"),
                            Node("btn-muted", "button", "Get started"),
                        ],
                    ),
                    Node(
                        "card featured",
                        "div",
                        children=[
                            Node("badge", "span", "POPULAR"),
                            Node("tier", "div", "Pro"),
                            Node("price", "div", "$29"),
                            Node("meta", "div", "Unlimited projects"),
                            Node("btn-primary", "button", "Start trial"),
                        ],
                    ),
                    Node(
                        "card",
                        "div",
                        children=[
                            Node("tier", "div", "Team"),
                            Node("price", "div", "$79"),
                            Node("meta", "div", "SSO and audit logs"),
                            Node("btn-muted", "button", "Contact sales"),
                        ],
                    ),
                ],
            ),
        ],
    )
    styles = {
        ".page": {
            "display": "flex",
            "flex-direction": "column",
            "gap": "18px",
            "padding": "18px",
            "background": "#f8fafc",
            "width": "450px",
            "height": "420px",
        },
        ".navbar": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "padding": "10px 14px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "10px",
            "height": "46px",
        },
        ".brand": {
            "font-size": "14px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "22px",
        },
        ".nav-links": {
            "display": "flex",
            "flex-direction": "row",
            "align-items": "center",
            "gap": "12px",
            "height": "28px",
        },
        ".nav-item": {"font-size": "12px", "color": "#475569", "height": "20px"},
        ".nav-cta": {
            "background": primary,
            "color": "#ffffff",
            "font-size": "11px",
            "font-weight": "bold",
            "padding": "4px 10px",
            "border-radius": "6px",
            "text-align": "center",
            "height": "26px",
            "width": "64px",
        },
        ".hero": {
            "display": "flex",
            "flex-direction": "column",
            "align-items": "center",
            "gap": "4px",
            "height": "52px",
        },
        ".hero-title": {
            "font-size": "19px",
            "font-weight": "bold",
            "color": "#0f172a",
            "text-align": "center",
            "width": "380px",
            "height": "26px",
        },
        ".hero-sub": {
            "font-size": "12px",
            "color": "#64748b",
            "text-align": "center",
            "width": "360px",
            "height": "18px",
        },
        ".cards": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "stretch",
            "gap": "10px",
            "height": "238px",
        },
        ".card": {
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "space-between",
            "padding": "18px 12px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "10px",
            "width": "131px",
            "height": "220px",
            "position": "relative",
            "overflow": "visible",
            "box-shadow": "soft",
        },
        ".featured": {
            "border-color": primary,
            "border-width": "2px",
            "background": soft,
        },
        ".badge": {
            "position": "absolute",
            "top": "-11px",
            "left": "28px",
            "z-index": "10",
            "background": dark,
            "color": "#ffffff",
            "font-size": "10px",
            "font-weight": "bold",
            "text-align": "center",
            "border-radius": "9px",
            "width": "74px",
            "height": "20px",
        },
        ".tier": {
            "font-size": "13px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "20px",
        },
        ".price": {
            "font-size": "24px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "32px",
        },
        ".meta": {"font-size": "11px", "color": "#475569", "height": "20px"},
        ".btn-muted": {
            "background": "#e2e8f0",
            "color": "#0f172a",
            "font-size": "11px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "height": "30px",
        },
        ".btn-primary": {
            "background": primary,
            "color": "#ffffff",
            "font-size": "11px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "height": "30px",
        },
    }
    bugs = [
        (".navbar", "justify-content", "flex-start", "space-between"),
        (".navbar", "align-items", "flex-start", "center"),
        (".nav-links", "flex-direction", "row-reverse", "row"),
        (".hero-title", "text-align", "left", "center"),
        (".hero-sub", "text-align", "left", "center"),
        (".cards", "flex-direction", "row-reverse", "row"),
        (".cards", "justify-content", "flex-start", "space-between"),
        (".card", "overflow", "hidden", "visible"),
        (".card", "box-shadow", "none", "soft"),
        (".featured", "border-width", "0px", "2px"),
        (".badge", "top", "12px", "-11px"),
        (".badge", "border-radius", "0px", "9px"),
        (".price", "font-weight", "normal", "bold"),
        (".btn-primary", "border-radius", "0px", "6px"),
    ]
    return Scene("pricing", "Pricing Page", root, styles, bugs)


def modal_scene(accent: tuple[str, str, str]) -> Scene:
    primary, soft, _ = accent
    root = Node(
        "viewport",
        "div",
        children=[
            Node(
                "backdrop",
                "div",
                children=[
                    Node("bg-bar", "div", "Workspace / Production API"),
                    Node("bg-card", "div", "Active keys: 4  |  Region: us-east-1"),
                ],
            ),
            Node(
                "scrim",
                "div",
            ),
            Node(
                "modal",
                "div",
                children=[
                    Node(
                        "modal-head",
                        "div",
                        children=[
                            Node("modal-title", "h2", "Delete project?"),
                            Node("modal-close", "span", "X"),
                        ],
                    ),
                    Node(
                        "modal-warn", "div", "This removes 4 API keys and all webhooks."
                    ),
                    Node(
                        "modal-body", "p", "You cannot undo this action once confirmed."
                    ),
                    Node(
                        "modal-actions",
                        "div",
                        children=[
                            Node("btn-cancel", "button", "Cancel"),
                            Node("btn-danger", "button", "Delete"),
                        ],
                    ),
                ],
            ),
            Node("toast", "div", "Draft saved 2m ago"),
        ],
    )
    styles = {
        ".viewport": {
            "position": "relative",
            "background": "#f1f5f9",
            "width": "450px",
            "height": "420px",
            "padding": "18px",
        },
        ".backdrop": {
            "display": "flex",
            "flex-direction": "column",
            "gap": "12px",
            "z-index": "1",
        },
        ".bg-bar": {
            "background": "#ffffff",
            "border-color": "#cbd5e1",
            "border-width": "1px",
            "border-radius": "8px",
            "padding": "10px 14px",
            "font-size": "13px",
            "font-weight": "bold",
            "color": "#334155",
            "height": "42px",
        },
        ".bg-card": {
            "background": "#ffffff",
            "border-color": "#cbd5e1",
            "border-width": "1px",
            "border-radius": "8px",
            "padding": "14px",
            "font-size": "12px",
            "color": "#64748b",
            "height": "110px",
        },
        ".scrim": {
            "position": "absolute",
            "top": "0px",
            "left": "0px",
            "width": "450px",
            "height": "420px",
            "background": "#cbd5e1",
            "z-index": "10",
        },
        ".modal": {
            "position": "absolute",
            "top": "88px",
            "left": "55px",
            "width": "340px",
            "height": "224px",
            "z-index": "20",
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "space-between",
            "padding": "18px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "12px",
            "box-shadow": "soft",
        },
        ".modal-head": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "height": "28px",
        },
        ".modal-title": {
            "font-size": "16px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "24px",
        },
        ".modal-close": {
            "font-size": "12px",
            "font-weight": "bold",
            "color": "#64748b",
            "text-align": "center",
            "width": "24px",
            "height": "24px",
            "background": "#f1f5f9",
            "border-radius": "6px",
        },
        ".modal-warn": {
            "background": soft,
            "border-color": primary,
            "border-width": "1px",
            "border-radius": "8px",
            "padding": "8px 10px",
            "font-size": "12px",
            "color": "#0f172a",
            "height": "38px",
        },
        ".modal-body": {"font-size": "12px", "color": "#475569", "height": "24px"},
        ".modal-actions": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "flex-end",
            "align-items": "center",
            "gap": "10px",
            "height": "34px",
        },
        ".btn-cancel": {
            "order": "1",
            "background": "#e2e8f0",
            "color": "#0f172a",
            "font-size": "12px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "width": "82px",
            "height": "32px",
        },
        ".btn-danger": {
            "order": "2",
            "background": primary,
            "color": "#ffffff",
            "font-size": "12px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "width": "82px",
            "height": "32px",
        },
        ".toast": {
            "position": "absolute",
            "bottom": "16px",
            "right": "16px",
            "z-index": "30",
            "background": "#0f172a",
            "color": "#f8fafc",
            "font-size": "11px",
            "font-weight": "bold",
            "text-align": "center",
            "border-radius": "8px",
            "width": "148px",
            "height": "32px",
        },
    }
    bugs = [
        (".modal", "z-index", "5", "20"),
        (".modal", "top", "22px", "88px"),
        (".modal", "border-radius", "0px", "12px"),
        (".modal", "box-shadow", "none", "soft"),
        (".modal-head", "justify-content", "flex-start", "space-between"),
        (".modal-title", "font-weight", "normal", "bold"),
        (".modal-warn", "border-width", "0px", "1px"),
        (".modal-actions", "justify-content", "flex-start", "flex-end"),
        (".modal-actions", "flex-direction", "row-reverse", "row"),
        (".modal-actions", "gap", "0px", "10px"),
        (".btn-cancel", "order", "3", "1"),
        (".btn-danger", "border-radius", "0px", "6px"),
        (".toast", "z-index", "5", "30"),
        (".toast", "text-align", "left", "center"),
    ]
    return Scene("modal", "Confirmation Modal", root, styles, bugs)


def dashboard_scene(accent: tuple[str, str, str]) -> Scene:
    primary, soft, _ = accent
    root = Node(
        "shell",
        "div",
        children=[
            Node(
                "sidebar",
                "aside",
                children=[
                    Node("side-logo", "div", "Pulse"),
                    Node("side-active", "div", "Overview"),
                    Node("side-link", "div", "Billing"),
                    Node("side-link", "div", "Alerts"),
                ],
            ),
            Node(
                "main",
                "main",
                children=[
                    Node(
                        "topbar",
                        "div",
                        children=[
                            Node("top-title", "h1", "Overview"),
                            Node("top-pill", "span", "Live"),
                        ],
                    ),
                    Node(
                        "kpis",
                        "div",
                        children=[
                            Node(
                                "kpi",
                                "div",
                                children=[
                                    Node("kpi-label", "div", "MRR"),
                                    Node("kpi-val", "div", "$48.2k"),
                                ],
                            ),
                            Node(
                                "kpi",
                                "div",
                                children=[
                                    Node("kpi-label", "div", "Users"),
                                    Node("kpi-val", "div", "1,840"),
                                ],
                            ),
                            Node(
                                "kpi",
                                "div",
                                children=[
                                    Node("kpi-label", "div", "Churn"),
                                    Node("kpi-val", "div", "1.4%"),
                                ],
                            ),
                        ],
                    ),
                    Node(
                        "chart-card",
                        "div",
                        children=[
                            Node("chart-title", "div", "Weekly signups"),
                            Node(
                                "bars",
                                "div",
                                children=[
                                    Node("bar b1", "div"),
                                    Node("bar b2", "div"),
                                    Node("bar b3", "div"),
                                    Node("bar b4", "div"),
                                    Node("bar b5", "div"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )
    styles = {
        ".shell": {
            "display": "flex",
            "flex-direction": "row",
            "gap": "14px",
            "padding": "16px",
            "background": "#f8fafc",
            "width": "450px",
            "height": "420px",
        },
        ".sidebar": {
            "order": "1",
            "display": "flex",
            "flex-direction": "column",
            "gap": "8px",
            "padding": "14px 10px",
            "background": "#0f172a",
            "border-radius": "10px",
            "width": "108px",
            "height": "388px",
        },
        ".side-logo": {
            "font-size": "15px",
            "font-weight": "bold",
            "color": "#ffffff",
            "height": "28px",
        },
        ".side-active": {
            "background": primary,
            "color": "#ffffff",
            "font-size": "12px",
            "font-weight": "bold",
            "padding": "6px 8px",
            "border-radius": "6px",
            "height": "28px",
        },
        ".side-link": {
            "color": "#94a3b8",
            "font-size": "12px",
            "padding": "6px 8px",
            "height": "28px",
        },
        ".main": {
            "order": "2",
            "display": "flex",
            "flex-direction": "column",
            "gap": "14px",
            "width": "296px",
            "height": "388px",
        },
        ".topbar": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "height": "34px",
        },
        ".top-title": {
            "font-size": "18px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "26px",
        },
        ".top-pill": {
            "background": soft,
            "color": primary,
            "font-size": "11px",
            "font-weight": "bold",
            "text-align": "center",
            "border-radius": "10px",
            "width": "52px",
            "height": "22px",
        },
        ".kpis": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "gap": "8px",
            "height": "78px",
        },
        ".kpi": {
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "space-between",
            "padding": "10px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "8px",
            "width": "93px",
            "height": "78px",
        },
        ".kpi-label": {"font-size": "11px", "color": "#64748b", "height": "16px"},
        ".kpi-val": {
            "font-size": "16px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "24px",
        },
        ".chart-card": {
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "space-between",
            "padding": "14px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "10px",
            "height": "248px",
        },
        ".chart-title": {
            "font-size": "13px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "20px",
        },
        ".bars": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "flex-end",
            "gap": "10px",
            "height": "176px",
            "padding": "8px 6px",
        },
        ".bar": {"background": primary, "border-radius": "6px", "width": "40px"},
        ".b1": {"height": "68px"},
        ".b2": {"height": "112px"},
        ".b3": {"height": "88px"},
        ".b4": {"height": "148px"},
        ".b5": {"height": "130px"},
    }
    bugs = [
        (".sidebar", "order", "3", "1"),
        (".sidebar", "border-radius", "0px", "10px"),
        (".shell", "gap", "0px", "14px"),
        (".topbar", "justify-content", "flex-start", "space-between"),
        (".topbar", "flex-direction", "row-reverse", "row"),
        (".top-pill", "text-align", "left", "center"),
        (".kpis", "flex-direction", "row-reverse", "row"),
        (".kpis", "justify-content", "flex-start", "space-between"),
        (".kpi-val", "font-weight", "normal", "bold"),
        (".bars", "align-items", "flex-start", "flex-end"),
        (".bars", "justify-content", "flex-start", "space-between"),
        (".bars", "flex-direction", "row-reverse", "row"),
        (".bar", "border-radius", "0px", "6px"),
        (".chart-card", "border-radius", "0px", "10px"),
    ]
    return Scene("dashboard", "Analytics Dashboard", root, styles, bugs)


def checkout_scene(accent: tuple[str, str, str]) -> Scene:
    primary, soft, _ = accent
    root = Node(
        "sheet",
        "div",
        children=[
            Node(
                "box",
                "div",
                children=[
                    Node(
                        "head-row",
                        "div",
                        children=[
                            Node("title", "h1", "Order summary"),
                            Node("step", "span", "Step 2 of 2"),
                        ],
                    ),
                    Node(
                        "item-row",
                        "div",
                        children=[
                            Node("item-name", "span", "Pro Plan (Annual)"),
                            Node("item-price", "span", "$290.00"),
                        ],
                    ),
                    Node(
                        "item-row",
                        "div",
                        children=[
                            Node("item-name", "span", "Extra seats x2"),
                            Node("item-price", "span", "$48.00"),
                        ],
                    ),
                    Node(
                        "promo-row",
                        "div",
                        children=[
                            Node("promo-input", "div", "SPRING20"),
                            Node("promo-btn", "button", "Apply"),
                        ],
                    ),
                    Node(
                        "total-row",
                        "div",
                        children=[
                            Node("total-label", "span", "Total due today"),
                            Node("total-val", "span", "$338.00"),
                        ],
                    ),
                    Node("pay-btn", "button", "Pay $338.00"),
                ],
            )
        ],
    )
    styles = {
        ".sheet": {
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "center",
            "align-items": "center",
            "background": "#f1f5f9",
            "width": "450px",
            "height": "420px",
        },
        ".box": {
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "space-between",
            "gap": "14px",
            "padding": "22px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "14px",
            "width": "356px",
            "height": "336px",
            "box-shadow": "soft",
        },
        ".head-row": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "height": "30px",
        },
        ".title": {
            "font-size": "17px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "24px",
        },
        ".step": {
            "background": soft,
            "color": primary,
            "font-size": "11px",
            "font-weight": "bold",
            "text-align": "center",
            "border-radius": "10px",
            "width": "78px",
            "height": "22px",
        },
        ".item-row": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "padding": "8px 10px",
            "background": "#f8fafc",
            "border-radius": "8px",
            "height": "36px",
        },
        ".item-name": {"font-size": "12px", "color": "#334155", "height": "18px"},
        ".item-price": {
            "font-size": "12px",
            "font-weight": "bold",
            "color": "#0f172a",
            "text-align": "right",
            "width": "70px",
            "height": "18px",
        },
        ".promo-row": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "gap": "8px",
            "height": "34px",
        },
        ".promo-input": {
            "background": "#ffffff",
            "border-color": "#cbd5e1",
            "border-width": "1px",
            "border-radius": "6px",
            "padding": "6px 10px",
            "font-size": "12px",
            "color": "#0f172a",
            "width": "228px",
            "height": "32px",
        },
        ".promo-btn": {
            "background": "#0f172a",
            "color": "#ffffff",
            "font-size": "12px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "width": "74px",
            "height": "32px",
        },
        ".total-row": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "height": "28px",
        },
        ".total-label": {
            "font-size": "13px",
            "font-weight": "bold",
            "color": "#0f172a",
            "height": "20px",
        },
        ".total-val": {
            "font-size": "16px",
            "font-weight": "bold",
            "color": primary,
            "text-align": "right",
            "width": "84px",
            "height": "22px",
        },
        ".pay-btn": {
            "background": primary,
            "color": "#ffffff",
            "font-size": "13px",
            "font-weight": "bold",
            "border-radius": "8px",
            "text-align": "center",
            "height": "38px",
        },
    }
    bugs = [
        (".sheet", "align-items", "flex-start", "center"),
        (".box", "border-radius", "0px", "14px"),
        (".box", "box-shadow", "none", "soft"),
        (".head-row", "justify-content", "flex-start", "space-between"),
        (".head-row", "flex-direction", "row-reverse", "row"),
        (".item-row", "justify-content", "flex-start", "space-between"),
        (".promo-row", "flex-direction", "row-reverse", "row"),
        (".promo-row", "justify-content", "flex-start", "space-between"),
        (".promo-btn", "text-align", "left", "center"),
        (".total-row", "justify-content", "flex-start", "space-between"),
        (".total-val", "text-align", "left", "right"),
        (".total-val", "font-weight", "normal", "bold"),
        (".pay-btn", "text-align", "left", "center"),
        (".pay-btn", "border-radius", "0px", "8px"),
    ]
    return Scene("checkout", "Checkout Summary", root, styles, bugs)


def settings_scene(accent: tuple[str, str, str]) -> Scene:
    primary, soft, dark = accent
    root = Node(
        "ws-page",
        "div",
        children=[
            Node(
                "ws-top",
                "header",
                children=[
                    Node("ws-brand", "span", "Vanguard Cloud / Settings"),
                    Node("ws-env", "span", "Production"),
                ],
            ),
            Node(
                "ws-tabs",
                "nav",
                children=[
                    Node("ws-tab", "span", "General"),
                    Node("ws-tab", "span", "Members"),
                    Node("ws-tab ws-tab-on", "span", "API Keys"),
                    Node("ws-tab", "span", "Webhooks"),
                ],
            ),
            Node(
                "ws-banner",
                "div",
                children=[
                    Node(
                        "ws-banner-txt", "span", "Rotate production keys every 90 days."
                    ),
                    Node("ws-banner-btn", "button", "New key"),
                ],
            ),
            Node(
                "ws-list",
                "section",
                children=[
                    Node(
                        "ws-row",
                        "div",
                        children=[
                            Node("ws-key-name", "span", "prod-ingest-01"),
                            Node("ws-pill ws-active", "span", "Active"),
                            Node("ws-act", "button", "Rotate"),
                        ],
                    ),
                    Node(
                        "ws-row",
                        "div",
                        children=[
                            Node("ws-key-name", "span", "ci-deploy-bot"),
                            Node("ws-pill ws-revoked", "span", "Revoked"),
                            Node("ws-act", "button", "Delete"),
                        ],
                    ),
                ],
            ),
            Node(
                "ws-danger",
                "section",
                children=[
                    Node("ws-danger-txt", "span", "Revoke all active workspace tokens"),
                    Node("ws-danger-btn", "button", "Revoke all"),
                ],
            ),
        ],
    )
    styles = {
        ".ws-page": {
            "background": "#f8fafc",
            "padding": "16px",
            "display": "flex",
            "flex-direction": "column",
            "gap": "12px",
            "width": "450px",
            "height": "420px",
        },
        ".ws-top": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "background": "#0f172a",
            "border-radius": "8px",
            "padding": "0px 14px",
            "height": "42px",
        },
        ".ws-brand": {
            "font-size": "13px",
            "font-weight": "bold",
            "color": "#f8fafc",
            "height": "20px",
        },
        ".ws-env": {
            "background": soft,
            "color": dark,
            "font-size": "10px",
            "font-weight": "bold",
            "border-radius": "10px",
            "text-align": "center",
            "width": "76px",
            "height": "22px",
        },
        ".ws-tabs": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "flex-start",
            "align-items": "center",
            "gap": "8px",
            "height": "32px",
        },
        ".ws-tab": {
            "background": "#ffffff",
            "color": "#475569",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "6px",
            "font-size": "11px",
            "text-align": "center",
            "width": "82px",
            "height": "28px",
        },
        ".ws-tab-on": {
            "background": primary,
            "color": "#ffffff",
            "border-color": primary,
            "font-weight": "bold",
        },
        ".ws-banner": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "background": soft,
            "border-color": primary,
            "border-width": "1px",
            "border-radius": "8px",
            "padding": "0px 12px",
            "height": "46px",
        },
        ".ws-banner-txt": {
            "font-size": "11px",
            "color": "#0f172a",
            "height": "18px",
        },
        ".ws-banner-btn": {
            "background": primary,
            "color": "#ffffff",
            "font-size": "11px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "width": "72px",
            "height": "26px",
        },
        ".ws-list": {
            "display": "flex",
            "flex-direction": "column",
            "gap": "10px",
            "background": "#ffffff",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "10px",
            "padding": "12px",
            "height": "132px",
        },
        ".ws-row": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "background": "#f8fafc",
            "border-color": "#e2e8f0",
            "border-width": "1px",
            "border-radius": "8px",
            "padding": "0px 12px",
            "height": "48px",
        },
        ".ws-key-name": {
            "font-size": "12px",
            "font-weight": "bold",
            "color": "#0f172a",
            "width": "138px",
            "height": "20px",
        },
        ".ws-pill": {
            "font-size": "10px",
            "font-weight": "bold",
            "border-radius": "10px",
            "text-align": "center",
            "width": "68px",
            "height": "22px",
        },
        ".ws-active": {
            "background": "#dcfce7",
            "color": "#166534",
        },
        ".ws-revoked": {
            "background": "#fee2e2",
            "color": "#991b1b",
        },
        ".ws-act": {
            "background": "#ffffff",
            "color": "#0f172a",
            "border-color": "#cbd5e1",
            "border-width": "1px",
            "border-radius": "6px",
            "font-size": "11px",
            "text-align": "center",
            "width": "64px",
            "height": "26px",
        },
        ".ws-danger": {
            "display": "flex",
            "flex-direction": "row",
            "justify-content": "space-between",
            "align-items": "center",
            "background": "#fef2f2",
            "border-color": "#fecaca",
            "border-width": "1px",
            "border-radius": "8px",
            "padding": "0px 12px",
            "height": "50px",
        },
        ".ws-danger-txt": {
            "font-size": "11px",
            "font-weight": "bold",
            "color": "#991b1b",
            "height": "18px",
        },
        ".ws-danger-btn": {
            "background": "#dc2626",
            "color": "#ffffff",
            "font-size": "11px",
            "font-weight": "bold",
            "border-radius": "6px",
            "text-align": "center",
            "width": "82px",
            "height": "28px",
        },
    }
    bugs = [
        (".ws-top", "justify-content", "flex-start", "space-between"),
        (".ws-top", "flex-direction", "row-reverse", "row"),
        (".ws-env", "text-align", "left", "center"),
        (".ws-tabs", "flex-direction", "row-reverse", "row"),
        (".ws-tabs", "gap", "0px", "8px"),
        (".ws-tab-on", "font-weight", "normal", "bold"),
        (".ws-banner", "justify-content", "flex-start", "space-between"),
        (".ws-banner", "border-width", "0px", "1px"),
        (".ws-list", "gap", "0px", "10px"),
        (".ws-row", "justify-content", "flex-start", "space-between"),
        (".ws-row", "flex-direction", "row-reverse", "row"),
        (".ws-pill", "border-radius", "0px", "10px"),
        (".ws-danger", "justify-content", "flex-start", "space-between"),
        (".ws-danger-btn", "text-align", "left", "center"),
    ]
    return Scene("settings", "Workspace API Keys", root, styles, bugs)


BUILDERS = (
    pricing_scene,
    modal_scene,
    dashboard_scene,
    checkout_scene,
    settings_scene,
)


def sample_scene(
    rng, num_bugs: int = 6
) -> tuple[Scene, dict[str, dict[str, str]], list[tuple[str, str, str, str]]]:
    """Pick a scene, color theme, and `num_bugs` planted CSS bugs."""
    builder = BUILDERS[int(rng.integers(len(BUILDERS)))]
    accent = ACCENTS[int(rng.integers(len(ACCENTS)))]
    scene = builder(accent)
    chosen_idx = rng.choice(
        len(scene.bug_pool), size=min(num_bugs, len(scene.bug_pool)), replace=False
    )
    planted = [scene.bug_pool[int(i)] for i in chosen_idx]
    broken = copy.deepcopy(scene.target_styles)
    for sel, prop, broken_val, _ in planted:
        broken[sel][prop] = broken_val
    return scene, broken, planted
