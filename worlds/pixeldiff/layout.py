"""Deterministic CSS layout and Pillow renderer for PixelDiff."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from worlds.fonts import sans

RULE_RE = re.compile(r"([^{};]+)\{([^}]*)\}")
SIMPLE_SEL_RE = re.compile(r"^[.#]?[a-zA-Z0-9_-]+$")
DECL_RE = re.compile(r"([a-zA-Z-]+)\s*:\s*([^;]+)")

VALID_PROPS = frozenset(
    {
        "display",
        "flex-direction",
        "justify-content",
        "align-items",
        "flex-wrap",
        "gap",
        "order",
        "position",
        "top",
        "left",
        "right",
        "bottom",
        "z-index",
        "width",
        "height",
        "padding",
        "margin-top",
        "margin-left",
        "margin-right",
        "margin-bottom",
        "background",
        "color",
        "border-color",
        "border-width",
        "border-radius",
        "font-size",
        "font-weight",
        "text-align",
        "overflow",
        "box-shadow",
    }
)


@dataclass
class Node:
    cls: str
    tag: str = "div"
    text: str = ""
    children: list[Node] = field(default_factory=list)


def parse_css(text: str) -> dict[str, dict[str, str]]:
    """Parse standard CSS rule blocks into {selector: {property: value}}."""
    cleaned = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    parsed: dict[str, dict[str, str]] = {}
    for selector_list, body in RULE_RE.findall(cleaned):
        selectors = [
            s.strip()
            for s in selector_list.split(",")
            if SIMPLE_SEL_RE.match(s.strip())
        ]
        if not selectors:
            continue
        decls: dict[str, str] = {}
        for prop, val in DECL_RE.findall(body):
            name = prop.strip().lower()
            value = re.sub(r"\s*!important\s*$", "", val.strip(), flags=re.IGNORECASE)
            if name in VALID_PROPS and value:
                decls[name] = value
        for sel in selectors:
            parsed.setdefault(sel, {}).update(decls)
    return parsed


def apply_patch(
    styles: dict[str, dict[str, str]], patch_text: str
) -> tuple[dict[str, dict[str, str]], int]:
    """Merge CSS declarations from `patch_text` into a copy of `styles`."""
    updated = copy.deepcopy(styles)
    patch = parse_css(patch_text)
    applied = 0
    for sel, decls in patch.items():
        if sel not in updated:
            continue
        for prop, val in decls.items():
            if updated[sel].get(prop) != val:
                updated[sel][prop] = val
                applied += 1
    return updated, applied


def format_css(styles: dict[str, dict[str, str]]) -> str:
    blocks = []
    for sel, decls in styles.items():
        lines = [f"  {k}: {v};" for k, v in decls.items()]
        blocks.append(f"{sel} {{\n" + "\n".join(lines) + "\n}")
    return "\n\n".join(blocks)


def format_html(node: Node, indent: int = 0) -> str:
    pad = "  " * indent
    cls_attr = f' class="{node.cls}"' if node.cls else ""
    if not node.children:
        return f"{pad}<{node.tag}{cls_attr}>{node.text}</{node.tag}>"
    inner = "\n".join(format_html(c, indent + 1) for c in node.children)
    if node.text:
        inner = f"{pad}  {node.text}\n{inner}"
    return f"{pad}<{node.tag}{cls_attr}>\n{inner}\n{pad}</{node.tag}>"


def _px(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    m = re.match(r"^\s*(-?\d+)", str(value))
    return int(m.group(1)) if m else default


def _padding(value: str | None) -> tuple[int, int, int, int]:
    """Return (top, right, bottom, left) padding in pixels."""
    if not value:
        return (0, 0, 0, 0)
    nums = [int(n) for n in re.findall(r"-?\d+", value)]
    if len(nums) == 1:
        return (nums[0], nums[0], nums[0], nums[0])
    if len(nums) == 2:
        return (nums[0], nums[1], nums[0], nums[1])
    if len(nums) == 3:
        return (nums[0], nums[1], nums[2], nums[1])
    if len(nums) >= 4:
        return (nums[0], nums[1], nums[2], nums[3])
    return (0, 0, 0, 0)


def _color(value: str | None) -> str | None:
    if not value or value == "none" or value == "transparent":
        return None
    if re.match(r"^#[0-9a-fA-F]{6}$", value):
        return value
    return None


@dataclass
class Box:
    node: Node
    style: dict[str, str]
    x: int
    y: int
    w: int
    h: int
    z: tuple[int, ...]
    clip: tuple[int, int, int, int] | None
    order_index: int


def _style_for(node: Node, styles: dict[str, dict[str, str]]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for cls in node.cls.split():
        merged.update(styles.get(f".{cls}", {}))
    return merged


def _measure(
    node: Node, styles: dict[str, dict[str, str]], max_w: int
) -> tuple[int, int]:
    st = _style_for(node, styles)
    pt, pr, pb, pl = _padding(st.get("padding"))
    explicit_w = _px(st.get("width"), 0)
    explicit_h = _px(st.get("height"), 0)
    if node.text and not node.children:
        fsize = max(8, min(48, _px(st.get("font-size"), 13)))
        bold = st.get("font-weight") == "bold"
        tw = int(sans(fsize, bold).getlength(node.text))
        w_fit = explicit_w if explicit_w > 0 else min(max_w, tw + pl + pr + 8)
        h_fit = explicit_h if explicit_h > 0 else (fsize + pt + pb + 6)
        return (w_fit, h_fit)

    w = explicit_w if explicit_w > 0 else max_w
    inner_w = max(1, w - pl - pr)
    flow = [
        c for c in node.children if _style_for(c, styles).get("position") != "absolute"
    ]
    if not flow:
        return (w, explicit_h if explicit_h > 0 else pt + pb + 24)

    gap = max(0, _px(st.get("gap"), 0))
    direction = st.get("flex-direction", "column")
    if st.get("display") == "flex" and direction in ("row", "row-reverse"):
        child_sizes = [_measure(c, styles, inner_w) for c in flow]
        total_w = sum(cw for cw, _ in child_sizes) + gap * max(0, len(flow) - 1)
        max_h = max(ch for _, ch in child_sizes)
        return (
            explicit_w if explicit_w > 0 else min(max_w, total_w + pl + pr),
            explicit_h if explicit_h > 0 else max_h + pt + pb,
        )

    if explicit_h > 0:
        return (w, explicit_h)

    child_sizes = [_measure(c, styles, inner_w) for c in flow]
    total_h = sum(ch for _, ch in child_sizes) + gap * max(0, len(flow) - 1)
    return (w, total_h + pt + pb)


def _intersect(
    a: tuple[int, int, int, int] | None, b: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    if a is None:
        return b
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _layout(
    node: Node,
    styles: dict[str, dict[str, str]],
    x: int,
    y: int,
    w: int,
    h: int,
    clip: tuple[int, int, int, int] | None,
    boxes: list[Box],
    parent_z: tuple[int, ...] = (),
) -> None:
    st = _style_for(node, styles)
    pos = st.get("position", "static")
    if pos == "relative":
        x += _px(st.get("left"), 0) - _px(st.get("right"), 0)
        y += _px(st.get("top"), 0) - _px(st.get("bottom"), 0)

    z = parent_z + (_px(st["z-index"], 0) if "z-index" in st else 0,)
    boxes.append(Box(node, st, x, y, w, h, z, clip, len(boxes)))

    child_clip = (
        _intersect(clip, (x, y, x + w, y + h))
        if st.get("overflow") == "hidden"
        else clip
    )
    pt, pr, pb, pl = _padding(st.get("padding"))
    inner_x, inner_y = x + pl, y + pt
    inner_w, inner_h = max(1, w - pl - pr), max(1, h - pt - pb)

    flow: list[tuple[int, int, Node]] = []
    absolutes: list[Node] = []
    for idx, child in enumerate(node.children):
        cst = _style_for(child, styles)
        if cst.get("position") == "absolute":
            absolutes.append(child)
        else:
            flow.append((_px(cst.get("order"), 0), idx, child))
    flow.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in flow]

    display = st.get("display", "block")
    direction = st.get("flex-direction", "column")
    reversed_axis = display == "flex" and direction in ("row-reverse", "column-reverse")
    if reversed_axis:
        ordered = list(reversed(ordered))
    justify = st.get("justify-content", "flex-start")
    if reversed_axis:
        if justify == "flex-start":
            justify = "flex-end"
        elif justify == "flex-end":
            justify = "flex-start"
    align = st.get("align-items", "stretch")
    gap = max(0, _px(st.get("gap"), 0))

    if display == "flex" and direction in ("row", "row-reverse") and ordered:
        measured = []
        for child in ordered:
            cst = _style_for(child, styles)
            cw, ch = _measure(child, styles, inner_w)
            if _px(cst.get("height"), 0) == 0 and align == "stretch":
                ch = inner_h
            measured.append((child, cst, cw, ch))

        if st.get("flex-wrap") == "wrap":
            cx, cy, row_h = inner_x, inner_y, 0
            for child, cst, cw, ch in measured:
                if cx > inner_x and cx + cw > inner_x + inner_w:
                    cx = inner_x
                    cy += row_h + gap
                    row_h = 0
                _layout(child, styles, cx, cy, cw, ch, child_clip, boxes, z)
                cx += cw + gap
                row_h = max(row_h, ch)
        else:
            total_w = sum(cw for _, _, cw, _ in measured) + gap * (len(measured) - 1)
            extra = inner_w - total_w
            cx = inner_x
            step_gap = float(gap)
            if justify == "center":
                cx += extra // 2
            elif justify == "flex-end":
                cx += extra
            elif justify == "space-between" and len(measured) > 1:
                step_gap = gap + max(0, extra) / (len(measured) - 1)
            cursor = float(cx)
            for child, cst, cw, ch in measured:
                cy = inner_y + _px(cst.get("margin-top"), 0)
                if align == "center":
                    cy = inner_y + (inner_h - ch) // 2
                elif align == "flex-end":
                    cy = inner_y + inner_h - ch
                _layout(child, styles, round(cursor), cy, cw, ch, child_clip, boxes, z)
                cursor += cw + step_gap
    elif ordered:
        measured = []
        for child in ordered:
            cst = _style_for(child, styles)
            cw, ch = _measure(child, styles, inner_w)
            if _px(cst.get("width"), 0) == 0 and align == "stretch":
                cw = inner_w
            measured.append((child, cst, cw, ch))
        total_h = sum(ch for _, _, _, ch in measured) + gap * (len(measured) - 1)
        extra = inner_h - total_h
        cy = inner_y
        step_gap = float(gap)
        if justify == "center":
            cy += extra // 2
        elif justify == "flex-end":
            cy += extra
        elif justify == "space-between" and len(measured) > 1:
            step_gap = gap + max(0, extra) / (len(measured) - 1)
        cursor = float(cy)
        for child, cst, cw, ch in measured:
            cx = inner_x + _px(cst.get("margin-left"), 0)
            if align == "center":
                cx = inner_x + (inner_w - cw) // 2
            elif align == "flex-end":
                cx = inner_x + inner_w - cw
            _layout(child, styles, cx, round(cursor), cw, ch, child_clip, boxes, z)
            cursor += ch + step_gap

    for child in absolutes:
        cst = _style_for(child, styles)
        cw, ch = _measure(child, styles, w)
        if "left" in cst:
            ax = x + _px(cst["left"], 0)
        elif "right" in cst:
            ax = x + w - cw - _px(cst["right"], 0)
        else:
            ax = inner_x
        if "top" in cst:
            ay = y + _px(cst["top"], 0)
        elif "bottom" in cst:
            ay = y + h - ch - _px(cst["bottom"], 0)
        else:
            ay = inner_y
        _layout(child, styles, ax, ay, cw, ch, child_clip, boxes, z)


def render_tree(
    root: Node, styles: dict[str, dict[str, str]], size: tuple[int, int]
) -> Image.Image:
    """Render a DOM tree + stylesheet to a crisp RGB image."""
    w, h = size
    canvas = Image.new("RGB", size, "#ffffff")
    boxes: list[Box] = []
    _layout(root, styles, 0, 0, w, h, None, boxes)
    boxes.sort(key=lambda b: (b.z, b.order_index))

    for box in boxes:
        layer = Image.new("RGBA", size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        st = box.style
        bg = _color(st.get("background"))
        border = _color(st.get("border-color"))
        bw = max(0, _px(st.get("border-width"), 1 if border else 0))
        radius = max(0, _px(st.get("border-radius"), 0))
        rect = (box.x, box.y, box.x + box.w - 1, box.y + box.h - 1)

        if st.get("box-shadow") and st["box-shadow"] != "none":
            srect = (box.x + 2, box.y + 4, box.x + box.w + 1, box.y + box.h + 3)
            d.rounded_rectangle(srect, radius=radius, fill=(15, 23, 42, 34))

        if bg or (border and bw > 0):
            d.rounded_rectangle(
                rect,
                radius=radius,
                fill=bg,
                outline=border if bw > 0 else None,
                width=bw,
            )

        if box.node.text:
            fsize = max(8, min(48, _px(st.get("font-size"), 13)))
            bold = st.get("font-weight") == "bold"
            font = sans(fsize, bold)
            fg = _color(st.get("color")) or "#111827"
            _, pr, _, pl = _padding(st.get("padding"))
            align = st.get("text-align", "left")
            if align == "center":
                tx, anchor = box.x + box.w // 2, "mm"
                ty = box.y + box.h // 2
            elif align == "right":
                tx, anchor = box.x + box.w - pr - 2, "rm"
                ty = box.y + box.h // 2
            else:
                tx, anchor = box.x + pl + 2, "lm"
                ty = box.y + box.h // 2
            d.text((tx, ty), box.node.text, font=font, fill=fg, anchor=anchor)

        if box.clip is not None:
            x0, y0, x1, y1 = box.clip
            mask = Image.new("L", size, 0)
            if x1 > x0 and y1 > y0:
                ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
            alpha = layer.getchannel("A")
            clipped_alpha = Image.composite(alpha, Image.new("L", size, 0), mask)
            layer.putalpha(clipped_alpha)

        canvas = Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")

    return canvas
