"""Spectator views derived from the environment being replayed."""

from PIL import Image, ImageDraw, ImageOps

from worlds.concert.scene import COLS, ROWS
from worlds.pocket_cube.geometry import FACES
from worlds.pocket_cube.scene import NET, sticker

from .tabletop import Camera, surface
from .views import AMBER, FRAME, INK, font, split_at


def panels():
    w, h = FRAME
    cut = split_at(w)
    return [surface((n, h)).copy() for n in (cut, w - cut - 2)]


def join(left, right):
    frame = Image.new("RGB", FRAME, "#101112")
    frame.paste(left)
    frame.paste(right, (left.width + 2, 0))
    return frame


def center(image, text, x, y, size=20, color=INK):
    ImageDraw.Draw(image).text((x, y), text, anchor="mm", font=font(size), fill=color)


def concert(env):
    views = panels()
    for angled, view in enumerate(views):
        c = Camera(
            view,
            angled=angled,
            scale=min((view.width - 30) / (12 if angled else COLS), 38),
            origin=(view.width * 0.51, view.height * 0.55),
        )
        c.slab(0, 0, 0, COLS, ROWS, 0.08, "#393a3d")
        for x in range(COLS + 1):
            c.line([(x - COLS / 2, -5, 0.08), (x - COLS / 2, 5, 0.08)], "#4a4b4b")
        for y in range(ROWS + 1):
            c.line([(-4.5, y - 5, 0.08), (4.5, y - 5, 0.08)], "#4a4b4b")
        c.slab(0, -5.25, 0.08, 7, 0.40, 0.28, "#857296")
        center(view, "STAGE", *c.xy(0, -5.68, 0.4), 16)
        people = [(p, "#afa1bc") for p in env.crowd] + [
            (env.friend, "#ffc95d"),
            (env.player, "#53e7cf"),
        ]
        for (col, row), color in sorted(people, key=lambda p: c.xy(*p[0])[1]):
            x, y = col - 4, row - 4.5
            c.disc(x, y, 0.08, 0.31, 0.43, color)
            c.disc(x, y, 0.51, 0.19, 0.17, color)
    return join(*views)


def marble(obs):
    position, speed, target, still = obs
    views = panels()
    for angled, view in enumerate(views):
        c = Camera(
            view,
            angled=angled,
            scale=51 if angled else 48,
            origin=(view.width * 0.5, view.height * 0.52),
        )
        c.slab(0, 0, 0, 1.15, 8, 0.14, "#646668")
        c.slab(0, 0, 0.14, 0.93, 7.92, 0.03, "#424548")
        c.slab(0, -target * 4, 0.17, 0.94, 0.40, 0.006, "#618977")
        c.disc(0, -position * 4, 0.18, 0.28, 0.13, "#ffc087")
        c.disc(-0.05, -position * 4 - 0.05, 0.31, 0.14, 0.02, "#ffe1b9")
    center(
        views[1],
        f"Velocity {speed:+.2f}   ·   Settled {int(still)}/5",
        views[1].width / 2,
        443,
    )
    return join(*views)


def shop(obs):
    left, right = panels()
    n = len(obs["prices"])
    for panel, indices in ((left, range(min(3, n))), (right, range(3, n))):
        d = ImageDraw.Draw(panel)
        rows = list(indices)
        for idx_pos, i in enumerate(rows):
            y = 104 + idx_pos * 124
            in_stock = bool(obs["in_stock"][i]) if "in_stock" in obs else True
            open_box = bool(obs["open_box"][i]) if "open_box" in obs else False
            coupon = int(obs["coupons"][i]) if "coupons" in obs else 0
            ship = int(obs["shipping"][i]) if "shipping" in obs else 0
            selected = obs["selected"] == i
            border = AMBER if selected else ("#6c7370" if in_stock else "#5a3d3d")
            d.rounded_rectangle(
                (26, y - 46, panel.width - 26, y + 54),
                12,
                fill="#292c2e" if in_stock else "#2b2324",
                outline=border,
                width=3 if selected else 1,
            )
            center(panel, f"Offer {i + 1}", 95, y - 28, 19)
            center(panel, f"${obs['prices'][i]}", 95, y + 4, 28)
            if coupon:
                center(panel, f"-{coupon}% coupon", 95, y + 34, 15, "#e6b86a")
            ship_text = f"+${ship} shipping" if ship else "Free shipping"
            cond_text = "Open-box" if open_box else "New"
            center(
                panel,
                f"{cond_text}  ·  {ship_text}",
                265,
                y - 24,
                17,
                "#e2a76f" if open_box else "#d4c8b7",
            )
            stock_text = (
                f"{obs['days'][i]} days · In stock" if in_stock else "OUT OF STOCK"
            )
            center(
                panel,
                stock_text,
                265,
                y + 6,
                17,
                "#a9c7b5" if in_stock else "#e27d72",
            )
            states = [
                label
                for field, label in (
                    ("selected", "Selected"),
                    ("quote", "Quoted"),
                    ("order", "Ordered"),
                )
                if obs[field] == i
            ]
            if states:
                center(panel, "  ·  ".join(states), 265, y + 34, 16, AMBER)
    return join(left, right)


def grocery(env):
    floor, signs = panels()
    center(
        floor, f"{env.items} items   ·   {env.payment.title()}", floor.width / 2, 98, 23
    )
    for i, lane in enumerate(env.lanes, 1):
        y = 107 + i * 62
        active = env.joined == i
        d = ImageDraw.Draw(floor)
        # Counter, scan belt and queue guides. The orange basket follows the join.
        d.rounded_rectangle(
            (33, y - 23, 160, y + 23), 7, fill="#565d5b", outline="#7d8782"
        )
        d.rounded_rectangle((80, y - 17, 154, y + 17), 4, fill="#343a3a")
        for xx in (91, 114, 137):
            d.line((xx, y - 14, xx, y + 14), fill="#606866", width=2)
        center(floor, str(i), 56, y, 23)
        for xx in range(177, 327, 22):
            d.line((xx, y, xx + 10, y), fill="#615f5b", width=2)
        if active:
            d.arc((182, y - 16, 198, y + 1), 180, 360, fill=AMBER, width=3)
            d.polygon(
                [(177, y - 3), (204, y - 3), (201, y + 12), (180, y + 12)], fill=AMBER
            )
        if not lane.open:
            status = "Closed"
        elif env.joined is None:
            status = f"{len(lane.queue)} in line"
        else:
            mins, secs = divmod(int(lane.wait), 60)
            status = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
        center(floor, status, 350, y, 18)
        ds = ImageDraw.Draw(signs)
        ds.text((24, y - 20), f"{i}   {lane.name}", font=font(22, True), fill=INK)
        rule = f"Limit {lane.item_limit}" if lane.item_limit else "Any basket"
        terms = rule + "   ·   " + ("Card only" if lane.card_only else "Cash or card")
        ds.text((60, y + 7), terms, font=font(17), fill="#c9c9c5")
    center(signs, "Lane signs", signs.width / 2, 98, 23)
    return join(floor, signs)


def cube(env, obs):
    net, solid = panels()
    for face, (col, row) in enumerate(NET):
        x, y = 16 + col * 96, 130 + row * 98
        for i in range(4):
            tile = sticker(env.stickers[face * 4 + i]).resize(
                (40, 40), Image.Resampling.LANCZOS
            )
            net.paste(tile, (x + i % 2 * 40, y + i // 2 * 40))
        center(net, list(FACES)[face], x + 40, y - 14, 15)
    # Enlarge the folded view at its original projection and sticker orientation.
    source = Image.fromarray(obs).crop((300, 2, 406, 107))
    enlarged = source.resize((318, 315), Image.Resampling.NEAREST)
    # Isolate the three faces from the net's background.
    mask = Image.new("L", source.size)
    ImageDraw.Draw(mask).polygon(
        [(53, 3), (104, 27), (104, 78), (53, 103), (2, 78), (2, 27)], fill=255
    )
    solid.paste(
        enlarged,
        ((solid.width - enlarged.width) // 2, 106),
        mask.resize(enlarged.size, Image.Resampling.NEAREST),
    )
    return join(net, solid)


def dockyard(obs):
    pic = Image.fromarray(obs)
    left, right = panels()
    # Turn the yard plan upright to keep its entire 58 m approach in view.
    plan = ImageOps.contain(pic.transpose(Image.Transpose.ROTATE_90), left.size)
    left.paste(plan, ((left.width - plan.width) // 2, (left.height - plan.height) // 2))
    detail = ImageOps.fit(
        pic.crop((490, 57, 1044, 515)), right.size, centering=(1.0, 0.5)
    )
    right.paste(detail)
    return join(left, right)
