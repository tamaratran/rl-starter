"""Reference checkout policy that estimates lane eligibility and waits from the RGB scene."""

import numpy as np

from . import LANES, WIDTH, selection

LANE_W = 180
GAP = 9
LEFT_MARGIN = (WIDTH - (LANES * LANE_W + (LANES - 1) * GAP)) // 2


def _estimate_lane_queue(frame: np.ndarray, x0: int) -> tuple[int, int]:
    """Count visible shoppers and estimated item load in one lane from RGB pixels."""
    shoppers = 0
    total_items = 0
    floor = np.array([236, 231, 219])
    cart_empty = np.array([214, 219, 224])
    basket_empty = np.array([201, 74, 68])

    for idx in range(4):
        sy = 194 + idx * 51
        # Shopper torso center is at (x0 + 16 + 22, sy + 22).
        torso = frame[sy + 22, x0 + 38].astype(int)
        if np.abs(torso - floor).sum() < 30:
            break
        shoppers += 1

        # Cart border is at x0 + 16 + 136 = x0 + 152 (past the basket right edge).
        cart_edge = frame[sy + 22, x0 + 152].astype(int)
        is_cart = np.abs(cart_edge - floor).sum() > 40
        if is_cart:
            cx0, cy0, cx1, cy1 = x0 + 58, sy + 4, x0 + 152, sy + 40
            cols, rows = 7, 3
            cell_w = (cx1 - cx0 - 8) // cols
            cell_h = (cy1 - cy0 - 6) // rows
            filled = 0
            for k in range(cols * rows):
                r, c = divmod(k, cols)
                px = cx0 + 4 + c * cell_w + (cell_w - 2) // 2
                py = cy0 + 3 + r * cell_h + (cell_h - 2) // 2
                pix = frame[py, px].astype(int)
                if np.abs(pix - cart_empty).sum() > 25:
                    filled += 1
            total_items += round(filled * 26 / (cols * rows))
        else:
            bx0, by0 = x0 + 62, sy + 12
            filled = 0
            for k in range(8):
                r, c = divmod(k, 4)
                px = bx0 + 5 + c * 11 + 4
                py = by0 + 4 + r * 9 + 3
                pix = frame[py, px].astype(int)
                if np.abs(pix - basket_empty).sum() > 35:
                    filled += 1
            total_items += filled
    return shoppers, total_items


def read_signs(frame):
    """Read basket size, payment method, and visual lane wait estimates from RGB pixels."""
    # Basket icon in header: red handheld basket => 8 items, white wire cart => 12 items.
    basket_patch = frame[22:34, 476:494]
    is_red_basket = bool(
        np.mean((basket_patch[:, :, 0] > 180) & (basket_patch[:, :, 1] < 100)) > 0.2
    )
    items = 8 if is_red_basket else 12

    # Payment pill background at (730, 14): blue => card, green => cash.
    pay_rgb = frame[14, 730].astype(int)
    card = bool(pay_rgb[2] > pay_rgb[1])

    lanes = []
    for number in range(1, LANES + 1):
        x0 = LEFT_MARGIN + (number - 1) * (LANE_W + GAP)
        lamp = frame[70, x0 + 14].astype(int)
        is_open = bool(lamp[0] > 180)
        if not is_open:
            lanes.append((None, False, False))
            continue

        strip = frame[70, x0 + 50].astype(int)
        limited = bool(strip[0] > 160 and strip[1] > 90 and strip[2] < 60)
        card_only = bool(strip[2] > 120 and strip[0] < 80)

        bagger_px = frame[148, x0 + 148].astype(int)
        has_bagger = bool(bagger_px[1] > bagger_px[0] + 20)

        assist_px = frame[156, x0 + 64].astype(int)
        assist_light = bool(
            assist_px[0] > 210 and assist_px[1] > 140 and assist_px[2] < 70
        )

        shoppers, est_items = _estimate_lane_queue(frame, x0)
        sec_per_item = 7 if card_only else (3 if has_bagger else 5)
        overhead = 50 if card_only else 30
        est_wait = (
            shoppers * overhead + est_items * sec_per_item + (90 if assist_light else 0)
        )
        lanes.append((int(est_wait), limited, card_only))
    return items, card, lanes


def grocery_policy(frame):
    items, card, lanes = read_signs(frame)
    eligible = {
        number: wait
        for number, (wait, limited, card_only) in enumerate(lanes, 1)
        if wait is not None and (not limited or items <= 10) and (not card_only or card)
    }
    return selection(list(eligible), min(eligible, key=eligible.get))
