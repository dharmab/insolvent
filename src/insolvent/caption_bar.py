"""Detect and remove a Snapchat-style caption bar.

The caption bar is a semi-transparent black band across the full image width, with
white caption text on it. The band multiplies the pixels behind it by a constant, so
the original pixels are recovered by dividing by that constant. Only the caption text
and the band's anti-aliased edges are inpainted.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from insolvent import inpaint


@dataclass(frozen=True)
class Thresholds:
    # Rows spanned when measuring an edge step. A longer span finds edges blurred
    # over more rows.
    edge_span: int
    # Minimum change in log luminance across a bar edge. A black band at 30% opacity
    # gives about -0.36.
    min_edge_step: float
    # Fraction of measured columns that must change in the same direction by at
    # least half the median step.
    min_edge_consistency: float
    # The top and bottom edge steps must cancel to within this tolerance.
    max_step_mismatch: float
    # Columns whose brighter side is below this luminance are excluded from the edge
    # measurements. Dark pixels show a small or noisy step at a bar edge.
    min_visible_luminance: float
    # Fraction of columns that must be bright enough to measure an edge.
    min_visible_fraction: float


# Detection stages, tried in order until one finds a bar. Later stages measure edges
# over more rows and only on brighter columns, and accept weaker, less consistent
# edges. They find bars with blurred edges or over dark image content, at the cost of
# more false detections.
STAGES = (
    Thresholds(3, 0.15, 0.7, 0.15, 24, 0.2),
    Thresholds(3, 0.12, 0.5, 0.2, 48, 0.1),
    Thresholds(10, 0.12, 0.5, 0.2, 48, 0.1),
    Thresholds(10, 0.1, 0.35, 0.25, 80, 0.05),
)

MIN_BAR_HEIGHT_FRACTION = 0.02
MAX_BAR_HEIGHT_FRACTION = 0.25
# An edge transition includes neighboring rows whose step is at least this fraction
# of the edge's largest one-row step.
TRANSITION_FRACTION = 0.1
# Maximum width of an edge transition, as a fraction of the bar height.
MAX_TRANSITION_FRACTION = 0.25
# Rows measured on each side of an edge when estimating the gain.
GAIN_ROWS = 3
# Darkened pixels brighter than this many levels above the maximum possible
# darkened value are caption text or emoji.
TEXT_MARGIN = 12


@dataclass
class CaptionBar:
    top_edge: tuple[int, int]  # rows of the top edge transition, end exclusive
    bottom_edge: tuple[int, int]  # rows of the bottom edge transition, end exclusive
    gain: float  # multiplier that undoes the darkening


def _log_luminance(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return luminance, np.log(luminance + 8)


def _visible_median_steps(
    luminance: np.ndarray, log_lum: np.ndarray, span: int, thresholds: Thresholds
):
    """Return the log-luminance steps over `span` rows, the mask of columns bright
    enough to measure, and the per-row median step over those columns.

    Near-black pixels cannot get darker, so they show no edge. Rows with too few
    measurable columns get a median of 0.
    """
    steps = log_lum[span:] - log_lum[:-span]
    brighter_side = np.maximum(luminance[span:], luminance[:-span])
    is_visible = brighter_side >= thresholds.min_visible_luminance
    visible_count = is_visible.sum(axis=1)
    min_visible = thresholds.min_visible_fraction * luminance.shape[1]
    has_enough_visible = visible_count >= min_visible

    visible_steps = np.where(is_visible, steps, np.nan)
    median = np.zeros(len(steps), np.float32)
    median[has_enough_visible] = np.nanmedian(visible_steps[has_enough_visible], axis=1)
    return steps, is_visible, median, has_enough_visible


def _edge_profile(luminance, log_lum, thresholds: Thresholds):
    """Return the per-row median log-luminance step and the fraction of measured
    columns that change in the same direction by at least half of it."""
    steps, is_visible, median, has_enough_visible = _visible_median_steps(
        luminance, log_lum, thresholds.edge_span, thresholds
    )
    half = median[:, None] / 2
    is_darker = (half < 0) & (steps < half)
    is_brighter = (half > 0) & (steps > half)
    is_consistent = (is_darker | is_brighter) & is_visible
    consistency = is_consistent.sum(axis=1) / np.maximum(is_visible.sum(axis=1), 1)
    consistency[~has_enough_visible] = 0
    return median, consistency


def _edge_candidates(
    median, consistency, sign: int, thresholds: Thresholds
) -> list[int]:
    """Rows that are local extrema of a consistent darkening (-1) or brightening (+1) edge."""
    span = thresholds.edge_span
    strength = sign * median * consistency
    is_strong = sign * median > thresholds.min_edge_step
    is_consistent = consistency > thresholds.min_edge_consistency
    candidates = []
    for y in np.flatnonzero(is_strong & is_consistent):
        lo = max(0, y - span)
        hi = y + span + 1
        if strength[y] == strength[lo:hi].max():
            candidates.append(int(y))
    return candidates


def _transition(
    row_steps: np.ndarray, start: int, span: int, sign: int, max_width: int
) -> tuple[int, int]:
    """Return the rows of an edge transition, end exclusive.

    `row_steps[y]` is the median log-luminance change from row y to row y + 1. The
    edge was found as a step from row `start` to row `start + span`. The transition is
    grown in both directions over rows that still change in the edge's direction.
    """
    n = len(row_steps)
    lo = max(0, start)
    hi = min(n, start + span)
    peak = float((sign * row_steps[lo:hi]).max())
    threshold = TRANSITION_FRACTION * peak
    while lo > 0 and hi - lo < max_width and sign * row_steps[lo - 1] > threshold:
        lo -= 1
    while hi < n and hi - lo < max_width and sign * row_steps[hi] > threshold:
        hi += 1
    # Pixel rows lo through hi take part in the steps lo through hi - 1.
    return lo, hi + 1


def _edge_log_ratios(outside: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Return the log ratio of outside to inside brightness for each usable column.

    `outside` and `inside` are the rows on each side of a bar edge.
    """
    outside_sum = outside.astype(np.float32).sum(axis=2)
    inside_sum = inside.astype(np.float32).sum(axis=2)
    outside_mean = outside_sum.mean(axis=0)
    inside_mean = inside_sum.mean(axis=0)
    # Clipped pixels lost brightness. Caption text is brighter than its surroundings.
    is_clipped = (outside >= 250).any(axis=(0, 2))
    is_text = (inside_sum > outside_sum + 30).any(axis=0)
    # Dark columns give noisy ratios.
    is_bright_enough = (outside_mean >= 60) & (inside_mean >= 20)
    is_usable = ~is_clipped & ~is_text & is_bright_enough
    return np.log(outside_mean[is_usable] / inside_mean[is_usable])


def _estimate_gain(
    rgb: np.ndarray, top_edge: tuple[int, int], bottom_edge: tuple[int, int]
) -> float:
    """Compare rows just outside the bar with rows just inside it.

    A black band darkens every channel by the same factor, so one factor is estimated
    from the channel sum. Single dark channels give noisy ratios.
    """
    h = rgb.shape[0]
    pairs = []
    # One row of margin is left on each side of a transition.
    above_end = top_edge[0] - 1
    inside_top = top_edge[1] + 1
    if above_end >= GAIN_ROWS:
        outside = rgb[above_end - GAIN_ROWS : above_end]
        inside = rgb[inside_top : inside_top + GAIN_ROWS]
        pairs.append((outside, inside))
    inside_bottom_end = bottom_edge[0] - 1
    below = bottom_edge[1] + 1
    if below + GAIN_ROWS <= h:
        outside = rgb[below : below + GAIN_ROWS]
        inside = rgb[inside_bottom_end - GAIN_ROWS : inside_bottom_end]
        pairs.append((outside, inside))

    # Each column gives one ratio, and the median over both edges is used. Image
    # content that changes across an edge, such as a bright object just outside the
    # bar, affects only some columns. A ratio of totals is weighted toward bright
    # columns, so one bright object can raise it far above the true gain.
    log_ratios = [_edge_log_ratios(outside, inside) for outside, inside in pairs]
    all_log_ratios = np.concatenate(log_ratios) if log_ratios else np.empty(0)
    if len(all_log_ratios) == 0:
        return 1.0
    return float(np.exp(np.median(all_log_ratios)))


def find_caption_bar(rgb: np.ndarray) -> CaptionBar | None:
    """Return the caption bar in an RGB uint8 image, or None if there is none."""
    luminance, log_lum = _log_luminance(rgb)
    for thresholds in STAGES:
        bar = _find_caption_bar(rgb, luminance, log_lum, thresholds)
        if bar is not None:
            return bar
    return None


def _find_caption_bar(
    rgb: np.ndarray, luminance, log_lum, thresholds: Thresholds
) -> CaptionBar | None:
    h = rgb.shape[0]
    median, consistency = _edge_profile(luminance, log_lum, thresholds)
    tops = _edge_candidates(median, consistency, -1, thresholds)
    bottoms = _edge_candidates(median, consistency, +1, thresholds)
    min_height = MIN_BAR_HEIGHT_FRACTION * h
    max_height = MAX_BAR_HEIGHT_FRACTION * h

    best = None
    best_score = 0.0
    for top in tops:
        for bottom in bottoms:
            height = bottom - top
            height_ok = min_height <= height <= max_height
            step_mismatch = abs(median[top] + median[bottom])
            steps_cancel = step_mismatch < thresholds.max_step_mismatch
            if not (height_ok and steps_cancel):
                continue
            score = consistency[top] + consistency[bottom]
            if score > best_score:
                best = (top, bottom)
                best_score = score
    if best is None:
        return None
    top, bottom = best

    _, _, row_steps, _ = _visible_median_steps(luminance, log_lum, 1, thresholds)
    span = thresholds.edge_span
    max_width = max(span + 1, round(MAX_TRANSITION_FRACTION * (bottom - top)))
    top_edge = _transition(row_steps, top, span, -1, max_width)
    bottom_edge = _transition(row_steps, bottom, span, +1, max_width)
    gain = _estimate_gain(rgb, top_edge, bottom_edge)
    if gain < 1.1:
        return None
    return CaptionBar(top_edge=top_edge, bottom_edge=bottom_edge, gain=gain)


def restore(rgb: np.ndarray, bar: CaptionBar) -> tuple[np.ndarray, np.ndarray]:
    """Undo the bar's darkening. Return the restored image and a mask of pixels to inpaint."""
    h, w, _ = rgb.shape
    # The edge transitions, with one row of margin on each side.
    top_edge = (max(0, bar.top_edge[0] - 1), min(h, bar.top_edge[1] + 1))
    bottom_edge = (max(0, bar.bottom_edge[0] - 1), min(h, bar.bottom_edge[1] + 1))
    band = slice(top_edge[0], bottom_edge[1])

    result = rgb.copy()
    darkened = rgb[band].astype(np.float32)
    result[band] = np.clip(darkened * bar.gain, 0, 255).astype(np.uint8)

    mask = np.zeros((h, w), np.uint8)
    mask[top_edge[0] : top_edge[1]] = 255
    mask[bottom_edge[0] : bottom_edge[1]] = 255

    # Caption text and emoji are drawn over the bar, so they are brighter than any
    # darkened pixel can be.
    max_darkened = 255 / bar.gain
    is_text = (darkened > max_darkened + TEXT_MARGIN).any(axis=2)
    text_mask = is_text.astype(np.uint8) * 255
    # Grow the mask over anti-aliased glyph edges, in proportion to the text size.
    top_middle = (bar.top_edge[0] + bar.top_edge[1]) / 2
    bottom_middle = (bar.bottom_edge[0] + bar.bottom_edge[1]) / 2
    bar_height = bottom_middle - top_middle
    radius = max(2, round(bar_height * 0.05))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    mask[band] = np.maximum(mask[band], cv2.dilate(text_mask, kernel))
    return result, mask


def remove_caption_bar(rgb: np.ndarray) -> np.ndarray | None:
    """Remove the caption bar and its text. Return None if no caption bar is found."""
    bar = find_caption_bar(rgb)
    if bar is None:
        return None
    restored, mask = restore(rgb, bar)
    return inpaint.inpaint(restored, mask)
