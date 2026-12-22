import cv2
import numpy as np

from .preprocess import components


def bands(profile):
    edges = np.flatnonzero(np.diff(np.r_[False, profile > 0, False]))
    return list(zip(edges[::2], edges[1::2]))


def width_estimate(ink):
    heights, gaps = [], []
    for probe in np.array_split(ink, min(10, ink.shape[1]), axis=1):
        runs = bands(probe.sum(axis=1))
        heights.extend(bottom - top for top, bottom in runs)
        gaps.extend(b[0] - a[1] for a, b in zip(runs, runs[1:]))
    width = round(3 * (np.mean(heights) + (np.mean(gaps) if gaps else 0)))
    return int(np.clip(width, 1, ink.shape[1]))


def projection_profiles(ink, width):
    return [(x, ink[:, x:x+width].sum(axis=1)) for x in range(0, ink.shape[1], width)]


def valley(profile):
    size = len(profile)
    lo, hi = max(1, size // 3), min(size - 1, (2 * size + 2) // 3)
    if lo >= hi:
        return size // 2
    window = profile[lo:hi].astype(float)
    lows = np.flatnonzero(window == window.min())
    groups = np.split(lows, np.flatnonzero(np.diff(lows) > 1) + 1)
    selected = min(groups, key=lambda g: (abs(lo + g.mean() - size / 2), -len(g)))
    return lo + int(np.rint(selected.mean()))


def split_band(ink, mean, touching=True, overlap=True, origin=0):
    if len(ink) < max(4, 2 * mean):
        return [(origin, ink)] if ink.any() else []
    labels, stats = components(ink)
    tall = stats[:, cv2.CC_STAT_HEIGHT] >= 2 * mean
    tall[0] = False
    cut = valley(ink.sum(axis=1))
    if tall.any() and not touching or not tall.any() and not overlap:
        return [(origin, ink)]
    totals = stats[:, cv2.CC_STAT_AREA]
    above = np.bincount(labels[:cut].ravel(), minlength=len(stats))
    top = (above[labels] * 2 >= totals[labels]) & (labels != 0)
    ys = np.arange(len(ink))[:, None]
    top = np.where(tall[labels], ys < cut, top)
    pieces = [np.where(top, ink, 0), np.where(top, 0, ink)]
    if any(not piece.any() for piece in pieces):
        return [(origin, ink)]
    result = []
    for piece in pieces:
        rows = np.flatnonzero(piece.any(axis=1))
        first, last = rows[0], rows[-1] + 1
        child = piece[first:last]
        if len(child) == len(ink):
            result.append((origin + first, child))
        else:
            result.extend(split_band(child, mean, touching, overlap, origin + first))
    return result


def associate(local, history, areas, correct, align, next_id):
    top, bottom, component_ids = local
    if align:
        matches = []
        for prior in history[-1:] if correct else []:
            for ptop, pbottom, pids, label in prior:
                shared = np.intersect1d(component_ids, pids, assume_unique=True)
                if shared.size:
                    matches.append((areas[shared].max(), min(bottom, pbottom) - max(top, ptop), -label))
        if matches:
            return -max(matches)[2], next_id
        for prior in reversed(history):
            candidates = [(min(bottom, pb) - max(top, pt), -label) for pt, pb, _, label in prior]
            if candidates and max(candidates)[0] > 0:
                return -max(candidates)[1], next_id
    return next_id, next_id + 1


def strip_segmentation(ink, width, *, touching=True, overlap=True, correct=True, align=True):
    profiles = projection_profiles(ink, width)
    runs = [bands(profile) for _, profile in profiles]
    mean = np.mean([bottom - top for strip in runs for top, bottom in strip])
    labels = np.zeros(ink.shape, np.int32)
    cc, stats = components(ink) if correct and align else (None, None)
    history, inactive, boundaries = [], [], []
    next_id = 1
    for (x, _), strip_runs in zip(profiles, runs):
        xs = slice(x, x+width)
        current = []
        for top, bottom in strip_runs:
            block = ink[top:bottom, xs]
            if bottom - top < mean / 3:
                inactive.append((x, top, block))
                continue
            for y, piece in split_band(block, mean, touching, overlap, top):
                end = y + len(piece)
                ids = np.unique(cc[y:end, xs][piece > 0]) if cc is not None else np.empty(0, int)
                local = (y, end, ids)
                label, next_id = associate(local, history, stats[:, 4] if stats is not None else None,
                                           correct, align, next_id)
                labels[y:end, xs][piece > 0] = label
                current.append((*local, label))
                boundaries.append((x, min(x+width, ink.shape[1]), y, end))
        history.append(current)
    for x, y, block in inactive:
        center = y + (len(block) - 1) / 2
        candidates = history[x//width]
        if not candidates:
            indexed = [(abs(i - x//width), *line) for i, lines in enumerate(history) for line in lines]
            nearest = min((entry[0] for entry in indexed), default=None)
            candidates = [entry[1:] for entry in indexed if entry[0] == nearest]
        if candidates:
            y0, y1, _, label = min(candidates, key=lambda line: (max(line[0]-center, center-line[1]+1, 0), line[3]))
        else:
            label, next_id = next_id, next_id + 1
        labels[y:y+len(block), x:x+block.shape[1]][block > 0] = label
    return labels, profiles, boundaries
