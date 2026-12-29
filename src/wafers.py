"""Seeded, generated wafer maps. Pixel values: outside 0, good 1, fault 2."""

from dataclasses import dataclass

import numpy as np


CLASSES = ('Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc',
           'Near-full', 'Random', 'Scratch', 'none')
SIDE = 32
BACKGROUND = (0.025, 0.075)
SHIFTED_BACKGROUND = (0.12, 0.20)


@dataclass(frozen=True)
class Split:
    seed: int
    per_class: int
    background: tuple[float, float] = BACKGROUND


SPLITS = {
    'train': Split(1729, 500),
    'validation': Split(2718, 90),
    'test': Split(3141, 100),
}

Y, X = np.meshgrid(*[np.linspace(-1, 1, SIDE)] * 2, indexing='ij')


def _pattern(label, x, y, r, rng):
    uniform = rng.uniform
    if label in ('Center', 'Edge-Loc', 'Loc', 'Near-full'):
        offset = {'Center': (0.00, 0.27), 'Edge-Loc': (0.72, 1.04),
                  'Loc': (0.19, 0.85), 'Near-full': (0.00, 0.40)}
        width = {'Center': (0.15, 0.43), 'Edge-Loc': (0.15, 0.43),
                 'Loc': (0.12, 0.40), 'Near-full': (0.81, 1.35)}
        distance = uniform(*offset[label])
        angle = uniform(0, 2 * np.pi)
        dx = x - distance * np.cos(angle)
        dy = y - distance * np.sin(angle)
        rotation = uniform(0, 2 * np.pi)
        major = dx * np.cos(rotation) + dy * np.sin(rotation)
        minor = -dx * np.sin(rotation) + dy * np.cos(rotation)
        radius = uniform(*width[label])
        aspect = uniform(0.65, 1.0)
        return (major / radius) ** 2 + (minor / (aspect * radius)) ** 2 <= 1
    if label in ('Donut', 'Edge-Ring'):
        if label == 'Donut':
            dx, dy = uniform(-0.12, 0.12, size=2)
            r = np.hypot(x - dx, y - dy)
            radius = uniform(0.39, 0.72)
        else:
            radius = uniform(0.81, 1.02)
        return np.abs(r - radius) <= uniform(0.045, 0.145)
    if label == 'Scratch':
        angle = uniform(0, 2 * np.pi)
        along = x * np.cos(angle) + y * np.sin(angle)
        across = -x * np.sin(angle) + y * np.cos(angle)
        return ((np.abs(along - uniform(-0.35, 0.35)) <= uniform(0.23, 0.82))
                & (np.abs(across - uniform(-0.63, 0.63)) <= uniform(0.025, 0.09)))
    if label == 'Random':
        return np.ones_like(r, dtype=bool)
    if label == 'none':
        return np.zeros_like(r, dtype=bool)
    raise ValueError(f'Unknown wafer pattern: {label!r}')


def generate_wafer(label, rng, background=BACKGROUND):
    """Draw one map from a caller-owned NumPy random stream."""
    cx, cy = rng.uniform(-0.055, 0.055, size=2)
    radius = rng.uniform(0.81, 0.94)
    x, y = (X - cx) / radius, (Y - cy) / radius
    r = np.hypot(x, y)
    valid = r <= 1
    shape = _pattern(label, x, y, r, rng)
    strength = rng.uniform(0.22, 0.83)
    if label == 'Random':
        strength = rng.uniform(0.045, 0.25)
    base = rng.uniform(*background)
    probability = base + (1 - base) * strength * shape
    fault = rng.random(r.shape) < probability
    return np.where(valid, 1 + fault, 0).astype(np.uint8)


def generate_split(split):
    """Generate a balanced split, then shuffle it with its own RNG."""
    rng = np.random.default_rng(split.seed)
    labels = np.repeat(np.arange(len(CLASSES)), split.per_class)
    rng.shuffle(labels)
    maps = np.stack([generate_wafer(CLASSES[label], rng, split.background)
                     for label in labels])
    return maps, labels
