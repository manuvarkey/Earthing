#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detailed model of a plate in a pit with backfill, to check the simple one of Network.

Usage (from the repository root, about one minute):

    python3 validation/pit_model.py

Network replaces the plate and its backfill by the sides of the pit and one
resistance for the backfill. This model does not. It takes the pit and the soil
as two separate regions which meet at the sides of the pit:

    inside:  the plate and unknown sources on the sides, all in backfill
    outside: other unknown sources on the sides, in soil with its layers

The sources are found from three conditions: the plate has a voltage of 1 V, and
the potential and the current are the same on the inside and outside of each side.

The sides are divided into rectangles with an even source. Their potential and
field are integrated exactly. The result still changes slowly with the size of the
rectangles, so it is calculated for two sizes and continued to a size of zero. With
almost perfect backfill it is still up to about 2 % too high.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from earthing import Network, Soil  # noqa: E402

FOUR_PI = 4 * np.pi


def divide(centre, axis, length_1, length_2, size, sign=1):
    """Divide a rectangle into small ones. axis: number of the axis normal to it"""
    i, j = [k for k in range(3) if k != axis]
    n, m = [max(1, int(np.ceil(round(x / size, 6)))) for x in (length_1, length_2)]
    locs, sides = [], []
    for p in range(n):
        for q in range(m):
            loc, side = np.array(centre, dtype=float), np.zeros(3)
            loc[i] += length_1 * ((p + 0.5) / n - 0.5)
            loc[j] += length_2 * ((q + 0.5) / m - 0.5)
            side[i], side[j] = length_1 / n, length_2 / m
            locs.append(loc)
            sides.append(side)
    count = len(locs)
    return np.array(locs), np.array(sides), np.full(count, axis), np.full(count, sign)


def pit_sides(centre, lengths, size):
    """The six sides of a box, divided into rectangles"""
    parts = []
    for axis in range(3):
        i, j = [k for k in range(3) if k != axis]
        for sign in (-1, 1):
            middle = np.array(centre, dtype=float)
            middle[axis] += sign * lengths[axis] / 2
            parts.append(divide(middle, axis, lengths[i], lengths[j], size, sign))
    return [np.concatenate(items) for items in zip(*parts)]


def rectangle_effect(points, loc, side, axis):
    """Potential and field of a rectangle which gives off 1 A, for rho = 4*pi"""
    i, j = [k for k in range(3) if k != axis]
    r = points - loc
    z = np.where(abs(r[:, axis]) < 1e-9, 0, r[:, axis])
    potential = np.zeros(len(points))
    field = np.zeros((len(points), 3))
    # The integral is a sum over the four corners
    for sign_i in (-1, 1):
        for sign_j in (-1, 1):
            x = r[:, i] + sign_i * side[i] / 2
            y = r[:, j] + sign_j * side[j] / 2
            R = np.sqrt(x**2 + y**2 + z**2)
            sign = sign_i * sign_j
            log_x = np.log(np.maximum(y + R, 1e-300))
            log_y = np.log(np.maximum(x + R, 1e-300))
            angle = np.where(z == 0, 0, np.arctan(x * y / np.where(z == 0, 1, z * R)))
            potential += sign * (x * log_x + y * log_y - z * angle)
            field[:, i] -= sign * log_x
            field[:, j] -= sign * log_y
            field[:, axis] += sign * angle
    area = side[i] * side[j]
    return potential / area, field / area


def effects(points, sources, soil):
    """Potential and field at the points for 1 A from each source"""
    point_layers = soil.layer_of(points[:, 2])
    potential = np.zeros((len(points), len(sources[0])))
    field = np.zeros((len(points), len(sources[0]), 3))
    for no, (loc, side, axis) in enumerate(zip(*sources[:3])):
        for layer in ("upper", "lower"):
            chosen = point_layers == layer
            if not chosen.any():
                continue
            images = soil.images(source_layer=str(soil.layer_of(loc[2])), point_layer=layer)
            for weight, mirror, shift in images:
                if abs(weight) < 1e-5:
                    continue
                place = loc * np.array([1, 1, -1 if mirror else 1]) + np.array([0, 0, shift])
                v, f = rectangle_effect(points[chosen], place, side, axis)
                potential[chosen, no] += weight * soil.rho / FOUR_PI * v
                field[chosen, no] += weight * soil.rho / FOUR_PI * f
    return potential, field


def resistance(w, h, pit, depth, backfill, soil, size):
    """Resistance for each value of the backfill resistivity, for one size.
    pit: None, or its width, height and thickness. backfill None: no pit"""
    centre = np.array([0.0, 0.0, -depth])
    plate = divide(centre, 1, w, h, size)
    if pit is None:
        potential, _ = effects(plate[0], plate, soil)
        return 1 / np.linalg.solve(potential, np.ones(len(potential))).sum()
    sides = pit_sides(centre, (pit[0], pit[2], pit[1]), size)
    under = sides[0][:, 2] < -1e-6  # No current through the top at the ground
    sides = [item[under] for item in sides]
    both = [np.concatenate(items) for items in zip(plate, sides)]
    n, m = len(plate[0]), len(sides[0])
    k = np.arange(m)
    area = np.array([np.prod(side[side > 0]) for side in sides[1]])
    rho = np.where(soil.layer_of(sides[0][:, 2]) == "upper", soil.rho, soil.rho_lower or 0)

    # Potential, and current through the sides. A source on the side itself sends
    # half of its current inwards and half outwards.
    v_in, f_in = effects(both[0], both, Soil(1.0))  # For a backfill of 1 ohm-m
    v_out, f_out = effects(sides[0], sides, soil)
    j_in = f_in[n + k, :, sides[2]] * sides[3][:, None]
    j_in[k, n + k] -= 0.5 / area
    j_out = f_out[k, :, sides[2]] * sides[3][:, None] / rho[:, None]
    j_out[k, k] += 0.5 / area

    result = []
    for rho_backfill in backfill:
        A = np.zeros((n + 2 * m, n + 2 * m))
        A[:n + m, :n + m] = v_in * rho_backfill
        A[n:n + m, n + m:] = -v_out
        A[n + m:, :n + m] = j_in
        A[n + m:, n + m:] = -j_out
        current = np.linalg.solve(A, np.concatenate([np.ones(n), np.zeros(2 * m)]))
        result.append(1 / current[n + m:].sum())
    return np.array(result)


def detailed(w, h, pit, depth, backfill, soil, sizes):
    """Result of two sizes, continued to a size of zero"""
    large, small = [resistance(w, h, pit, depth, backfill, soil, size) for size in sizes]
    return small - (large - small) * sizes[1] / (sizes[0] - sizes[1])


def simple(w, h, pit, depth, rho_backfill, soil):
    """Result of Network"""
    network = Network(soil.rho, 1, soil.rho_lower, soil.layer_depth)
    backfill = {} if pit is None else dict(backfill_rho=rho_backfill, backfill_size=pit)
    network.add_plate([0, 0, -depth], w, h, n_cap=[0, 1, 0], **backfill)
    network.generate_model()
    network.solve_model()
    return network.V[0]


# Plate, pit, depth of the centre, soil, sizes of the rectangles
CASES = (
    (0.6, 0.6, (0.9, 0.9, 0.3), 1.5, Soil(100), (0.1, 0.06)),
    (0.6, 0.6, (0.9, 0.9, 0.3), 0.45, Soil(100), (0.1, 0.06)),
    (1.2, 1.2, (1.5, 1.5, 0.6), 2.0, Soil(100), (0.15, 0.1)),
    (0.6, 0.6, (0.9, 2.1, 0.9), 1.05, Soil(100), (0.15, 0.1)),
    (0.6, 1.2, (0.75, 1.35, 0.15), 1.5, Soil(100), (0.15, 0.075)),
    (0.6, 0.6, (1.8, 1.8, 1.2), 2.0, Soil(100), (0.2, 0.15)),
    (0.6, 0.6, (0.9, 0.9, 0.3), 1.6, Soil(500, 100, 1.0), (0.1, 0.06)),
    (0.6, 0.6, (0.9, 0.9, 0.3), 1.6, Soil(100, 500, 1.6), (0.15, 0.09)),
    (0.6, 0.6, (0.9, 0.9, 0.3), 1.6, Soil(500, 100, 1.6), (0.15, 0.09)),
)
BACKFILL = (2.5, 20, 50, 100, 300)


if __name__ == "__main__":
    print("Resistance in ohm: detailed model / Network (difference)")
    for w, h, pit, depth, soil, sizes in CASES:
        print("\nPlate {} x {} m, pit {} m, depth {} m, soil {}".format(
            w, h, pit, depth, "{:g} ohm-m".format(soil.rho) if soil.layer_depth is None else
            "{:g} / {:g} ohm-m, {:g} m".format(soil.rho, soil.rho_lower, soil.layer_depth)))
        plain = detailed(w, h, None, depth, None, soil, (0.1, 0.05) if soil.layer_depth != depth else sizes)
        value = simple(w, h, None, depth, None, soil)
        print("  no backfill: {:.2f} / {:.2f} ({:+.1f} %)".format(plain, value, (value / plain - 1) * 100))
        for rho, reference in zip(BACKFILL, detailed(w, h, pit, depth, BACKFILL, soil, sizes)):
            value = simple(w, h, pit, depth, rho, soil)
            print("  {:g} ohm-m: {:.2f} / {:.2f} ({:+.1f} %)".format(
                rho, reference, value, (value / reference - 1) * 100))
