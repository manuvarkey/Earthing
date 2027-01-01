#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  
#  Copyright 2022 Manu Varkey <manuvarkey@gmail.com>
#  
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 2 of the License, or
#  (at your option) any later version.
#  
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#  
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software
#  Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
#  MA 02110-1301, USA.
#  
#

from math import sin, cos, tan, atan, asin, log, sqrt, pi, inf, ceil
import warnings
from itertools import cycle

import numpy as np
from numpy.linalg import norm, solve

# Matplotlib is imported in the plotting functions only, so the calculations
# can be used without it.

__all__ = ["Network", "Soil", "apparent_resistivity",
           "resistance_plate", "resistance_pipe", 
           "resistance_pipe_two_layer", "resistance_rod_backfill",
           "resistance_strip",
           "resistance_grid", "resistance_grid_two_layer",
           "resistance_grid_schwarz",
           "resistance_grid_with_rods",
           "e_step_50", "e_touch_50", "e_step_70", "e_touch_70",
           "e_mesh_step", "e_mesh_step_grid",
           "e_touch_external", "e_touch_fence", "e_touch_fence_peripheral",
           "e_step_external", "surface_potential_hemisphere",
           "surface_potential_rod", "surface_potential_grid",
           "contour_distance", "touch_limit_ts4124", "step_limit_ts4124",
           "touch_limit_is3043", "trench_radius",
           "fault_current", "max_current_density",
           "max_current_concrete", "current_ratio",
           "resistance_parallel", "rectangle", "points_in_polygon",
           "ElectrodesTouchError"]

# Limit visibility of modules to __all__
def __dir__():
    return __all__
    
# Global variables
def plot_cycler():
    from cycler import cycler
    return (cycler(color=list('grcy')))
eplot_linewidth = 3

## Soil resistivity functions

def apparent_resistivity(spacing, resistance, pin_depth=0):
    """ Resistivity of soil from a measurement with four pins (Wenner method)
        The pins are in a straight line at equal distances. The result is the
        resistivity which uniform soil would have, called the apparent
        resistivity. Measure with several spacings and use 
        Soil.from_measurements() to find two layers.
        
        spacing: Distance between adjacent pins (m)
        resistance: Measured resistance, voltage between the inner pins divided
                    by the current through the outer pins (ohm)
        pin_depth: Depth of the pins (m). The equation takes each pin as a point
                   at this depth. A driven pin gives off current along its whole
                   length, and 0 was then closer to the correct value in the
                   cases checked. Best is a spacing of at least 10 times the
                   depth, for which the depth has little effect.
        Returns: Apparent resistivity (ohm-m)
        
        Reference:
            IEEE 80, Eq. (44). For a pin_depth of 0 this is Eq. (45), 
            2*pi*spacing*resistance
    """
    a = np.asarray(spacing, dtype=float)
    b = np.asarray(pin_depth, dtype=float)
    R = np.asarray(resistance, dtype=float)
    return 4*pi*a*R/(1 + 2*a/np.sqrt(a**2 + 4*b**2) - a/np.sqrt(a**2 + b**2))

## Resistance functions
    
def resistance_plate(rho, A, h, method='IEEE142'):
    """ Resistance of a buried horizontal plate

        rho: resistivity (ohm-m)
        A: plate area, one face (m^2); a square plate is treated as a
           round plate of equal area, radius a = sqrt(A/pi)
        h: burial depth (m)
        method: 'IEEE142' - Dwight, IEEE Std 142-2007 Table 4-5, buried
                            horizontal round plate at depth s/2 (default):
                            rho/(8a) + rho/(4 pi s)(1 - 7a^2/(12 s^2)
                            + 33 a^4/(40 s^4)), s = 2h. Series form; use
                            for h greater than about a/2.
                'S34'     - ENA EREC S34 Formula R2:
                            rho/(8a)(1 + a/(2.5 h + a))
    """
    a = sqrt(A/pi)
    if method == 'IEEE142':
        s = 2*h
        return rho/(8*a) + rho/(4*pi*s)*(1 - 7*a**2/(12*s**2)
                                         + 33*a**4/(40*s**4))
    elif method == 'S34':
        return rho/(8*a)*(1 + a/(2.5*h + a))
    raise ValueError("method must be 'IEEE142' or 'S34'")

def resistance_pipe(rho, L, d):
    """ As per IEEE 80
    
        rho: resistivity (ohm-m)
        L: length of pipe (m)
        d: dia of pipe (m)
    """
    return rho/(2*pi*L)*(log(8*L/d) - 1)

def resistance_rod_backfill(rho, backfill_rho, L, d, backfill_d):
    """ Resistance of a vertical rod in a round shell of concrete or other
        backfill, as per IEEE 80-2000 Eq. (58)
    
        rho: resistivity of the soil (ohm-m)
        backfill_rho: resistivity of the backfill (ohm-m)
        L: length of rod (m)
        d: dia of rod (m)
        backfill_d: outer dia of the backfill (m)
    """
    if backfill_d < d:
        raise ValueError('backfill_d must not be less than the dia of the rod')
    # Resistance from the rod to the outside of the backfill, and from there on 
    # the resistance of a thicker rod
    R_backfill = backfill_rho/(2*pi*L)*log(backfill_d/d)
    return R_backfill + resistance_pipe(rho=rho, L=L, d=backfill_d)

def resistance_pipe_two_layer(rho, rho_lower, layer_depth, L, d, h=0):
    """ Resistance of a vertical rod or pipe in soil with two layers
    
        The top of the rod must be in the upper layer. 
        
        This is an estimate. Compared with the model of Network, for rods of 1.5 
        to 20 m, the average difference was about 3 %. It was up to 12 % if one
        resistivity was up to 3 times the other one, and up to 30 % for up to 10 
        times. The result is most too high if the lower layer is the better one
        and the rod only just reaches it. Use Network for the final design.
    
        rho: resistivity of upper layer (ohm-m)
        rho_lower: resistivity of lower layer (ohm-m)
        layer_depth: depth of upper layer from the ground surface (m)
        L: length of rod (m)
        d: dia of rod (m)
        h: depth of the top of the rod (m)
        
        Reference:
            Chow, Elsherbiny and Salama, Resistance Formulas of Grounding Systems
            in Two-Layer Earth, IEEE Trans. Power Delivery, vol. 11, no. 3, 
            July 1996. Eq. (5) to (8), (13) and (14) for one rod
    """
    if h >= layer_depth:
        raise ValueError('The top of the rod must be in the upper layer')
        
    # Resistance of a rod of 1 m length in soil of 1 ohm-m, Eq. (8). The last 
    # term is the effect of the ground surface, which is less for a deeper rod.
    a = d/2
    g = (log(2*L/a) - 1 + log(2)/(1 + 4*log(2)*h/L))/(2*pi)
    
    # Effect of the lower layer on the part of the rod in the upper layer, 
    # Eq. (13). K shows how different the layers are: 0 if they are the same, 
    # positive if the lower layer has the higher resistivity.
    K = (rho_lower - rho)/(rho_lower + rho)
    R_layer = rho*log(1/(1 - K))/(2*pi*layer_depth)
    
    # Length of the rod in the lower layer
    L_lower = h + L - layer_depth
    if L_lower <= 0:
        # The rod does not reach the lower layer, Eq. (14)
        return rho*g/L + R_layer
        
    # The current leaves the rod in both layers, so there are two resistances in
    # parallel, Eq. (5) to (7)
    R_lower = rho_lower*g/L_lower
    R_upper = rho*g/(L - L_lower) + R_layer
    return 1/(1/R_lower + 1/R_upper)

def resistance_strip(rho, L, w, t, method='IEEE142', thickness=0.0):
    """ Resistance of a straight horizontal strip or round conductor

        rho: resistivity (ohm-m)
        L: length of strip (m)
        w: depth of burial (m)
        t: width of strip, or 2 x diameter for a round conductor (m)
        method: formula to use
            'IEEE142' - Dwight, IEEE Std 142-2007 Table 4-5, buried
                        horizontal strip of width t and given thickness
                        (thickness < t/8), at depth w (default). For a
                        round conductor, t = 2 x diameter gives a thin
                        strip of the same equivalent radius (within about
                        1 % of the Table 4-5 buried wire formula).
            'S34'     - ENA EREC S34 Formula R7 (from BS EN 50522; same as
                        IS 3043:2018 clause 14.2.3):
                        rho/(2 pi L) ln(2 L/d), d = t/2 (half-width of tape
                        or diameter of round conductor). Ignores w; valid
                        for burial depth 0.5-0.6 m and L <= 60 sqrt(rho).
        thickness: strip thickness (m), used by 'IEEE142' only
    """
    if method == 'S34':
        return rho/(2*pi*L)*log(2*L/(t/2))
    elif method == 'IEEE142':
        Lh = L/2  # Table 4-5 uses length 2L
        a, b, s = t, thickness, 2*w
        return rho/(4*pi*Lh)*(log(4*Lh/a) + (a**2 - pi*a*b)/(2*(a + b)**2)
                              + log(4*Lh/s) - 1 + s/(2*Lh)
                              - s**2/(16*Lh**2) + s**4/(512*Lh**4))
    raise ValueError("method must be 'IEEE142' or 'S34'")
        
def resistance_grid(rho, A, L, h=0.5):
    """ Return grid resistance as per IEEE 80
    
        rho: resistivity (ohm-m)
        A: area occupied by the ground grid (m^2)
        L: total buried length of conductors (m)
        h: depth of grid (m)
    """
    return rho*(1/L + 1/sqrt(20*A)*(1 + 1/(1+h*sqrt(20/A))))

# Factor k against total number of rods, digitised from ENA EREC S34
# Figure B.1 (chart range 0-72 rods)
_S34_FIG_B1_K = np.array([[0, 0], [4, 2.6], [8, 4.3], [12, 5.3], [16, 6],
                          [20, 6.5], [24, 6.8], [40, 8], [64, 9], [72, 9.2]])

def resistance_grid_two_layer(rho, rho_lower, layer_depth, A, L, D, d, h=0.5):
    """ Resistance of a grid without rods in soil with two layers
    
        The grid must be in the upper layer.
        
        This is an estimate for grids which are roughly square. Compared with the
        model of Network, for square grids of 10 to 60 m, it was from 4 % too low
        to 7 % too high if one resistivity was up to 3 times the other one, and 
        to 15 % too high up to 10 times. Long grids give a higher value: up to 
        21 % too high for 60 m x 20 m, and 41 % for 80 m x 10 m. Use Network for
        grids with rods, for touch and step voltages and for the final design.
    
        rho: resistivity of upper layer (ohm-m)
        rho_lower: resistivity of lower layer (ohm-m)
        layer_depth: depth of upper layer from the ground surface (m)
        A: area of grid (m^2)
        L: total length of grid conductors (m)
        D: spacing between parallel conductors (m). If the spacing is different
           along x and y, use sqrt(Dx*Dy)
        d: diameter of grid conductor (m). For a strip use half of its width
        h: depth of the grid (m)
        
        Reference:
            Chow, Elsherbiny and Salama, Resistance Formulas of Grounding Systems
            in Two-Layer Earth, IEEE Trans. Power Delivery, vol. 11, no. 3, 
            July 1996. Eq. (1) to (4)
    """
    if h >= layer_depth:
        raise ValueError('The grid must be in the upper layer')
        
    # Step 1: Resistance if all the soil was as the upper layer. This is a solid 
    # plate of the same area, an addition because the grid is not solid, and a
    # reduction for the depth.
    R_plate = rho/4*sqrt(pi/A)
    R_mesh = rho/(2*pi*L)*log(0.061*D/d)
    R_upper = (R_plate + R_mesh)*(1 - 2.256*h/sqrt(A))
    if rho == rho_lower:
        return R_upper
        
    # Step 2: Add the effect of the lower layer. h0 is selected so that a very
    # thin upper layer gives the resistance of a plate in the lower layer.
    K = (rho_lower - rho)/(rho_lower + rho)
    h0 = 0.9*sqrt(A/(2*pi))*log(1 - K)*(K - 1)/(2*K)
    return R_upper - rho*log(1 - K)/(2*pi*(layer_depth + h0))

def _pchip(x, xp, yp):
    """ Monotone piecewise cubic Hermite interpolation (Fritsch-Carlson)
        of scalar x on the points (xp, yp). Does not overshoot the data.
    """
    xp = np.asarray(xp, dtype=float)
    yp = np.asarray(yp, dtype=float)
    h = np.diff(xp)
    delta = np.diff(yp) / h
    # Derivatives at the data points
    m = np.zeros_like(yp)
    for i in range(1, len(xp) - 1):
        if delta[i-1] * delta[i] > 0:
            w1 = 2*h[i] + h[i-1]
            w2 = h[i] + 2*h[i-1]
            m[i] = (w1 + w2) / (w1/delta[i-1] + w2/delta[i])
    for i, j, k in ((0, 0, 1), (-1, -1, -2)):  # one-sided end derivatives
        hj, hk = h[j], h[k]
        d = ((2*hj + hk)*delta[j] - hj*delta[k]) / (hj + hk)
        if np.sign(d) != np.sign(delta[j]):
            d = 0.0
        elif np.sign(delta[j]) != np.sign(delta[k]) and abs(d) > abs(3*delta[j]):
            d = 3*delta[j]
        m[i] = d
    i = min(max(np.searchsorted(xp, x) - 1, 0), len(xp) - 2)
    t = (x - xp[i]) / h[i]
    return ((2*t**3 - 3*t**2 + 1)*yp[i] + (t**3 - 2*t**2 + t)*h[i]*m[i]
            + (-2*t**3 + 3*t**2)*yp[i+1] + (t**3 - t**2)*h[i]*m[i+1])

def _schwarz_k(h, A, ratio):
    """ Coefficients k1, k2 of Schwarz's formula, IEEE 80 Figure 25.

        Linear equations of curves A (h = 0), B (h = sqrt(A)/10) and
        C (h = sqrt(A)/6), interpolated linearly in h and held at curve C
        for deeper grids. ratio = length-to-width ratio of the grid.
    """
    ratio = max(ratio, 1/ratio)
    ka = (-0.04*ratio + 1.41, 0.15*ratio + 5.50)
    kb = (-0.05*ratio + 1.20, 0.10*ratio + 4.68)
    kc = (-0.05*ratio + 1.13, -0.05*ratio + 4.40)  # k2 as printed
    hb, hc = sqrt(A)/10, sqrt(A)/6
    if h <= hb:
        f, k0, k1 = h/hb, ka, kb
    elif h <= hc:
        f, k0, k1 = (h - hb)/(hc - hb), kb, kc
    else:
        return kc
    return tuple(x0 + (x1 - x0)*f for x0, x1 in zip(k0, k1))

def resistance_grid_schwarz(rho, A, Lc, h, d, Lr=0, nR=0, d_r=None,
                            ratio=1.0, k1=None, k2=None):
    """ Grid resistance, with or without rods, by Schwarz's equations,
        IEEE 80 Eqs. (53)-(56)

        rho: resistivity (ohm-m)
        A: area covered by the grid (m^2)
        Lc: total length of grid conductors (m)
        h: grid depth (m); h = 0 for conductors on the surface
        d: grid conductor diameter (m)
        Lr: length of each rod (m)
        nR: number of rods in area A
        d_r: rod diameter (m), required when nR > 0
        ratio: length-to-width ratio of the grid, for k1 and k2
        k1, k2: override the coefficients read from IEEE 80 Figure 25
    """
    if k1 is None or k2 is None:
        k1_fig, k2_fig = _schwarz_k(h, A, ratio)
        k1 = k1_fig if k1 is None else k1
        k2 = k2_fig if k2 is None else k2
    a = d/2
    a_ = sqrt(a*2*h) if h > 0 else a
    R1 = rho/(pi*Lc)*(log(2*Lc/a_) + k1*Lc/sqrt(A) - k2)  # Eq. (54)
    if not nR:
        return R1
    if d_r is None:
        raise ValueError('d_r (rod diameter) is required when nR > 0')
    b = d_r/2
    R2 = rho/(2*pi*nR*Lr)*(log(4*Lr/b) - 1
                          + 2*k1*Lr/sqrt(A)*(sqrt(nR) - 1)**2)  # Eq. (55)
    Rm = rho/(pi*Lc)*(log(2*Lc/Lr) + k1*Lc/sqrt(A) - k2 + 1)  # Eq. (56)
    return (R1*R2 - Rm**2)/(R1 + R2 - 2*Rm)  # Eq. (53)

def resistance_grid_with_rods(rho, A, L_E, L_R, N, S, d, w, b=None,
                              method='IEEE80', h=0.5, ratio=1.0):
    """ Return grid resistance with earth rods as per ENA EREC S34

        rho: resistivity (ohm-m)
        A: area occupied by the ground grid (m^2)
        L_E: length of horizontal electrode (m)
        L_R: length of vertical rod electrode (m)
        N: total number of rods
        S: seperation between rods (m)
        d: diameter of rod electrode (m)
        w: width of tape (m); used as b = w/pi when b is not given
        b: equivalent diameter of the grid conductor (m) in R12. Overrides w.
           S34 Appendix A and the worked examples (6.1.1, 6.5.1) use the
           conductor diameter (b = d for a round conductor; for a tape,
           b = perimeter/pi as in Formula P1). Appendix B.1.7 prints
           b = w/pi, which is the default.

        method: 'IEEE80' - Schwarz's equations, IEEE 80 Eqs. (53)-(56),
                           via resistance_grid_schwarz (default). Uses b as
                           the grid conductor diameter, h and ratio; S is
                           not used.
                'S34'    - ENA EREC S34 Formulae R4-R6 (below)
        h: grid depth (m), 'IEEE80' only
        ratio: grid length-to-width ratio, 'IEEE80' only

        Factor k is interpolated from ENA EREC S34 Figure B.1, which covers
        0-72 rods; for N > 72, k is held at the chart end value (9.2).
    """
    if b is None:
        b = w/pi
    if method == 'IEEE80':
        return resistance_grid_schwarz(rho, A, L_E, h, b, L_R, N, d, ratio)
    elif method != 'S34':
        raise ValueError("method must be 'IEEE80' or 'S34'")
    N_max = _S34_FIG_B1_K[-1, 0]
    if N > N_max:
        warnings.warn('N = {} is beyond ENA EREC S34 Figure B.1 (0-{:g} rods);'
                      ' factor k held at {:g}'.format(N, N_max,
                                                     _S34_FIG_B1_K[-1, 1]))
    k = _pchip(min(N, N_max), _S34_FIG_B1_K[:,0], _S34_FIG_B1_K[:,1])

    r = sqrt(A/pi)
    R1 = rho/(4*r) + rho/L_E
    
    R_R = rho/(2*pi*L_R)*(log(8*L_R/d)-1)
    alpha = rho/(2*pi*R_R*S)
    R2 = R_R*(1+k*alpha)/N
    
    R12 = R1 - rho/(pi*L_E)*(log(L_R/b)-1)
    
    R_E = (R1*R2 - R12**2)/(R1 + R2 - 2*R12)
    return R_E

## Touch & step potential fucntions

def _c_s(rho, rho_s, h_s):
    """ Surface layer derating factor, IEEE 80 Eq. (27) """
    return 1 - 0.09*(1-rho/rho_s)/(2*h_s+0.09)

def e_step_50(rho, rho_s, h_s, t_s):
    """ Tolerable step voltage, 50 kg body, as per IEEE 80 Eq. (29)

        rho: resistivity (ohm-m)
        rho_s: resistivity of surface layer (ohm-m)
        h_s = thickness of surface layer (m)
        t_s = shock duration (s)
    """
    return (1000 + 6*_c_s(rho, rho_s, h_s)*rho_s)*0.116/sqrt(t_s)

def e_touch_50(rho, rho_s, h_s, t_s):
    """ Tolerable touch voltage, 50 kg body, as per IEEE 80 Eq. (32)

        rho: resistivity (ohm-m)
        rho_s: resistivity of surface layer (ohm-m)
        h_s = thickness of surface layer (m)
        t_s = shock duration (s)
    """
    return (1000 + 1.5*_c_s(rho, rho_s, h_s)*rho_s)*0.116/sqrt(t_s)

def e_step_70(rho, rho_s, h_s, t_s):
    """ Step potential calculation as per IEEE 80
    
        rho: resistivity (ohm-m)
        rho_s: resistivity of surface layer (ohm-m)
        h_s = thickness of surface layer (m)
        t_s = shock duratioin (s)
    """
    E_step_70 = (1000 + 6*_c_s(rho, rho_s, h_s)*rho_s)*0.157/sqrt(t_s)
    return E_step_70
    
def e_touch_70(rho, rho_s, h_s, t_s):
    """ Touch potential calculation as per IEEE 80
    
        rho: resistivity (ohm-m)
        rho_s: resistivity of surface layer (ohm-m)
        h_s = thickness of surface layer (m)
        t_s = shock duratioin (s)
    """
    E_touch_70 = (1000 + 1.5*_c_s(rho, rho_s, h_s)*rho_s)*0.157/sqrt(t_s)
    return E_touch_70
    
def e_mesh_step(rho, Lc, Lp, A, Lx, Ly, D, Lr, Nr, d, h, Ig, Dm=None,
                rods_on_perimeter=True):
    """ Mesh and step voltage as per IEEE 80 Eqs. (80)-(94), for square,
        rectangular, L-shaped and other irregular grids

        Parameters:
            rho: resistivity (ohm-m)
            Lc: total length of horizontal grid conductor (m)
            Lp: peripheral length of the grid (m)
            A: area of the grid (m^2)
            Lx: maximum length of the grid in the x direction (m)
            Ly: maximum length of the grid in the y direction (m)
            D: spacing between parallel conductors (m)
            Lr: length of each earth rod (m)
            Nr: number of earth rods
            d: diameter of the grid conductors (m)
            h: grid burial depth (m)
            Ig: maximum grid current (A)
            Dm: maximum distance between any two points on the grid (m);
                defaults to sqrt(Lx^2 + Ly^2), i.e. n_d = 1 (square,
                rectangular and L-shaped grids)
            rods_on_perimeter: True for rods in the corners and along the
                perimeter (K_ii = 1, L_M from Eq. (91)); False for no rods
                or a few rods inside the grid only (K_ii from Eq. (82),
                L_M from Eq. (90))
        Return:
            Em: mesh voltage (V)
            Es: step voltage (V)
    """
    L_R = Lr*Nr  # Total length of all earth rods (m)
    h0 = 1  # Grid reference depth (m)
    if Dm is None:
        Dm = sqrt(Lx**2 + Ly**2)

    # Grid shape components, Eqs. (84)-(88). Each reduces to 1 for the
    # shapes where IEEE 80 sets it to 1.
    n_a = 2*Lc/Lp
    n_b = sqrt(Lp/(4*sqrt(A)))
    n_c = (Lx*Ly/A)**(0.7*A/(Lx*Ly))
    n_d = Dm/sqrt(Lx**2 + Ly**2)
    n = n_a*n_b*n_c*n_d

    Kh = sqrt(1+h/h0)
    perimeter_rods = Nr and rods_on_perimeter
    if perimeter_rods:
        Kii = 1
    else:
        Kii = 1/(2*n)**(2/n)

    Ki = 0.644 + 0.148*n
    Km = 1/(2*pi)*( log(D**2/(16*h*d) + (D+2*h)**2/(8*D*d) - h/(4*d))  \
                    + Kii/Kh*log(8/(pi*(2*n-1))) )
    Ks = 1/(pi)*( 1/(2*h) + 1/(D+h) + 1/D*(1-0.5**(n-2)) )

    if perimeter_rods:
        L_M = Lc + (1.55 + 1.22*(Lr/sqrt(Lx**2+Ly**2)))*L_R  # Eq. (91)
    else:
        L_M = Lc + L_R  # Eq. (90)
    Em = rho*Km*Ki*Ig/L_M
    Es = rho*Ks*Ki*Ig/(0.75*Lc + 0.85*L_R)

    return Em, Es

def e_mesh_step_grid(rho, Lx, Ly, Lr, Nx, Ny, Nr, d, h, Ig,
                     rods_on_perimeter=True):
    """ Mesh and step voltage of a rectangular grid as per IEEE 80

        Parameters:
            rho: resistivity (ohm-m)
            Lx: maximum length of the grid in the x direction (m)
            Ly: maximum length of the grid in the y direction (m)
            Lr: average earth rod length (m)
            Nx: number of grid conductors in x direction
            Ny: number of grid conductors in y direction
            Nr: number of earth rods
            d: diameter of the earth conductors (m)
            h: grid burial depth (m)
            Ig: maximum grid current (A)
            rods_on_perimeter: see e_mesh_step
        Return:
            Em: mesh voltage (V)
            Es: step voltage (V)
    """

    # Calculate geometric parameters
    A = Lx*Ly  # Area of grid
    Lc = Lx*Nx + Ly*Ny  # Total length of horizontal conductor in the grid (m)
    Lp = (Lx + Ly)*2  # Length of perimeter conductor (m)
    D = ( (Lx/(Ny-1)) + (Ly/(Nx-1)) )/2  # Spacing between parallel conductors
                                         # in the mesh (m)
    return e_mesh_step(rho, Lc, Lp, A, Lx, Ly, D, Lr, Nr, d, h, Ig,
                       rods_on_perimeter=rods_on_perimeter)

## Surface potential functions (ENA EREC S34 Appendix B.3)

def _s34_ke(h, d, D, n_A, n_B):
    """ Factor k_e of ENA EREC S34 Formula P1 """
    n = sqrt(n_A*n_B)
    return 1/pi*(0.5*log(h/d) + 1/(2*h) + 1/(0.5 + D) + 1/D*(1 - 0.5**(n-2)))

def _s34_kd(L_T, L_p):
    """ Factor k_d of ENA EREC S34 Formula P1 """
    return 0.7 + 0.3*L_T/L_p

def e_touch_external(rho, I_E, L_T, L_p, h, d, D, n_A, n_B):
    """ External touch potential 1 m beyond the edge of the grid electrode,
        ENA EREC S34 Formula P1

        rho: resistivity (ohm-m)
        I_E: current passing to ground through the electrode (A)
        L_T: total buried conductor length including connected rods (m)
        L_p: perimeter conductor length including connected rods (m)
        h: grid depth (m)
        d: equivalent conductor diameter = perimeter of conductor/pi (m)
        D: average spacing between parallel grid conductors (m)
        n_A, n_B: number of parallel grid conductors in each direction
    """
    return _s34_ke(h, d, D, n_A, n_B)*_s34_kd(L_T, L_p)*rho*I_E/L_T

def e_touch_fence(rho, I_E, L_T, L_p, h, d, D, n_A, n_B):
    """ External touch potential at a separately earthed fence 2 m from the
        grid electrode, ENA EREC S34 Formula P2 (k_f = 0.26 k_e)

        Parameters as e_touch_external. The divisor is L_T, as in worked
        example 6.1.5 (169 V) and as implied by "k_f is applied in place of
        k_e"; Formula P2 as printed divides by L_p.
    """
    return 0.26*e_touch_external(rho, I_E, L_T, L_p, h, d, D, n_A, n_B)

def e_touch_fence_peripheral(rho, I_E, L_T, L_p, h, d, S):
    """ External touch potential at a fence with a buried peripheral
        conductor 1 m outside it, ENA EREC S34 Formula P3, as printed:
        k_fe = 1/2 ln(h/d) - 1/4 ln((S^2 + 0.5^2)^2) + 1/4 ln(S^4 + S^2)

        rho, I_E, L_T, L_p, h, d: as e_touch_external
        S: distance between the outermost grid conductor and the next
           nearest parallel conductor (m)

        S34 has no worked example for P3, so it is not checked against a
        published value. The divisor is L_T, as for e_touch_fence.
    """
    k_fe = 0.5*log(h/d) - 0.25*log((S**2 + 0.5**2)**2) + 0.25*log(S**4 + S**2)
    return k_fe*_s34_kd(L_T, L_p)*rho*I_E/L_T

def e_step_external(rho, I_E, R_E, x):
    """ Step potential (1 m step) on the outside edge of a grid,
        ENA EREC S34 Formula P5

        rho: resistivity (ohm-m)
        I_E: electrode current (A)
        R_E: electrode resistance (ohm)
        x: distance from the centre of the grid (m), x > r = rho/(4 R_E)
    """
    r = rho/(4*R_E)
    return rho*I_E/(2*pi*r)*(asin(r/x) - asin(r/(x + 1)))

def surface_potential_hemisphere(rho, I, x):
    """ Surface potential at distance x (m) from a hemisphere electrode,
        ENA EREC S34 Formula P6.1
    """
    return rho*I/(2*pi*x)

def surface_potential_rod(rho, I, L_R, x):
    """ Surface potential at distance x (m) from a vertical rod of length
        L_R (m), ENA EREC S34 Formula P6.2
    """
    return rho*I/(2*pi*L_R)*log(L_R/x + sqrt(1 + L_R**2/x**2))

def surface_potential_grid(rho, I, R_E, x):
    """ Surface potential at distance x (m) from the centre of a buried grid
        of resistance R_E (ohm), ENA EREC S34 Formula P6.3; x > rho/(4 R_E)
    """
    r = rho/(4*R_E)
    return rho*I/(2*pi*r)*asin(r/x)

def contour_distance(A, V_x, U_E):
    """ Distance (m) from the edge of a grid to the surface potential contour
        V_x (V), ENA EREC S34 Formula P7

        A: grid area (m^2)
        V_x: contour potential (V), V_x < U_E
        U_E: earth potential rise (V)
    """
    if V_x >= U_E:
        raise ValueError('V_x must be lower than U_E')
    return sqrt(A/pi)*(1/sin(V_x*pi/(2*U_E)) - 1)

## Permissible touch and step potentials (ENA TS 41-24 Tables 1 and 2)

_TS4124_TIMES = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                 1.1, 1.2, 1.3, 1.4, 1.5, 2.0, 3.0, 5.0, 10.0)
_TS4124_TOUCH = {
    'bare_feet': (521, 462, 407, 313, 231, 166, 128, 106, 92, 84, 80, 76, 73,
                  71, 69, 67, 63, 60, 58, 57),
    'shoes_soil': (2070, 1808, 1570, 1179, 837, 578, 420, 332, 281, 250, 233,
                   219, 209, 200, 193, 188, 173, 162, 156, 153),
    'shoes_chippings_75': (2341, 2043, 1773, 1331, 944, 650, 471, 371, 314,
                           279, 259, 244, 232, 223, 215, 209, 192, 180, 173,
                           170),
    'shoes_chippings_150': (2728, 2379, 2064, 1548, 1095, 753, 544, 428, 361,
                            321, 298, 280, 266, 255, 246, 239, 220, 205, 198,
                            194),
    'hand_to_hand': (1114, 968, 836, 639, 484, 368, 276, 221, 191, 172, 161,
                     152, 146, 141, 137, 134, 125, 119, 115, 114),
}
_TS4124_STEP = {
    'bare_feet': (22753, 19763, 17077, 12715, 8905, 6044, 4290, 3320, 2770,
                  2434, 2249, 2098, 1992, 1897, 1823, 1771, 1616, 1503, 1442,
                  1412),
    'shoes_soil': (inf,)*8 + (21608, 19067, 17571, 16460, 15575, 14839,
                              14267, 13826, 12629, 11727, 11250, 11012),
    'shoes_chippings_75': (inf,)*8 + (24906, 21976, 20253, 18971, 17951,
                                      17103, 16445, 15936, 14557, 13517,
                                      12967, 12692),
    'shoes_chippings_150': (inf,)*10 + (24083, 22559, 21347, 20338, 19555,
                                        18951, 17311, 16074, 15420, 15092),
}

def _ts4124_lookup(table, t, surface, interpolate):
    if surface not in table:
        raise ValueError('surface must be one of ' + ', '.join(table))
    values = table[surface]
    times = _TS4124_TIMES
    if t <= 0:
        raise ValueError('t must be positive')
    if t < times[0]:
        warnings.warn('t = {} s is below the shortest tabulated time ({} s);'
                      ' the {} s value is returned'.format(t, times[0],
                                                           times[0]))
        return float(values[0])
    if t >= times[-1]:
        return float(values[-1])
    i = int(np.searchsorted(times, t, side='right'))  # times[i-1] <= t < times[i]
    if t == times[i-1]:
        return float(values[i-1])
    if interpolate == 'conservative':
        return float(values[i])  # next longer time, lower limit
    elif interpolate == 'linear':
        v0, v1 = values[i-1], values[i]
        if v0 == inf:
            return inf
        return float(v0 + (v1 - v0)*(t - times[i-1])/(times[i] - times[i-1]))
    raise ValueError("interpolate must be 'conservative' or 'linear'")

def touch_limit_ts4124(t, surface='shoes_soil',
                       interpolate='conservative'):
    """ Permissible touch potential (V), ENA TS 41-24 Table 1

        t: fault clearance time (s)
        surface: 'bare_feet', 'shoes_soil' (shoes on soil or outdoor
            concrete, default), 'shoes_chippings_75', 'shoes_chippings_150' (or dry
            concrete), 'hand_to_hand'
        interpolate: between tabulated times, 'conservative' returns the
            value at the next longer tabulated time; 'linear' interpolates
            linearly. Times of 10 s or more return the >= 10 s value.
    """
    return _ts4124_lookup(_TS4124_TOUCH, t, surface, interpolate)

def step_limit_ts4124(t, surface='shoes_soil',
                      interpolate='conservative'):
    """ Permissible step potential (V), ENA TS 41-24 Table 2

        t, interpolate: as touch_limit_ts4124
        surface: 'bare_feet', 'shoes_soil', 'shoes_chippings_75',
            'shoes_chippings_150'

        Returns math.inf where the table states the limit cannot
        foreseeably be exceeded (25 kV or greater).
    """
    return _ts4124_lookup(_TS4124_STEP, t, surface, interpolate)

## Permissible touch voltage (IS 3043:2026 Table 2, IS/IEC 61936-1)

# The value for 10 s is not in the table. It is calculated in the same way, see
# touch_limit_is3043()
_IS3043_TIMES = (0.1, 0.2, 0.5, 1.0, 3.0, 10.0)
_IS3043_TOUCH = (478, 428, 199, 104, 77, 75)

def touch_limit_is3043(t, interpolate='conservative'):
    """ Permissible touch voltage U_Tp (V), IS 3043:2026 Table 2

        The table is calculated as per IS/IEC 61936-1 from the body current and
        body impedance of IS/IEC 60479-1:
            curve c2 for the body current,
            body impedance not exceeded by 50 % of the population,
            body factor 0.75 and heart-current factor 1.0
        The resistance of shoes and of the ground surface is not included. The
        limit is a voltage across the body. The voltages calculated by Network
        are those without a person, which are higher, so comparing them with
        this limit is on the safe side. The standard gives no limit for the
        step voltage.

        t: fault duration (s)
        interpolate: between the times of the table, 'conservative' returns the
            value at the next longer time; 'log' interpolates linearly in
            log(t) and log(U_Tp). Times of 10 s or more return 75 V. Times 
            below 0.1 s return the value for 0.1 s.
    """
    times = _IS3043_TIMES
    values = _IS3043_TOUCH
    if interpolate not in ('conservative', 'log'):
        raise ValueError("interpolate must be 'conservative' or 'log'")
    if t <= 0:
        raise ValueError('t must be positive')
    if t < times[0]:
        warnings.warn('t = {} s is below the shortest tabulated time ({} s);'
                      ' the {} s value is returned'.format(t, times[0],
                                                           times[0]))
        return float(values[0])
    if interpolate == 'log':
        return float(np.exp(np.interp(log(t), np.log(times), np.log(values))))
    # First time of the table which is not shorter than t
    i = min(int(np.searchsorted(times, t)), len(times) - 1)
    return float(values[i])

## Fault current functions

def fault_current(Un, c, Z):
    """ Fault current calculation as per IEC-60909
    
        Un: Nominal line-line voltage (V)
        c: Voltage factor
        Z: Complex impedence
    """
    return c*Un/(sqrt(3)*abs(Z))

def max_current_density(rho, t, method='S34'):
    """ Electrode maximum current density

        rho: resistivity (ohm-m) of the material at the surface: the soil, or the
             backfill or concrete at the metal inside it
        t: Loading time (s)
        method: 'S34'     - ENA EREC S34 Formula C2, 1e3 sqrt(57.7/(rho t)),
                            as used for ENA TS 41-24 Table 8 (default)
                'IEEE142' - IEEE Std 142-2007 Eq. (4.2), I = 1140 d/sqrt(rho t)
                            A per metre of rod (d in mm, rho in ohm-cm),
                            divided by the rod surface area per metre
                            (pi d/1000 m^2): 1.14e5/pi / sqrt(rho t)
                            = 3.63e4/sqrt(rho t), rho in ohm-m.
                            Eq. (4.2) is stated for rods, to prevent
                            smoking electrodes; it is about 4.8 times the
                            'S34' and 'IS3043' limits.
                'IS3043'  - IS 3043:2018 clause 15.3 b),
                            7.57e3/sqrt(rho t) (0.34 % below 'S34')
        return (A/m2)
    """
    if method == 'IEEE142':
        return 1.14e5/pi/sqrt(rho*t)
    elif method == 'IS3043':
        return 7.57e3/sqrt(rho*t)
    elif method == 'S34':
        return 1e3*sqrt(57.7/(rho*t))
    raise ValueError("method must be 'IEEE142', 'S34' or 'IS3043'")

def max_current_concrete(rho, R, conductivity=None, temp_rise=None):
    """ Highest current of an electrode in concrete, for a long duration
    
        A higher current can turn the moisture in the concrete into steam and
        split it. IEEE 80-2000 clause 14.6 gives two ways to find the current:
        
            Figure 26: Used if only rho and R are given. The voltage I*R read
                       from its lines is 37 to 48 times sqrt(rho). 36 is used
                       here, so that the result is below all lines. The figure
                       is for soil of 10 to 750 ohm-m.
            Eq. (57):  Used if conductivity and temp_rise are given.
                       I = 1.4/R * sqrt(2*conductivity*rho*temp_rise)
                       
        The two do not agree. For usual soils Eq. (57) gives a half or less of
        the current of Figure 26, so it is the safer one. 
        
        The time of the fault is not part of either. IEEE 80 calls it a short
        time current, but it is 1.4 times the current that can flow for an
        unlimited time. So it is very strict for a fault which is cleared within
        seconds. For such a fault use max_current_density() at the metal, with the 
        resistivity of the concrete.
        IEEE 80 calls a margin of 20 to 25 % below this current reasonable.
    
        rho: resistivity of the soil (ohm-m)
        R: resistance of this electrode alone, with its concrete (ohm)
        conductivity: Thermal conductivity of the soil (W/(m degC))
        temp_rise: Rise from the soil temperature to the highest temperature at 
                   which the moisture does not evaporate suddenly (degC)
        return (A)
    """
    if (conductivity is None) != (temp_rise is None):
        raise ValueError('conductivity and temp_rise are both required')
    if conductivity is None:
        voltage = 36*sqrt(rho)
    else:
        voltage = 1.4*sqrt(2*conductivity*rho*temp_rise)
    return voltage/R

def current_ratio(rho, R, C, Un, A, L):
    """ Current ratio by C factor method as per ENA EREC S34
    
        rho: resistivity (ohm-m)
        R: combined sorce and destination resistance
        C: C factor
        Un: System voltage (kV)
        A: Cross sectional area (mm2)
        L: Cable length (km)
    """
    return C/(A+9*Un) / sqrt((C/(A+9*Un) + R/L)**2 + 0.6*(rho/(A*Un))**0.1)

# Convinience functions

def _import_pyplot():
    """ Load Matplotlib. Only the plots need it, so it is not loaded before """
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError('The plots need Matplotlib. Install it with: '
                          'python3 -m pip install matplotlib') from error
    return plt

def resistance_parallel(*res):
    """ Return effective of parallel resistances """
    R = 0
    for r in res:
        R += r**-1
    return R**-1
    
def rectangle(loc, x_l, y_l):
    """ Return a rectangular polygon
        loc: (x,y) coordinates of start location
        x_l: length of rectangle along x
        y_l: width of rectangle along y
    """
    
    x,y = loc
    return ((x,y), (x+x_l, y), (x+x_l, y+y_l), (x, y+y_l), (x,y))

def trench_radius(width, height):
    """ Radius of a round backfill with the same area as a rectangular trench
        Use it as backfill_radius of a strip. It is slightly on the safe side: 
        no shape of the same area has a higher resistance than the round one.
        
        width, height: Size of the backfilled part of the trench (m)
    """
    return sqrt(width*height/pi)

def points_in_polygon(points, polygon, tol=1e-9):
    """ Find which points are inside a polygon or on its edge

        points: array (m, 2) of points
        polygon: corner points of the polygon, closed or not
        Returns: boolean array (m)
    """
    points = np.asarray(points, dtype=float)[:, :2]
    corners = np.asarray(polygon, dtype=float)[:, :2]
    if np.allclose(corners[0], corners[-1]):
        corners = corners[:-1]
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    edge = np.zeros(len(points), dtype=bool)
    for (x0, y0), (x1, y1) in zip(corners, np.roll(corners, -1, axis=0)):
        # Points on the edge: no distance to the line, between its ends
        dx, dy = x1 - x0, y1 - y0
        length = np.hypot(dx, dy)
        if length <= tol:
            continue
        along = ((x - x0)*dx + (y - y0)*dy)/length
        across = ((x - x0)*dy - (y - y0)*dx)/length
        edge |= (np.abs(across) <= tol) & (along >= -tol) & (along <= length + tol)
        # Ray to the right: each crossing changes inside and outside
        if y0 != y1:
            crosses = (y0 > y) != (y1 > y)
            inside ^= crosses & (x < x0 + (y - y0)*dx/dy)
    return inside | edge


## SOIL


# The series of images is stopped when the rest is about this small. The effect
# on resistances and potentials was below 0.1 % in the networks checked.
IMAGE_TOLERANCE = 1e-4


class Soil:
    """ Uniform soil, or soil with two layers """
    
    def __init__(self, rho, rho_lower=None, layer_depth=None):
        """ rho: Resistivity. With two layers this is the upper one (ohm-m)
            rho_lower: Resistivity of the lower layer (ohm-m). 
                       None: uniform soil
            layer_depth: Depth of the upper layer (m)
        """
        if (rho_lower is None) != (layer_depth is None):
            raise ValueError('rho_lower and layer_depth are both required')
        if rho_lower is not None and min(rho, rho_lower, layer_depth) <= 0:
            raise ValueError('Resistivities and layer_depth must be positive')
        self.rho = rho
        self.rho_lower = rho_lower
        self.layer_depth = layer_depth
        
    def __eq__(self, soil):
        """ Two soils are equal if they have the same layers """
        if not isinstance(soil, Soil):
            return NotImplemented
        return (self.rho, self.rho_lower, self.layer_depth) \
               == (soil.rho, soil.rho_lower, soil.layer_depth)
        
    def layer_of(self, z):
        """ Find the layer in which points are
        
            z: z coordinate of one point, or an array for many points
            Returns: 'upper' or 'lower' for each point. Uniform soil: 'upper'
        """
        if self.layer_depth is None:
            return np.full(np.shape(z), 'upper')
        return np.where(np.asarray(z) < -self.layer_depth, 'lower', 'upper')
        
    def images(self, source_layer, point_layer):
        """ Find the images of an element
    
            The formula for the potential of an element is for soil without any
            limits. Real soil ends at the surface, and changes where the layers meet
            (the boundary). Copies of the element, called images, are added to
            include the effect of both. They are chosen so that
        
                1. no current passes the ground surface,
                2. the potential is the same on both sides of the boundary,
                3. the current passing the boundary is the same on both sides.
            
            For a current which arrives at the boundary from above, the part
        
                K = (rho_lower - rho)/(rho_lower + rho)
            
            is turned back. K is negative if the lower layer conducts better. For a
            current from below the part is -K. At the surface all is turned back.
        
            Current in the upper layer thus goes up and down between the surface and
            the boundary. Each round trip gives images which are 2*depth further
            away and weaker by the factor K. For an element E in the upper layer, 
            and a point in the same layer:
        
                     E' K    mirror image, moved up by 2*depth
                     E K     image, moved up by 2*depth
                     E'      mirror image in the surface
                ------------ surface
                     E       element
                ------------ boundary
                     E' K    mirror image, moved down by 2*depth. This is also the 
                             mirror image of E in the boundary.
                     E K     image, moved down by 2*depth
                 
            and so on in both directions with K**2, K**3 ...
        
            The images depend on the layer of the point also. They stand for what
            happens outside that layer, so none of them may lie inside it.
        
            source_layer: Layer of the element, 'upper' or 'lower'
            point_layer: Layer in which the potential is required, 'upper' or 
                         'lower'
            Returns: List with (weight, mirror, shift) for each image
                weight: Factor for the potential of the element in uniform soil 
                        with the resistivity of the upper layer
                mirror: False: Copy of the element
                        True: Copy of its mirror image in the ground surface
                shift: Distance by which this copy is moved up (m). Negative: down
        """
        for layer in (source_layer, point_layer):
            if layer not in ('upper', 'lower'):
                raise ValueError("A layer must be 'upper' or 'lower'")
                
        if self.layer_depth is None:
            # Uniform soil: the element and its mirror image in the surface
            return [(1, False, 0), (1, True, 0)]
        
        depth = self.layer_depth
        K = (self.rho_lower - self.rho)/(self.rho_lower + self.rho)
    
        # Number of round trips. Stop when all further ones together are small.
        n_trips = 1
        while abs(K)**n_trips/(n_trips*(1 - abs(K))) > IMAGE_TOLERANCE:
            n_trips += 1
        
        images = []
        if source_layer == 'upper' and point_layer == 'upper':
            # Case 1: Both in the upper layer, see the sketch above
            # n = 0 is the element and its mirror image, as in uniform soil.
            # Positive n are the images above, and negative n the ones below.
            for n in range(-n_trips, n_trips+1):
                images.append((K**abs(n), False, 2*n*depth))
                images.append((K**abs(n), True, 2*n*depth))
        elif source_layer != point_layer:
            # Case 2: In different layers
            # The current has to pass the boundary once. Conditions 2 and 3 give the
            # factor 1 + K for this, and it is the same in both directions.
            # For a point in the lower layer all images are above. For a point in 
            # the upper layer the copies are below and the mirror images above.
            side = -1 if source_layer == 'lower' else 1
            for n in range(0, n_trips+1):
                images.append(((1 + K)*K**n, False, side*2*n*depth))
                images.append(((1 + K)*K**n, True, 2*n*depth))
        else:
            # Case 3: Both in the lower layer
            # The weights are for soil of the upper layer, so correct for rho_lower
            ratio = self.rho_lower/self.rho
            # The element, and its mirror image in the boundary for the part -K
            # which is turned back there
            images.append((ratio, False, 0))
            images.append((-ratio*K, True, -2*depth))
            # The rest goes into the upper layer, up to the surface and back again.
            # It passes the boundary twice, with the factors 1 + K and 1 - K.
            for n in range(0, n_trips+1):
                images.append((ratio*(1 + K)*(1 - K)*K**n, True, 2*n*depth))
        return images
        
    def predict_measurements(self, spacing):
        """ Find the apparent resistivity which a measurement with four pins 
            would give in this soil, see apparent_resistivity()
            
            The depth of the pins is left out: each pin is taken as a point at
            the surface. This is close if the spacing is at least 10 times the
            depth of the pins.
            
            spacing: Distance between adjacent pins (m), a number or an array
            Returns: Apparent resistivity (ohm-m)
        """
        a = np.asarray(spacing, dtype=float)
        
        # The pins are at the surface, so they are in the upper layer. The images
        # are straight above and below each pin, at the distance shift.
        images = self.images(source_layer='upper', point_layer='upper')
        weight, mirror, shift = np.array(images).T
        
        def potential(distance):
            """ Potential at the surface when a pin gives off 1 A """
            D = np.sqrt(distance[..., np.newaxis]**2 + shift**2)
            return self.rho/(4*pi)*np.sum(weight/D, axis=-1)
            
        # Current enters at one outer pin and leaves at the other one. Each inner
        # pin is at distance a from one of them and 2*a from the other one, so
        # its potential is V(a) - V(2*a). The other inner pin has the same value
        # with the opposite sign.
        resistance = 2*(potential(a) - potential(2*a))
        return apparent_resistivity(spacing=a, resistance=resistance)
        
    @classmethod
    def from_measurements(cls, spacing, resistivity):
        """ Find the soil with two layers that fits measurements with four pins
        
            Many soils are tried. For each one the expected measurements are
            calculated, and the soil with the smallest differences is used. 
            Check the result by comparing predict_measurements() with the
            measurements.
            
            spacing: Distances between adjacent pins (m), at least 3
            resistivity: Apparent resistivity for each spacing (ohm-m), see
                         apparent_resistivity()
            Returns: Soil
        """
        spacing = np.array(spacing, dtype=float)
        resistivity = np.array(resistivity, dtype=float)
        if spacing.ndim != 1 or spacing.shape != resistivity.shape:
            raise ValueError('One resistivity is required for each spacing')
        if len(np.unique(spacing)) < 3:
            raise ValueError('At least 3 different spacings are required')
        if np.any(spacing <= 0) or np.any(resistivity <= 0):
            raise ValueError('Spacings and resistivities must be positive')
            
        # A soil has three unknown values: both resistivities and the depth. Only
        # two are searched, the ratio of the resistivities and the depth. The
        # resistivity of the upper layer only scales all the measurements, so 
        # try_soil() calculates it directly.
        #
        # The search uses logarithms of all values. A step then changes a value
        # by the same percentage, whether it is small or large.
        
        def try_soil(log_ratio, log_depth):
            """ Compare a soil with the measurements
            
                log_ratio: Logarithm of rho_lower/rho
                log_depth: Logarithm of the depth of the upper layer
                Returns: (error, soil)
            """
            ratio = float(np.exp(log_ratio))
            depth = float(np.exp(log_depth))
            # Expected measurements if the upper layer had 1 ohm-m
            unit_soil = cls(rho=1, rho_lower=ratio, layer_depth=depth)
            expected = unit_soil.predict_measurements(spacing=spacing)
            # The average of measured/expected gives the upper resistivity
            log_scale = np.log(resistivity/expected)
            rho = float(np.exp(np.mean(log_scale)))
            # What is left are the differences which scaling cannot remove
            error = np.sum((log_scale - np.mean(log_scale))**2)
            return error, cls(rho=rho, rho_lower=rho*ratio, layer_depth=depth)
            
        # Step 1: Set the limits of the search, as [ratio, depth]
        # The depth is from half of the smallest spacing to the largest spacing.
        # Layers outside this range have little effect on the measurements.
        low = np.log([1/100, np.min(spacing)/2])
        high = np.log([100, np.max(spacing)])
        
        # Start with the complete range
        centre = (low + high)/2
        half_range = (high - low)/2
        best_error = inf
        for search_round in range(20):
            # Step 2: Divide the range into a table of 15 x 15 soils. The range
            # must not go outside the limits.
            start = np.maximum(centre - half_range, low)
            end = np.minimum(centre + half_range, high)
            log_ratios = np.linspace(start[0], end[0], 15)
            log_depths = np.linspace(start[1], end[1], 15)
            
            # Step 3: Try each soil of the table and keep the best one so far
            for log_ratio in log_ratios:
                for log_depth in log_depths:
                    error, soil = try_soil(log_ratio, log_depth)
                    if error < best_error:
                        best_error = error
                        best_soil = soil
                        centre = np.array([log_ratio, log_depth])
                        
            # Step 4: Search again around the best soil, in half of the range.
            # After 20 rounds the range is about a million times smaller. Halving
            # is slow enough not to lose the best soil between two points of the 
            # table.
            half_range = half_range/2
            
        # Step 5: If the best soil is at a limit, the real one may be outside
        if np.any(np.isclose(centre, low)) or np.any(np.isclose(centre, high)):
            warnings.warn('The measurements do not show two layers clearly. Check '
                          'the result, or measure with more spacings',
                          stacklevel=2)
        return best_soil

    def plot_measurements(self, spacing, resistivity, 
                          title='Soil measurements', show=True):
        """ Plot measurements with four pins together with the curve expected
            for this soil. The points must be close to the curve, otherwise this
            soil does not describe the measurements well.
            
            spacing: Distances between adjacent pins (m)
            resistivity: Apparent resistivity for each spacing (ohm-m), see
                         apparent_resistivity()
            title: Display title
            show: True: Display the plot now. False: Only draw it, so that it 
                  can be changed or saved first
            Returns: Matplotlib axes of the plot
        """
        plt = _import_pyplot()
        ax = plt.figure().add_subplot()
        
        # Draw the curve a little beyond the measurements on both sides
        curve = np.geomspace(np.min(spacing)/1.5, np.max(spacing)*1.5, 100)
        if self.layer_depth is None:
            label = 'Soil: %.3g ohm-m' % self.rho
        else:
            label = 'Soil: %.3g ohm-m down to %.3g m, %.3g ohm-m below' \
                    % (self.rho, self.layer_depth, self.rho_lower)
        ax.plot(curve, self.predict_measurements(spacing=curve), 
                color='#257de0', linewidth=2, label=label)
        ax.plot(spacing, resistivity, 'o', color='#f47230', markersize=8, 
                label='Measurements')
        
        # Both axes are logarithmic, as the values cover a wide range. Write the
        # numbers in full, for example 200 and not 2 x 10^2.
        ax.set(xscale='log', yscale='log', 
               xlabel='Distance between pins (m)', 
               ylabel='Apparent resistivity (ohm-m)')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(plt.LogLocator(subs=(1, 2, 3, 5)))
            axis.set_major_formatter(plt.FormatStrFormatter('%g'))
            axis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        if show:
            plt.show()
        return ax


## CALCULATION ELEMENT CLASSES


class DiscreteElement:
    """ Base class for all unit elements

        The potential coefficient is the potential in volts that the element
        causes at a point when it gives off a current of 1 A.
    """
    
    def __init__(self, loc, rho):
        self.loc = np.array(loc)
        self.rho = rho
        self.series_resistance = 0  # Between the metal and the soil at this
                                    # element, for example of backfill (ohm)
        self.size = 0  # Largest dimension of the element (m)
        self.exact_depth = 0  # See surface_potential()
        
    def pot_coeff_self(self):
        """ Function to compute self potencial coefficient
            This is the potential at the element itself
        """
        pass
    
    def pot_coeff(self, loc, mirror=False):
        """ Function to compute mutual potencial coefficient
            This is the potential at another point

            loc: Coordinates of the point
            mirror: True: Use the mirror image of the element above the ground
                          surface. The image stands for the effect of the
                          surface, through which no current can flow.
        """
        pass
        
    def potential(self, loc, soil):
        """ Potential at a location when the element gives off 1 A
            Includes the ground surface and the soil layers. 
        
            loc: Coordinates of one point, or an array of many points with the
                 coordinates in the last axis
            soil: Soil in which the element is placed
        """
        loc = np.array(loc, dtype=float)
        coeff = np.zeros(loc.shape[:-1])
        
        # The images depend on two things: the layer of the element, and the 
        # layer of the point. The element is in one layer, but the points can be
        # in both. So go through the layers one by one, and calculate all points
        # of that layer together.
        source_layer = soil.layer_of(self.loc[2])
        points_layer = soil.layer_of(loc[..., 2])
        for layer in ('upper', 'lower'):
            # Step 1: Select the points which are in this layer
            selected = points_layer == layer
            if not np.any(selected):
                continue  # No points in this layer
            points = loc[selected]
            
            # Step 2: Get the images which are valid for this layer
            images = soil.images(source_layer=source_layer, point_layer=layer)
            weight, z_image, mirror, shift = self._place_images(images)
            
            # Step 3: Find the images which are far away from all the points.
            # The vertical distance to the nearest point is used. The element
            # itself and its mirror image (no shift) are never taken as far.
            z = points[:, 2]
            distance = np.maximum(np.min(z) - z_image, z_image - np.max(z))
            is_far = (shift != 0) & (distance > 5*self.size)
            
            # Step 4: Add up the potentials of all images, and store the result
            # in the places of the selected points
            coeff[selected] = self._add_images(points, weight, z_image, mirror, 
                                               shift, is_far)
        return coeff[()]  # A number if loc is one point
        
    def surface_potential(self, loc, soil):
        """ Potential at the ground surface when the element gives off 1 A
            Faster than potential(), as more images are taken as points, and
            only half of the images are calculated.
        
            loc: Array with the coordinates of the points (n x 3). z must be 0.
            soil: Soil in which the element is placed
        """
        # The ground surface belongs to the upper layer
        source_layer = soil.layer_of(self.loc[2])
        images = soil.images(source_layer=source_layer, point_layer='upper')
        weight, z_image, mirror, shift = self._place_images(images)
        
        # Each image has a mirror image at the same distance from the surface.
        # Both give the same potential, so use one of them and double it.
        used = ~mirror
        weight, z_image = 2*weight[used], z_image[used]
        mirror, shift = mirror[used], shift[used]
        
        # A line longer than its depth is too close to the surface to be taken
        # as a point
        is_far = np.abs(z_image) >= self.exact_depth
        return self._add_images(loc, weight, z_image, mirror, shift, is_far)
        
    def _place_images(self, images):
        """ Find the height of each image
        
            images: List from Soil.images()
            Returns: Arrays with one value for each image
                (weight, z coordinate of the centre, mirror, shift)
        """
        weight, mirror, shift = np.array(images, dtype=float).T
        mirror = mirror == 1
        z_image = np.where(mirror, -self.loc[2], self.loc[2]) + shift
        return weight, z_image, mirror, shift
        
    def _add_images(self, points, weight, z_image, mirror, shift, is_far):
        """ Add up the potentials of the images at each point
        
            points: Coordinates of the points (n x 3)
            weight, z_image, mirror, shift: See _place_images()
            is_far: True for each image which can be taken as a point
            Returns: Array with the potential at each point
        """
        total = np.zeros(len(points))
        
        # Images close to the points: use the shape of the element. Instead of
        # moving the image up, the points are moved down by the same distance.
        for i in np.flatnonzero(~is_far):
            moved = points - np.array([0, 0, shift[i]])
            total += weight[i]*self.pot_coeff(moved, mirror[i])
            
        # Images far from the points: the shape does not matter, so use the
        # potential of a point source
        if np.any(is_far):
            total += self._add_far_images(points, weight[is_far], z_image[is_far])
        return total
        
    def _add_far_images(self, points, weight, z_image):
        """ Add up the potentials of images which are taken as points
        
            An image at distance D gives the potential rho/(4*pi*D). All images
            are straight above or below the element. So for points at the same
            depth, the sum depends only on the horizontal distance r from the 
            element. It is enough to calculate the sum for a table of some hundred 
            distances, and to read the value for each point from this table. With
            many images and thousands of points this is much faster.
            
            points: Coordinates of the points (n x 3)
            weight, z_image: See _place_images()
            Returns: Array with the potential at each point
        """
        def sum_images(r, z):
            """ Sum of all images at the distances r and the depths z """
            # height and D have one row for each image and one column for each
            # distance
            height = z - z_image[:, np.newaxis]
            D = np.sqrt(r**2 + height**2)
            return self.rho/(4*pi)*(weight @ (1/D))
            
        r = np.sqrt(np.sum((points[:, :2] - self.loc[:2])**2, axis=1))
        z = points[:, 2]
        # A few images are added up faster than a table can be read. Uniform soil
        # has one or two.
        if len(weight) <= 3:
            return sum_images(r, z)
        
        coeff = np.zeros(len(points))
        no_table = np.ones(len(points), dtype=bool)  # Points still to be done
        # Each depth needs its own table. depths has exact copies of the values in
        # z, so they can be compared with ==. 
        depths, counts = np.unique(z, return_counts=True)
        for depth, count in zip(depths, counts):
            selected = z == depth
            
            # Step 1: Find how many distances the table needs. The potential
            # changes fast near the element and slowly far from it. So the first
            # gap is 1 % of d, the height to the nearest image, and each gap is
            # 1 % larger than the one before:
            #
            #     r = d*(1.01**k - 1),  k = 0, 1, 2 ... n
            #
            # Reading between two distances then gives an error below 0.0015 % of
            # the highest potential of the image, for any depth and distance.
            d = np.min(np.abs(depth - z_image))
            n = int(np.ceil(np.log(np.max(r[selected])/d + 1)/np.log(1.01)))
            if count <= n:
                continue  # Fewer points than distances: a table takes longer
            
            # Step 2: Calculate the table
            r_table = d*(1.01**np.arange(n+1) - 1)
            V_table = sum_images(r_table, depth)
            
            # Step 3: Read the values for the points from the table
            coeff[selected] = np.interp(r[selected], r_table, V_table)
            no_table[selected] = False
            
        # Step 4: Add up the images for the other points, such as the elements
        # along a rod. Each of these is at a different depth.
        if np.any(no_table):
            coeff[no_table] = sum_images(r[no_table], z[no_table])
        return coeff

    
class DiscreteElementCylindrical(DiscreteElement):
    """ 1D approximation for cylindrical elememt
        Uses radial current distribution upto critical distance and 
        spherical distribution beyond critical distance
        Not used by Network, see DiscreteElementPlate and DiscreteElementLine
    """
    
    def __init__(self, loc, rho, radius, length):
        DiscreteElement.__init__(self, loc, rho)
        self.radius = radius
        self.length = length
        self.size = length
        self.crit_d = self.length  # Distance upto which radial current 
                                   # distribution holds

    def pot_coeff_self(self):
        coeff = self.rho/(4*pi)*(1/self.crit_d \
                                 + 2*log(self.crit_d/self.radius)/self.length)
        return coeff
        
    def pot_coeff(self, loc, mirror=False):
        crit_d = 2*self.length  # Distance upto which radial current 
                                # distribution holds
        if mirror == False:
            dist = norm(loc - self.loc)
        else:
            mirror_loc = np.copy(self.loc)
            mirror_loc[2] = -mirror_loc[2]
            dist = norm(loc - mirror_loc)
        
        if dist <= self.radius:
            raise ValueError('Coordinates within element boundary')
        elif dist < self.crit_d:  # assume radial current distribution
            coeff = self.rho/(4*pi)*(1/self.crit_d \
                                     + 2*log(self.crit_d/dist)/self.length)
        else:  # assume spherical current distribution
            coeff = self.rho/(4*pi*dist)
        return coeff


class DiscreteElementPlate(DiscreteElement):
    """ Circular plate elememt
        Uses equations from the paper:
        Ground impedance of cylindrical metal plate buried in homogeneous earth
        - Slavko Vujević, Zdenko Balaž and Dino Lovrić
    """
    
    def __init__(self, loc, rho, area, normal):
        DiscreteElement.__init__(self, loc, rho)
        self.area = area
        self.normal = np.array(normal)
        self.radius = sqrt(area/pi)
        self.size = 2*self.radius
        
    def pot_coeff_self(self):
        a = self.radius
        coeff = self.rho/(8*a)
        return coeff
        
    def pot_coeff(self, loc, mirror=False):
        """ Function to compute mutual potencial coefficient

            loc: Coordinates of one point, or an array of many points with the
                 coordinates in the last axis. All points of an array are
                 calculated together, which is much faster than one by one.
            mirror: True: Use the mirror image of the plate
        """
        a = self.radius
        # Distance vector from the centre of the plate to the point
        normal = self.normal
        if mirror == False:
            d = loc - self.loc
        else:
            mirror_loc = np.copy(self.loc)
            mirror_loc[2] = -mirror_loc[2]
            normal = normal * np.array([1, 1, -1])
            d = loc - mirror_loc
            
        # Cylindrical coordinates of the point. The axis is the normal of the
        # plate through its centre.
        z = np.dot(d, normal)  # Distance along the axis
        r2 = np.sum(d**2, axis=-1) - z**2  # Square of distance from the axis
        
        # Potential from the equations of the paper
        A = r2 + z**2 - a**2
        # Rounding can make the value below slightly negative on the plate
        alpha = np.sqrt(np.maximum((A + np.sqrt(A**2 + 4 * a**2 * z**2))/2, 0))
        # arctan2 is arctan(a/alpha), and is also valid on the plate itself, 
        # where alpha is 0. At the centre it gives the self coefficient.
        coeff = self.rho/(4*pi*a)*np.arctan2(a, alpha)
        return coeff


class DiscreteElementLine(DiscreteElement):
    """ Line element for a piece of a strip or rod
        The current is given off evenly along the length of the line. The
        potential is found by exact integration along the line. It thus depends
        on the direction of the point from the element also, and not only on the
        distance as in DiscreteElementCylindrical.
    """
    
    def __init__(self, loc, rho, area, delta_vec, radius):
        """ loc: Coordinates of the centre of the line
            area: Area of the piece of the electrode (m2)
            delta_vec: Vector from one end of the line to the other
            radius: Radius of the conductor (m)
        """
        DiscreteElement.__init__(self, loc, rho)
        self.area = area
        self.delta_vec = np.array(delta_vec)
        self.length = norm(delta_vec)
        self.radius = radius
        self.size = self.length
        self.exact_depth = self.length
        
    def pot_coeff_self(self):
        # The potential at the centre of the element, on the conductor surface
        return self.pot_coeff(self.loc)
        
    def pot_coeff(self, loc, mirror=False):
        """ Function to compute mutual potencial coefficient
        
            loc: Coordinates of one point, or an array of many points, see
                 DiscreteElementPlate
            mirror: True: Use the mirror image of the line
        """
        L = self.length
        # Distance vector from the centre of the line to the point
        direction = self.delta_vec/L
        if mirror == False:
            d = loc - self.loc
        else:
            mirror_loc = np.copy(self.loc)
            mirror_loc[2] = -mirror_loc[2]
            direction = direction * np.array([1, 1, -1])
            d = loc - mirror_loc
            
        # Cylindrical coordinates of the point. The axis is the line.
        z = np.dot(d, direction)  # Distance along the line from its centre
        r2 = np.sum(d**2, axis=-1) - z**2  # Square of distance from the line
        # A point inside the conductor has the potential of its surface
        r = np.sqrt(np.maximum(r2, self.radius**2))
        
        # A small length ds at position s along the line gives off the current
        # ds/L. Its potential is that of a point source:
        #
        #   dV = rho/(4*pi) * (ds/L) / sqrt(r**2 + (z-s)**2)
        #
        # Adding up from s = -L/2 to s = L/2 gives
        #
        #   V = rho/(4*pi*L) * (arcsinh((z + L/2)/r) - arcsinh((z - L/2)/r))
        #
        coeff = self.rho/(4*pi*L)*(np.arcsinh((z + L/2)/r) 
                                   - np.arcsinh((z - L/2)/r))
        return coeff


# Deprecated misspelled class names, kept for backward compatibility
DescreteElement = DiscreteElement
DescreteElementCylindrical = DiscreteElementCylindrical
DescreteElementPlate = DiscreteElementPlate


## NETWORK ELEMENT CLASSES


class NetworkElement:
    """Base class for all earth electrod primitives"""
    
    def __init__(self, loc, rho):
        self.loc = np.array(loc)
        self.rho = rho
        self.elements = []
        self.size = None  # Element size of this electrode. None: size of model
        self.id = None  # Name given by the user, to identify the electrode
        self.line_radius = None  # Set for strips and rods only
        self.extent = None  # Length to which min_pieces applies
        self.layer_depth = None  # Depth of the upper soil layer, if any
        self.backfill_rho = None  # Resistivity of the backfill, if any
        self.backfill_radius = None  # For strips and rods
        self.backfill_size = None  # For plates
        self.is_round = False  # True: strip which stands for a round conductor
        
    def get_size(self, size, min_pieces=None, lines=False):
        """ Find the element size to be used for this electrode
        
            size: Element size of the model (m)
            min_pieces: Least number of elements along the electrode, see
                        Network.generate_model(). None: no limit
            lines: True: Line elements are used for strips and rods
        """
        # A size given for this electrode is always used
        if self.size:
            return self.size
        if min_pieces is None:
            return size
        return min(size, self._get_size_of_pieces(min_pieces, lines))
        
    def _get_size_of_pieces(self, min_pieces, lines):
        """ Element size which gives min_pieces, see get_size() """
        pass
        
    def _no_of_divisions(self, length, size):
        """ Number of parts of about the given size in a length
            At least one, so that an electrode shorter than the size is not lost.
            Rounding avoids losing a part when, for example, 0.6/0.2 is calculated
            as 2.9999999999999996.
        """
        return max(1, int(round(length/size, 9)))
        
    def metal_surface(self):
        """ Surface of the metal, without ends and edges (m2) """
        pass
        
    def contains(self, points):
        """ Find the points in the space which this electrode already stands for
            Elements of other electrodes are left out there.
        
            points: Coordinates of the points (n x 3)
            Returns: True or False for each point. Points on the outside of the 
                     space do not belong to it.
        """
        return np.zeros(len(points), dtype=bool)
        
    def touches(self, other):
        """ Find out if this electrode touches another one
            Only strips and rods are compared here. Other electrodes are found
            when their elements are compared, see Network.
        
            Returns: Location where they touch. None: They do not touch
        """
        return None
        
    def outline(self):
        """ Points which are joined by lines to draw the electrode
            Returns: Array with one row (x, y, z) for each point
        """
        pass
        
    def discretise(self):
        self.elements = []
        
    def get_discrete_elements(self):
        return self.elements

    # Deprecated misspelled names, kept for backward compatibility
    def descretise(self, *args, **kwargs):
        warnings.warn('descretise() is deprecated; use discretise()',
                      DeprecationWarning, stacklevel=2)
        return self.discretise(*args, **kwargs)

    def get_descrete_elements(self):
        warnings.warn('get_descrete_elements() is deprecated; use '
                      'get_discrete_elements()', DeprecationWarning,
                      stacklevel=2)
        return self.get_discrete_elements()
        
        
class NetworkElementPlate(NetworkElement):
    
    def __init__(self, loc, rho, w, h, n_cap=[1,0,0], h_cap=[0,0,1]):
        NetworkElement.__init__(self, loc, rho)
        self.w = w
        self.h = h
        self.n_cap = np.array(n_cap) / norm(n_cap)
        self.h_cap = np.array(h_cap) / norm(h_cap)
        self.w_cap = np.cross(self.h_cap, self.n_cap)
        self.extent = min(w, h)
        
    def outline(self):
        # The four corners, and the first one again to close the outline
        width = self.w_cap*self.w
        height = self.h_cap*self.h
        corner = self.loc - width/2 - height/2
        return np.array([corner, corner + width, corner + width + height,
                         corner + height, corner])
        
    def _get_size_of_pieces(self, min_pieces, lines):
        # Plates always have an even number of elements along each side
        return self.extent/(2*ceil(min_pieces/2))
        
    def metal_surface(self):
        """ Surface of the metal (m2). Both faces of the plate """
        return 2*self.w*self.h
        
    def set_backfill(self, rho, size):
        """ Place the plate in the middle of a pit filled with another material
        
            rho: Resistivity of the backfill material (ohm-m). None: no backfill
            size: Size of the filled part of the pit (m), in the directions of
                  the plate: (along the width, along the height, thickness)
        """
        if rho is None and size is None:
            return
        if rho is None or size is None:
            raise ValueError('backfill_rho and backfill_size are both required')
        if rho <= 0:
            raise ValueError('backfill_rho must be positive')
        if np.shape(size) != (3,):
            raise ValueError('backfill_size must be (width, height, thickness)')
        if size[0] < self.w or size[1] < self.h or size[2] <= 0:
            raise ValueError('The backfill must be larger than the plate')
        self.backfill_rho = rho
        self.backfill_size = tuple(size)
        self.extent = min(size[0], size[1])
        
        # The highest corner of the pit cannot be above the ground
        axes = (self.w_cap, self.h_cap, self.n_cap)
        reach = sum(abs(length*axis[2])/2 for length, axis in zip(size, axes))
        if self.loc[2] + reach > 1e-6:
            raise ValueError('The backfill of a plate must not be above the ground')
            
    def contains(self, points):
        # The inside of the pit. The current from the plate passes the sides of
        # the pit, and this already stands for all of the metal in it. An example
        # is the strip from the plate up to the ground.
        if self.backfill_size is None:
            return NetworkElement.contains(self, points)
        inside = np.ones(len(points), dtype=bool)
        for length, axis in zip(self.backfill_size, (self.w_cap, self.h_cap, self.n_cap)):
            inside &= np.abs((points - self.loc) @ axis) < length/2 - 1e-6
        return inside
        
    def discretise(self, size, lines=False):
        # Plates are always divided into circular plates, also if lines is True
        NetworkElement.discretise(self)
        width = self.w*self.w_cap
        height = self.h*self.h_cap
        if self.backfill_size is not None:
            self.elements = self._get_pit_elements(size)
            return
        parts = self._split_at_layer(self.loc, width, height)
        if len(parts) == 1:
            # An even number of elements along both sides
            nw = 2*self._no_of_divisions(self.w/2, size)
            nh = 2*self._no_of_divisions(self.h/2, size)
            self.elements = self._divide(self.loc, width, height, self.n_cap, nw, nh)
        else:
            self.elements = self._get_face_elements(self.loc, width, height, 
                                                   self.n_cap, size)
        for element in self.elements:
            element.surface = 2*element.area  # Both faces of the plate
            
    def _split_at_layer(self, centre, width, height):
        """ Divide a flat rectangle where it passes into the lower soil layer
            Each element is then completely in one of the layers.
        
            centre: Coordinates of the centre
            width, height: Vectors along the sides, with the length of the sides
            Returns: List with (centre, width, height) of each part
        """
        if self.layer_depth is None:
            return [(centre, width, height)]
        # Height of the centre above the place where the layers meet, and height
        # of the highest corner above the centre
        h_centre = centre[2] + self.layer_depth
        h_corner = abs(width[2])/2 + abs(height[2])/2
        if abs(h_centre) >= h_corner - 1e-6:
            return [(centre, width, height)]
            
        # One side must be horizontal. The other one is then cut in two pieces,
        # and both parts are rectangles again.
        if abs(width[2]) < 1e-6:
            side = height
        elif abs(height[2]) < 1e-6:
            side = width
        else:
            raise ValueError('A plate or pit which reaches both soil layers must '
                             'have one horizontal side')
        # Part of the side, from its start, to the place where the layers meet
        part = 1/2 - h_centre/side[2]
        parts = []
        for length, middle in ((part, part/2), (1 - part, (1 + part)/2)):
            new_centre = centre + side*(middle - 1/2)
            if side is height:
                parts.append((new_centre, width, height*length))
            else:
                parts.append((new_centre, width*length, height))
        return parts
        
    def _divide(self, centre, width, height, normal, nw, nh):
        """ Divide a flat rectangle into nw x nh elements
            See _split_at_layer() for the arguments
            Returns: List of elements
        """
        delta_w = width/nw
        delta_h = height/nh
        area = norm(delta_w)*norm(delta_h)
        elements = []
        for i in range(nw):
            for j in range(nh):
                loc = centre + delta_w*(i + 1/2 - nw/2) + delta_h*(j + 1/2 - nh/2)
                element = DiscreteElementPlate(loc, self.rho, area, normal)
                element.sides = (delta_h, delta_w)
                elements.append(element)
        return elements
        
    def _get_face_elements(self, centre, width, height, normal, size):
        """ Elements of a flat rectangle, which can reach both soil layers
            No element is larger than the given size.
        """
        elements = []
        for part_centre, part_w, part_h in self._split_at_layer(centre, width, height):
            nw, nh = [max(1, ceil(round(norm(side)/size, 9))) for side in (part_w, part_h)]
            elements += self._divide(part_centre, part_w, part_h, normal, nw, nh)
        return elements
        
    def _get_pit_elements(self, size):
        """ Elements of a plate in a pit with backfill
        
            The current flows from the plate through the backfill, and then from
            the sides of the pit into the soil. So the elements are placed on
            the sides of the pit, and not on the plate. The voltage across the
            backfill is added to each element.
            
            In uniform soil of 1 ohm-m, let Gp be the resistance of the plate, 
            and Gs that of a solid metal block with the size of the pit. The
            part of Gp which is inside the pit is then Gp - Gs, and
            
                R_backfill = rho_backfill*(Gp - Gs)
                
            This is the same way as in IEEE 80-2000 Eq. (60) for a rod. It is
            exact if the backfill is like the soil, or has a very low 
            resistivity. In between, the result is up to
            about 6 % too low. If the backfill is worse than the soil, the 
            result is too high. See validation/pit_model.py
        """
        # Elements must not be larger than the thickness of the pit. Those of 
        # opposite sides would otherwise be too close to each other.
        size = min(size, min(self.backfill_size))
        
        # Step 1: Resistance of the plate alone
        plate = self._get_face_elements(self.loc, self.w*self.w_cap, 
                                       self.h*self.h_cap, self.n_cap, size)
        G_plate, share = self._solve_in_uniform_soil(plate)
        
        # Step 2: Elements on the six sides of the pit
        W, H, T = [length*axis for length, axis in 
                   zip(self.backfill_size, (self.w_cap, self.h_cap, self.n_cap))]
        elements = []
        for across, side_1, side_2 in ((T, W, H), (W, T, H), (H, T, W)):
            for vector in (across, -across):
                elements += self._get_face_elements(self.loc + vector/2, side_1, side_2, 
                                                   vector/norm(vector), size)
        # No current leaves through the top of a pit which reaches the ground
        elements = [element for element in elements if element.loc[2] < -1e-6]
        G_pit, share = self._solve_in_uniform_soil(elements)
        
        # Step 3: Add the resistance of the backfill. An element which takes a 
        # tenth of the current has ten times the resistance of the whole.
        R_backfill = self.backfill_rho*max(0, G_plate - G_pit)
        for element, part in zip(elements, share):
            element.series_resistance = R_backfill/part
            element.surface = element.area  # Only the outside touches the soil
            element.exact_depth = 2*element.size
        return elements
        
    def _solve_in_uniform_soil(self, elements):
        """ Resistance of the elements in uniform soil of 1 ohm-m
        
            Returns: Resistance (ohm), and the part of the current which each
                     element gives off
        """
        LOC = np.array([element.loc for element in elements])
        # Potential at all elements when one of them gives off 1 A, together with
        # its mirror image for the ground surface
        P = np.array([(element.pot_coeff(LOC) + element.pot_coeff(LOC, mirror=True))
                      /element.rho for element in elements]).T
        current = solve(P, np.ones(len(elements)))  # For a voltage of 1 V
        return 1/np.sum(current), current/np.sum(current)


class NetworkElementConductor(NetworkElement):
    """Base class for straight conductors: strips and rods"""
    
    def __init__(self, loc, rho, loc_end):
        NetworkElement.__init__(self, loc, rho)
        self.loc_end = np.array(loc_end)
        self.extent = norm(self.loc_end - self.loc)
        
    def outline(self):
        return np.array([self.loc, self.loc_end])
        
    def set_backfill(self, rho, radius):
        """ Surround the strip or rod with a round backfill
        
            rho: Resistivity of the backfill material (ohm-m). None: no backfill
            radius: Radius of the backfill (m)
        """
        if rho is None and radius is None:
            return
        if rho is None or radius is None:
            raise ValueError('backfill_rho and backfill_radius are both required')
        if rho <= 0:
            raise ValueError('backfill_rho must be positive')
        if radius <= self.half_width:
            raise ValueError('The backfill must be larger than the electrode')
        self.backfill_rho = rho
        self.backfill_radius = radius
        self.half_width = radius  # The backfill is now the edge of the electrode
        
    def _get_size_of_pieces(self, min_pieces, lines):
        # Strips and rods made of circular plates get worse if the elements are
        # too small, so their size is not changed
        if not lines:
            return np.inf
        # Do not go below twice the radius of the conductor
        return max(self.extent/min_pieces, 2*self._get_soil_radius())
        
    def _get_soil_radius(self):
        """ Radius at which the current of a strip or rod enters the soil """
        return self.backfill_radius or self.line_radius
        
    def _add_backfill(self, element, length):
        """ Include the backfill in a line element of the given length
        
            The element already has the radius of the backfill, so that the
            soil starts at the outside of the backfill. The current also has to
            pass the backfill itself. It flows outwards from the conductor, with
            radius r, to the outside of the backfill, with radius R. The
            resistance of this ring is
            
                rho_backfill/(2*pi*length) * log(R/r)
        """
        if self.backfill_radius is None:
            return
        r = self.line_radius
        R = self.backfill_radius
        element.series_resistance = self.backfill_rho/(2*pi*length)*log(R/r)
        element.area = pi*R*length  # Half of the round surface, as for a rod
        element.surface = 2*pi*R*length
        
    def _split_at_layer(self):
        """ Divide a strip or rod where it passes into the lower soil layer
            Each element is then completely in one of the layers.
        
            Returns: List with (start, end) of each part
        """
        start, end = self.loc, self.loc_end
        if self.layer_depth is None:
            return [(start, end)]
        # Height of both ends above the place where the layers meet
        h_start = start[2] + self.layer_depth
        h_end = end[2] + self.layer_depth
        if h_start*h_end >= 0:  # Both ends are in the same layer
            return [(start, end)]
        middle = start + (end - start)*h_start/(h_start - h_end)
        return [(start, middle), (middle, end)]
        
    def discretise(self, size, lines=False):
        """ size: Size of the discrete elements (m)
            lines: True: Use line elements instead of circular plates
        """
        NetworkElement.discretise(self)
        if self.backfill_radius and not lines:
            raise ValueError('Electrodes with backfill need lines=True')
        for start, end in self._split_at_layer():
            self._add_elements(start, end, size, lines)
            
    def _add_elements(self, start, end, size, lines):
        """ Add the elements of one part of the conductor """
        pass
        
    def touches(self, other):
        if not isinstance(other, NetworkElementConductor):
            return None
        # Two conductors touch if their axes are closer than this
        limit = self.half_width + other.half_width
        
        # Quick check to save time: conductors which are clearly apart along x, 
        # y or z
        self_min = np.minimum(self.loc, self.loc_end)
        self_max = np.maximum(self.loc, self.loc_end)
        other_min = np.minimum(other.loc, other.loc_end)
        other_max = np.maximum(other.loc, other.loc_end)
        if np.any(self_min - limit > other_max) or np.any(other_min - limit > self_max):
            return None
            
        distance, loc = self._distance_to(other)
        return loc if distance < limit else None
        
    def _distance_to(self, conductor):
        """ Find the shortest distance to another strip or rod
    
            The distance is between the axes of both.
        
            Returns: (distance, location on this conductor)
        """
        p0, p1 = self.loc, self.loc_end  # Ends of this conductor
        q0, q1 = conductor.loc, conductor.loc_end  # Ends of the other one
        u = p1 - p0
        v = q1 - q0
        w = p0 - q0
        pairs = []  # Pairs of points, one on each conductor
    
        # Case 1: The closest points are between the ends of both conductors
        # The points are p0 + s*u and q0 + t*v. The line joining them is at right
        # angles to both conductors, which gives two equations for s and t.
        det = (u @ u)*(v @ v) - (u @ v)**2
        if det > 1e-12*(u @ u)*(v @ v):  # det is 0 for parallel conductors
            s = ((u @ v)*(v @ w) - (v @ v)*(u @ w))/det
            t = ((u @ u)*(v @ w) - (u @ v)*(u @ w))/det
            if 0 <= s <= 1 and 0 <= t <= 1:
                pairs.append((p0 + s*u, q0 + t*v))
            
        # Case 2: One of the closest points is an end of a conductor
        def closest_point(loc, start, vec):
            """ Point of the conductor start to start + vec that is closest to loc """
            part = (loc - start) @ vec/(vec @ vec)
            return start + min(1, max(0, part))*vec
        
        for end in (q0, q1):
            pairs.append((closest_point(end, p0, u), end))
        for end in (p0, p1):
            pairs.append((end, closest_point(end, q0, v)))
    
        # Select the pair with the shortest distance
        distances = [norm(p - q) for p, q in pairs]
        index = np.argmin(distances)
        return distances[index], pairs[index][0]


class NetworkElementStrip(NetworkElementConductor):
    
    def __init__(self, loc, rho, w, loc_end):
        NetworkElementConductor.__init__(self, loc, rho, loc_end)
        self.w = w
        self.half_width = w/2  # Distance from the axis to the edge
        self.line_radius = w/4  # Radius of a round conductor which has the 
                                # same resistance as a thin strip
        
    def metal_surface(self):
        # Both faces, or the round surface of a conductor with the diameter w/2
        return (pi/2 if self.is_round else 2)*self.w*self.extent
        
    def _add_elements(self, start, end, size, lines):
        """ Add the elements of one part of the electrode """
        length = norm(start - end)
        n = self._no_of_divisions(length, size)
        delta = length/n
        delta_vec = (end - start)/length*delta
        n_cap = [0,0,1]
        w_vec = np.cross(n_cap, delta_vec)/norm(delta_vec)*self.w  # Across strip
        area = self.w * norm(delta_vec)
        if self.is_round:
            # The strip is twice as wide as the diameter of the conductor
            surface = pi * self.w/2 * norm(delta_vec)
        else:
            surface = 2*area  # Both faces of the strip
        for i in range(0, n):
            loc = (start + delta_vec/2) + delta_vec * i
            if lines:
                element = DiscreteElementLine(loc, self.rho, area, delta_vec, 
                                              self._get_soil_radius())
            else:
                element = DiscreteElementPlate(loc, self.rho, area, n_cap)
            element.sides = (delta_vec, w_vec)
            element.surface = surface
            self._add_backfill(element, delta)
            self.elements.append(element)
            
    
class NetworkElementPipe(NetworkElementConductor):
    
    def __init__(self, loc, rho, radius, loc_end):
        NetworkElementConductor.__init__(self, loc, rho, loc_end)
        self.radius = radius
        self.half_width = radius  # Distance from the axis to the edge
        self.line_radius = radius
        
    def metal_surface(self):
        return 2*pi*self.radius*self.extent
        
    def _add_elements(self, start, end, size, lines):
        """ Add the elements of one part of the electrode """
        def perp_vec(vec): 
            a,b,c = vec
            if a != 0 or b != 0:
                v1 = np.array((b,-a,0))
            else:
                v1 = np.array((0,-c,b))
            return v1 / norm(v1)
            
        length = norm(start - end)
        n = self._no_of_divisions(length, size)
        delta = length/n
        delta_vec = (end - start)/length*delta
        h_cap = delta_vec / norm(delta_vec)
        n_cap = perp_vec(h_cap)
        area = 2*pi*self.radius*delta/2  # Plate has two sides so eq area halfed
        for i in range(0, n):
            loc = (start + delta_vec/2) + delta_vec * i
            if lines:
                element = DiscreteElementLine(loc, self.rho, area, delta_vec, 
                                              self._get_soil_radius())
            else:
                element = DiscreteElementPlate(loc, self.rho, area, n_cap)
            element.sides = (delta_vec, None)
            element.surface = 2*area  # Round surface of the rod
            self._add_backfill(element, delta)
            self.elements.append(element)
            
            
class ElectrodesTouchError(ValueError):
    """ Error raised if electrodes of two subnets touch
        They are then a single electrode and cannot have different voltages
    
        ids: Names of the two electrodes
        loc: Location where they touch
    """

    def __init__(self, id_a, id_b, loc):
        ValueError.__init__(self, 'Electrodes of two subnets touch at '
                            '(%.2f, %.2f, %.2f)' % tuple(loc))
        self.ids = (id_a, id_b)
        self.loc = tuple(float(v) for v in loc)


def _plot_values(values):
    """ Get values which can be plotted
        Complex numbers cannot be plotted, so their size is used
    """
    if np.iscomplexobj(values):
        return np.abs(values)
    return values


## NETWORK CLASS
        
    
class Network:
    """Class for network definition and solving"""
    
    def __init__(self, rho, Ig, rho_lower=None, layer_depth=None):
        """ rho: resistivity. With two soil layers this is the upper one.
            Ig: array of grid current injection 
            rho_lower: Resistivity of the lower soil layer (ohm-m). 
                       None: uniform soil
            layer_depth: Depth of the upper soil layer (m)
        """
        self.soil = Soil(rho, rho_lower, layer_depth)
        self.rho = rho
        self.Ig = [Ig]
        
        self.elements = [[]]
        self.clear_model()
        
    @property
    def descrete_elements(self):
        """ Deprecated alias of discrete_elements """
        warnings.warn('descrete_elements is deprecated; use discrete_elements',
                      DeprecationWarning, stacklevel=2)
        return self.discrete_elements

    def clear_model(self):
        """ Clear calculation variables """
        self.discrete_elements = []
        self.subnet_sizes = []
        self.owners = []  # (subnet no, electrode no) of each discrete element
        self.A = None
        self.B = None
        self.X = None
        self.R = None  # Resistance matrix of the subnets
        self.I_unit = None  # Element currents for 1 A into each subnet
        self.I = None
        self.V = None
        self.XX = None
        self.YY = None
        self.Vg = None
        
    # Model formulation functions
        
    def __add__(self, obj):
        if self.soil != obj.soil:
            raise ValueError('Both networks must have the same soil')
        retobj = Network(self.rho, 0, self.soil.rho_lower, self.soil.layer_depth)
        retobj.Ig = self.Ig + obj.Ig
        retobj.elements = self.elements + obj.elements
        return retobj
    
    def add_subnet(self, Ig):
        self.Ig.append(Ig)
        self.elements.append([])
        self.clear_model()

    def add_strip(self, loc_start, loc_end, w, size=None, id=None, 
                  is_round=False, backfill_rho=None, backfill_radius=None):
        """ Add strip element
        
            loc_start: Start coordinates of strip
            loc_end: End coordinates of strip
            w: Strip width. For a round conductor, use twice its diameter.
            size: Element size for this electrode (default: size of the model)
            id: Name to identify this electrode in results and errors
            is_round: True: The strip stands for a round conductor, and w is
                      twice its diameter. Its current density is then found
                      with the surface of the round conductor. Other results
                      do not change.
            backfill_rho: Resistivity of the material around the electrode, for
                          example bentonite or concrete (ohm-m). Needs line
                          elements, see generate_model(). None: soil only
            backfill_radius: Outer radius of this material (m). For a trench use
                             trench_radius().
        """
        element = NetworkElementStrip(np.array(loc_start), 
                                      self.rho, w, np.array(loc_end))
        element.is_round = is_round
        element.set_backfill(backfill_rho, backfill_radius)
        element.size = size
        element.id = id
        self.elements[-1].append(element)
        
    def add_rod(self, loc, radius, length, size=None, id=None, 
                backfill_rho=None, backfill_radius=None):
        """ Add a vertical rod/ pipe element
        
            loc: Coordinates of pipe (z coordinate defines the rod top)
            radius: Rod radius
            length: Rod length
            size: Element size for this electrode (default: size of the model)
            id: Name to identify this electrode in results and errors
            backfill_rho, backfill_radius: Material around the rod and radius of
                                           the hole, see add_strip()
        """
        loc_start = np.array(loc)
        loc_end = np.array(loc) + np.array([0,0,-length])
        element = NetworkElementPipe(loc_start, self.rho, radius, loc_end)
        element.set_backfill(backfill_rho, backfill_radius)
        element.size = size
        element.id = id
        self.elements[-1].append(element)
    
    def add_mesh(self, loc, Lx, Ly, Nx, Ny, w, size=None, id=None, 
                 is_round=False, backfill_rho=None, backfill_radius=None):
        """ Add a uniform mesh earthing grid
        
            loc: Start coordinates of grid
            Lx: maximum length of the grid in the x direction (m)
            Ly: maximum length of the grid in the y direction (m)
            Nx: number of grid conductors in x direction
            Ny: number of grid conductors in y direction
            w: Strip width. For a round conductor, use twice its diameter.
            size: Element size for the mesh (default: size of the model)
            id: Name to identify the mesh in results and errors
            is_round: True: Round conductors, see add_strip()
            backfill_rho, backfill_radius: Material around the conductors, see
                                           add_strip()
        """
        if Nx < 2 or Ny < 2:
            raise ValueError('A mesh needs at least 2 conductors in each direction')
        
        # Conductors along x, spaced evenly along y
        for i in range(Nx):
            loc_start = np.array(loc) + np.array([0, i*Ly/(Nx-1), 0])
            loc_end = loc_start + np.array([Lx, 0, 0])
            self.add_strip(loc_start, loc_end, w, size, id, is_round, 
                           backfill_rho, backfill_radius)
        # Conductors along y, spaced evenly along x
        for i in range(Ny):
            loc_start = np.array(loc) + np.array([i*Lx/(Ny-1), 0, 0])
            loc_end = loc_start + np.array([0, Ly, 0])
            self.add_strip(loc_start, loc_end, w, size, id, is_round, 
                           backfill_rho, backfill_radius)
        # All conductors of the mesh get the same element size
        for element in self.elements[-1][-(Nx+Ny):]:
            element.extent = min(Lx, Ly)
            
    def add_plate(self, loc, w, h, n_cap=[1,0,0], h_cap=[0,0,1], 
                  size=None, id=None, backfill_rho=None, backfill_size=None):
        """ Add plate element
        
            loc: Coordinates of the centre of the plate
            w: Width of plate
            h: Height of plate
            n_cap: Normal vector perpendicular to plate
            h_cap: Vector in the direction of plate height
            size: Element size for this electrode (default: size of the model)
            id: Name to identify this electrode in results and errors
            backfill_rho: Resistivity of the material around the plate (ohm-m)
            backfill_size: Size of the filled part of the pit (m): along the
                           width, along the height, and thickness. The plate is
                           in its middle. Other electrodes of the same subnet
                           are left out where they are inside the pit.
        """
        element = NetworkElementPlate(loc, self.rho, w, h, n_cap, h_cap)
        element.set_backfill(backfill_rho, backfill_size)
        element.size = size
        element.id = id
        self.elements[-1].append(element)
        
    # Solution functions
    
    def mesh_geometry(self, desc_size=0.5, lines=True, min_pieces=10):
        """ Descretise geometry
        
            desc_size: Size of the discrete elements (m)
            lines: True: Use line elements, see generate_model()
            min_pieces: Least number of elements along an electrode, see
                        generate_model()
            Returns: Number of discrete elements
        """
        
        if not self.elements[-1]:
            raise Exception('No problem geometry found')
        if min_pieces is not None and min_pieces < 1:
            raise ValueError('min_pieces must be 1 or more')
            
        # Results of an earlier geometry are no longer valid
        self.clear_model()
        
        self._check_subnets_touch()
        
        # Descretise Geometry
        discrete_elements = []
        owners = []
        for subnet_no, subnet in enumerate(self.elements):
            for element_no, element in enumerate(subnet):
                element.layer_depth = self.soil.layer_depth
                size = element.get_size(desc_size, min_pieces, lines)
                element.discretise(size, lines)
                new_elements = element.get_discrete_elements()
                discrete_elements += new_elements
                owners += [(subnet_no, element_no)]*len(new_elements)
                
        # Leave out elements which share their place with another electrode
        selected = self._find_separate_elements(discrete_elements, owners)
        self.discrete_elements = [discrete_elements[i] for i in selected]
        self.owners = [owners[i] for i in selected]
        
        # Count the elements of each subnet
        self.subnet_sizes = [0]*len(self.elements)
        for subnet_no, element_no in self.owners:
            self.subnet_sizes[subnet_no] += 1
        return len(self.discrete_elements)
            
    def _check_subnets_touch(self):
        """ Raise an error if electrodes of two subnets touch """
        electrodes = [(subnet_no, electrode) 
                      for subnet_no, subnet in enumerate(self.elements) 
                      for electrode in subnet]
        for i, (subnet_a, a) in enumerate(electrodes):
            for subnet_b, b in electrodes[i+1:]:
                if subnet_a == subnet_b:
                    continue
                loc = a.touches(b)
                if loc is not None:
                    raise ElectrodesTouchError(a.id, b.id, loc)
                    
    def _find_separate_elements(self, discrete_elements, owners):
        """ Find the elements which do not share their place with another 
            electrode
        
            An element is left out in two cases. It then adds no new contact with
            soil.
            
            1. It is inside another electrode, see NetworkElement.contains().
            2. It lies on top of an element of another electrode, for example 
               where two strips cross. Both elements would have the same equation, 
               and there is no unique way to share the current between them. The 
               solution fails or gives a wrong result.
            
            discrete_elements: Elements of all subnets
            owners: (subnet no, electrode no) of each element
            Returns: Index numbers of the elements to be used
        """
        LOC = np.array([element.loc for element in discrete_elements])
        # Radius of a circle with the area of the element
        radius = np.sqrt([element.area/pi for element in discrete_elements])
        
        def check_subnet(i, owner):
            """ Raise an error if element i belongs to another subnet than the
                electrode with which it shares its place """
            if owners[i][0] != owner[0]:
                raise ElectrodesTouchError(self._get_electrode(owner).id,
                                           self._get_electrode(owners[i]).id,
                                           LOC[i])
        
        # Case 1: Elements inside another electrode
        outside = np.ones(len(discrete_elements), dtype=bool)
        for owner in sorted(set(owners)):
            inside = self._get_electrode(owner).contains(LOC)
            for i in np.flatnonzero(inside):
                check_subnet(i, owner)
            outside &= ~inside
        
        # Case 2: Elements on top of each other. Start with the largest elements,
        # so that the smaller one of two elements is left out
        selected = np.zeros(len(discrete_elements), dtype=bool)
        for i in np.argsort(-radius, kind='stable'):
            if not outside[i]:
                continue
            # Two elements lie on top of each other if the centre of each one
            # is within the circle of the other. Elements of the same electrode
            # are always side by side.
            distance = np.sqrt(np.sum((LOC - LOC[i])**2, axis=1))
            overlap = selected & (distance < np.minimum(radius, radius[i]))
            others = [owners[j] for j in np.flatnonzero(overlap) if owners[j] != owners[i]]
            for owner in others:
                check_subnet(i, owner)
            selected[i] = not others
        return np.flatnonzero(selected)
        
    def _get_electrode(self, owner):
        """ Get electrode from its (subnet no, electrode no) """
        subnet_no, element_no = owner
        return self.elements[subnet_no][element_no]
            
    def generate_model(self, desc_size=0.5, progress=None, lines=True, 
                       min_pieces=10):
        """ Formulate system of equations
        
            desc_size: Size of the discrete elements (m)
            progress: Function to report progress. It is called with the part
                      done, from 0 to 1. To stop the calculation, raise an
                      exception in it.
            lines: Shape of the elements of strips and rods
                   True: Lines (default). The result settles to a fixed value
                         as the elements are made smaller, and larger elements
                         can be used.
                   False: Circular plates. The result depends on the element
                          size. If the elements are made too small, the result
                          becomes wrong again.
            min_pieces: Least number of elements along an electrode, or along
                        the shorter side of a plate or mesh. Short electrodes
                        then get smaller elements than desc_size, and long 
                        ones do not change. It is used for
                        plates, and for strips and rods if lines is True. An 
                        electrode with its own size keeps it.
                        None: desc_size is used for all electrodes.
                        
            The defaults changed in 3.0. For the earlier ones use
            generate_model(0.25, lines=False, min_pieces=None)
        """
        
        if not self.elements[-1]:
            raise Exception('No problem geometry found')
        
        self.mesh_geometry(desc_size, lines, min_pieces)
        
        n = len(self.discrete_elements)
        k = len(self.elements)
        
        #
        # Total k subnets
        #
        # AX = B ; the system of equation to be solved (n1+n2+...+nk + k) x (n1+n2+...+nk + k)
        #
        # sum{(Pij+Pij')*Ii} - V1 = 0  -- n1 equations
        # sum{(Pij+Pij')*Ii} - V2 = 0  -- n2 equations
        # ...
        # sum{(Pij+Pij')*Ii} - Vk = 0  -- nk equations
        # 
        # I11 + I12 + ... + I1n1 + 0*V1 + 0*V2 ... + 0*Vk = Ig1
        # I21 + I22 + ... + I2n2 + 0*V1 + 0*V2 ... + 0*Vk = Ig2
        # ...
        # Ik1 + Ik2 + ...  + Iknk + 0*V1 + 0*V2 ... + 0*Vk = Igk
        #
        # X = [I11 I12 ... Iij ... In V1 V2 ... Vk]
        #
        # A is of form
        # | nxn | nxk |        | A1 | A2 |
        # | kxn | kxk |        | A3 | 0 |
        #
        # B is of form
        # | nx1 |              | 0  |
        # | kx1 |              | Ig |
        #
        
        # B matrix
        self.B = np.zeros((n+k, 1))
        self.B[n:(n+k), 0] = self.Ig
        
        # A matrix
        self.A = np.zeros((n+k, n+k))
        
        # A1 - P(n x n)
        # Pij is the potential at element i when element j gives off 1 A.
        # Pij' is the same for the mirror image of element j. With two soil
        # layers there are more images, see Soil.images().
        # An element can also have a resistance between the metal and the soil. The
        # voltage across it depends on its own current only. It is added to Pii.
        
        # Form location array
        LOC = np.zeros((n,3))
        for slno, element in enumerate(self.discrete_elements):
            LOC[slno] = element.loc
            
        # Fill one column at a time: the potential at all elements for the
        # current of one element
        for slno, element in enumerate(self.discrete_elements):
            self.A[0:n, slno] = element.potential(LOC, self.soil)
            # The metal is at a higher voltage than the soil at the element
            self.A[slno, slno] += element.series_resistance
            if progress is not None:
                progress((slno+1)/n)
        
        # A2 - V(n x k)
        A2 = np.zeros((n, k))
        cum_index = 0
        for slno, n_subnet in enumerate(self.subnet_sizes):
            A2[cum_index:(cum_index+n_subnet), slno] = -1
            cum_index += n_subnet
        self.A[0:n, n:(n+k)] = A2
        
        # A3 - 1(k x n)
        A3 = -A2.T
        self.A[n:(n+k), 0:n] = A3
        
    # The calculation above is already fast. The second name is kept so that
    # existing programs continue to work.
    generate_model_fast = generate_model
        
    def get_mesh(self):
        """ Get the discrete elements, for display or for further calculations
        
            Returns: Dictionary with one entry for each element in each item
                loc: Coordinates of the centre, array (n x 3)
                subnet: Number of the subnet
                electrode: Number of the electrode within the subnet
                id: Name of the electrode
                current: Current given off to soil (A). None if not solved.
                sides: Two vectors along the sides of the piece of electrode.
                       The second one is None for a rod.
                line_radius: Radius of the strip or rod as a round conductor.
                             None for a plate.
                surface: Surface in contact with soil (m2). Both faces of a
                         strip or plate, and the round surface of a rod or
                         round conductor. Ends and edges are left out. With
                         backfill it is the outside of the backfill.
                backfill_radius: Outer radius of the backfill (m). None if there
                                 is no backfill, and for plates.
                                 
            The elements of a plate with backfill are on the sides of the pit.
        """
        if not self.discrete_elements:
            raise Exception('No model generated')
            
        electrodes = [self._get_electrode(owner) for owner in self.owners]
        mesh = {}
        mesh['loc'] = np.array([element.loc for element in self.discrete_elements])
        mesh['subnet'] = np.array([subnet_no for subnet_no, element_no in self.owners])
        mesh['electrode'] = np.array([element_no for subnet_no, element_no in self.owners])
        mesh['id'] = [electrode.id for electrode in electrodes]
        mesh['current'] = None if self.I is None else np.copy(self.I)
        mesh['sides'] = [element.sides for element in self.discrete_elements]
        mesh['line_radius'] = [electrode.line_radius for electrode in electrodes]
        mesh['backfill_radius'] = [electrode.backfill_radius for electrode in electrodes]
        mesh['surface'] = np.array([element.surface for element in self.discrete_elements])
        return mesh
        
    def solve_model(self):
        """ Solve system of equations
        
            The equations are solved for 1 A into each subnet in turn. The
            equations are linear, so the result for any set of currents is the
            sum of these results multiplied by the currents. The slow part is
            thus done only once, see set_currents().
        """
        
        if not self.discrete_elements:
            raise Exception('No model generated')
        
        n = len(self.discrete_elements)
        k = len(self.elements)
        
        # Form one B matrix column for each subnet, with a current of 1 A into
        # that subnet and no current into the others
        B_unit = np.zeros((n+k, k))
        B_unit[n:(n+k), :] = np.eye(k)
        
        # Solve for all columns together
        try:
            X_unit = solve(self.A, B_unit)
        except np.linalg.LinAlgError:
            raise ValueError('The equations have no unique solution. Check for '
                             'electrodes on top of each other') from None
                             
        # The first n rows are the element currents. The last k rows are the
        # subnet voltages for 1 A, which are the resistances.
        I_unit = X_unit[:n, :]
        R = X_unit[n:, :]
        
        # Check the solution. For real electrodes each resistance is above 0, 
        # and the effect of subnet 1 on subnet 2 is equal to that of 2 on 1. 
        # The discrete elements give this only approximately, so allow 5 %.
        size = np.sqrt(np.abs(np.outer(np.diag(R), np.diag(R))))
        if not np.all(np.isfinite(X_unit)) or np.any(np.diag(R) <= 0) \
           or np.any(np.abs(R - R.T) > 0.05*size):
            raise ValueError('The solution is not physically possible. Change '
                             'the element size or check for electrodes on top '
                             'of each other')
                             
        self.I_unit = I_unit
        self.R = (R + R.T)/2  # Remove the small difference between both sides
        self.set_currents(self.Ig)
        
    def set_currents(self, Ig):
        """ Set the current into each subnet and update the results
            Can be called any number of times after solve_model()
        
            Ig: List of currents, one for each subnet (A). Use complex numbers
                for currents with a phase angle. The voltages are then complex 
                numbers also.
        """
        if self.I_unit is None:
            raise Exception('Model not solved')
        Ig = np.array(Ig)
        if Ig.shape != (len(self.elements),):
            raise ValueError('One current is required for each subnet')
            
        # Multiply the results for 1 A by the currents and add them up
        self.Ig = list(Ig)
        self.I = self.I_unit @ Ig
        self.V = self.R @ Ig
        self.X = np.concatenate((self.I, self.V))[:, np.newaxis]
        
        # Surface potentials of the earlier currents are no longer valid
        self.XX = None
        self.YY = None
        self.Vg = None
        
    def resistance_matrix(self):
        """ Get resistances of the subnets and between them (ohm)
        
            Returns: Matrix R (k x k) for k subnets
                R[i,i]: Resistance of subnet i to remote earth
                R[i,j]: Voltage of subnet i when 1 A flows into subnet j. This
                        is the transfer resistance.
        """
        if self.R is None:
            raise Exception('Model not solved')
            
        return np.copy(self.R)
    
    def get_resistance(self):
        """Get overall resistance of grid"""
        
        if self.X is None:
            raise Exception('Model not solved')
        
        res = self.V / self.Ig
        return np.round(res, 3)
    
    def gpr(self):
        """ Calculate ground potential rise of grid
        """
        
        if self.V is None:
            raise Exception('Model not solved')
            
        return np.round(self.V, 3)
    
    def current_density(self):
        """ Find the current density at the surface of each electrode
            Compare the density with max_current_density(). Above that limit the
            soil can dry out during the fault, and the resistance rises.
        
            Returns: Dictionary with one entry for each electrode in each item.
                     Each conductor of a mesh is one electrode.
                subnet: Number of the subnet
                electrode: Number of the electrode within the subnet
                id: Name of the electrode
                current: Current given off to soil (A)
                surface: Surface in contact with soil (m2), see get_mesh()
                density: Size of the current divided by the surface (A/m2).
                         The formulae of the standards are for this average.
                metal_surface: Surface of the metal (m2). It is less than the
                               surface above if there is backfill.
                metal_density: Size of the current divided by the metal surface
                               (A/m2)
                layer_current, layer_surface, layer_density: The same as current,
                         surface and density, but for the part in each soil
                         layer. Arrays with one row for each electrode, and the
                         columns upper and lower layer. 0 if the electrode is
                         not in that layer. Uniform soil counts as upper.
                highest: Highest density of an element (A/m2). Current crowds
                         at ends and edges, so this value depends on the 
                         element size. For information only.
        """
        if self.X is None:
            raise Exception('Model not solved')
            
        mesh = self.get_mesh()
        element_density = np.abs(mesh['current'])/mesh['surface']
        element_layer = self.soil.layer_of(mesh['loc'][:, 2])
        
        items = ('subnet', 'electrode', 'id', 'current', 'surface', 'density', 
                 'metal_surface', 'metal_density', 'layer_current', 
                 'layer_surface', 'layer_density', 'highest')
        result = {item: [] for item in items}
        for subnet_no, subnet in enumerate(self.elements):
            for element_no, electrode in enumerate(subnet):
                # Elements of this electrode. There are none if the electrode
                # lies completely on another one. It then carries no current.
                selected = (mesh['subnet'] == subnet_no) \
                           & (mesh['electrode'] == element_no)
                current = np.sum(mesh['current'][selected])
                surface = np.sum(mesh['surface'][selected])
                found = np.any(selected)
                result['subnet'].append(subnet_no)
                result['electrode'].append(element_no)
                result['id'].append(electrode.id)
                result['current'].append(current)
                result['surface'].append(surface)
                result['density'].append(np.abs(current)/surface if found else 0)
                metal_surface = electrode.metal_surface()
                result['metal_surface'].append(metal_surface)
                result['metal_density'].append(np.abs(current)/metal_surface)
                
                # The same for the part in each layer
                parts = [selected & (element_layer == layer) for layer in ('upper', 'lower')]
                currents = [np.sum(mesh['current'][part]) for part in parts]
                surfaces = [np.sum(mesh['surface'][part]) for part in parts]
                result['layer_current'].append(currents)
                result['layer_surface'].append(surfaces)
                result['layer_density'].append([np.abs(I)/A if A > 0 else 0 
                                                for I, A in zip(currents, surfaces)])
                result['highest'].append(np.max(element_density[selected]) if found else 0)
                
        for item in items:
            if item != 'id':
                result[item] = np.array(result[item])
        return result
    
    def get_point_potential(self, loc):
        """ Get potential at a fixed location
        
            loc: Location for calculation. An array of many locations can be
                 passed, with the coordinates in the last axis.
        """
        if self.X is None:
            raise Exception('Model not solved')
            
        # Add up the potentials due to the current of each element and its images
        v = 0
        for slno, element in enumerate(self.discrete_elements):
            v += element.potential(loc, self.soil) * self.I[slno]
        return v
    
    def solve_surface_potential(self, grid=(20,20), 
                                xlim=(-20, 20), ylim=(-20, 20)):
        """ Solve for surface potentials on a uniform grid
        
            grid: (nx, ny) -> number of calculation points along x & y 
            xlim: x limits for calculation
            ylim: y limits for calculation
        """
        
        if self.X is None:
            raise Exception('Model not solved')
            
        X, Y = np.meshgrid(np.linspace(*xlim, grid[0]), 
                           np.linspace(*ylim, grid[1]))
        # Calculate all points of the grid together; z = 0 at the surface
        LOC = np.stack((X, Y, np.zeros(X.shape)), axis=2)
        V = self.get_point_potential(LOC)
        self.XX = X
        self.YY = Y
        self.Vg = V
        
    def solve_surface_potential_fast(self, grid=(20,20), 
                                     xlim=(-20, 20), ylim=(-20, 20), 
                                     save_results=True):
        """ Solve for surface potentials on a uniform grid
            Assumes sperical potential distribution of elements for fast 
            calculation 

            grid: (nx, ny) -> number of calculation points along x & y 
            xlim: x limits for calculation
            ylim: y limits for calculation
            save_results: True: Save results
                          False: Return voltage array on instead of saving the 
                                 results for external analysis
        """
        
        # Form calculation mesh
        XX, YY = np.meshgrid(np.linspace(*xlim, grid[0]), 
                             np.linspace(*ylim, grid[1]))
        VV = self.surface_potential_points(XX, YY)
        
        if save_results:
            self.XX = XX
            self.YY = YY
            self.Vg = VV
        else:
            return VV
        
    def surface_potential_points(self, x, y, progress=None):
        """ Find potential of the ground surface at any set of points
            Assumes sperical potential distribution of elements for fast 
            calculation 
            
            x, y: Arrays with the x and y coordinates of the points
            progress: Function to report progress, see generate_model()
            Returns: Array of potentials with the same shape as x and y
        """
        if self.X is None:
            raise Exception('Model not solved')
            
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)
        V = np.zeros(x.shape, dtype=self.I.dtype)
        
        # List of points (n x 3), with z = 0 at the surface
        LOC = np.column_stack((x.flatten(), y.flatten(), np.zeros(x.size)))
        
        # Solving the model gave the current of each element. The potential at a
        # point is the sum of current x potential for 1 A of all elements.
        n = len(self.discrete_elements)
        for slno, element in enumerate(self.discrete_elements):
            coeff = element.surface_potential(LOC, self.soil)
            V += self.I[slno] * coeff.reshape(x.shape)
            if progress is not None:
                progress((slno+1)/n)
        return V
        
    def surface_potential_map(self, x, y, progress=None):
        """ Find potential of the ground surface on a grid of points
        
            x: x coordinates of the grid columns
            y: y coordinates of the grid rows
            progress: Function to report progress, see generate_model()
            Returns: Array of potentials, V[row, column]
        """
        XX, YY = np.meshgrid(x, y)
        return self.surface_potential_points(XX, YY, progress)
        
    def touch_voltage_map(self, x, y, subnet=0, potential=None):
        """ Find voltage between a subnet and the ground surface on a grid
            This is a touch voltage where a person standing at the point can
            touch metal connected to the subnet. 
        
            x, y: Coordinates of the grid, see surface_potential_map()
            subnet: Number of the subnet to which the metal is connected
            potential: Result of surface_potential_map(x, y), if already known
            Returns: Array of voltages, V[row, column]
        """
        if potential is None:
            potential = self.surface_potential_map(x, y)
        return np.abs(self.V[subnet] - potential)
        
    def isolated_metal_voltage(self, points, spacing=0.1):
        """ Estimate the voltage of metal which is not connected to an electrode
            Examples are a fence or the frame of equipment standing on the
            ground without an earth connection.
        
            The metal gives off no current in total. Its voltage is thus between
            the highest and lowest potential of the ground under it. The average
            of the surface potential along the metal is used.
            
            points: Corner points (x, y) of the metal. Repeat the first point at
                    the end if the metal is closed, as in rectangle().
            spacing: Distance between the points used for the average (m)
            Returns: Voltage of the metal (V)
        """
        points = np.array(points, dtype=float)[:, :2]
        total = 0
        total_length = 0
        for start, end in zip(points[:-1], points[1:]):
            length = norm(end - start)
            if length == 0:
                continue
            # Divide into equal parts and use the potential at their centres
            n = max(1, int(np.ceil(length/spacing)))
            part = (np.arange(n) + 0.5)/n
            x = start[0] + part*(end[0] - start[0])
            y = start[1] + part*(end[1] - start[1])
            total += np.mean(self.surface_potential_points(x, y))*length
            total_length += length
        if total_length == 0:
            raise ValueError('At least two different points are required')
        return total/total_length
        
    def isolated_touch_voltage(self, points, reach=1, spacing=0.1, 
                               stand_inside=True):
        """ Estimate the highest touch voltage at metal which is not connected
            to an electrode
            
            This is an approximation, see isolated_metal_voltage(). Compared
            with models in which each fence post is an electrode, it was
            between 4 % low and 14 % high. Near the limit, model the posts as
            rods of a subnet without current instead.
            It is valid for metal which is connected over its whole length and
            stands on the ground at regular distances. Calculate sections of a
            fence which are insulated from each other one by one.
            
            points: Corner points (x, y), see isolated_metal_voltage()
            reach: Distance from the metal at which a person can stand (m)
            spacing: Distance between calculation points (m)
            stand_inside: False: Nobody can stand inside the corner points, as 
                          for the frame of equipment
            Returns:
                (location of highest touch voltage, highest touch voltage)
        """
        points = np.array(points, dtype=float)[:, :2]
        V_metal = self.isolated_metal_voltage(points, spacing)
        
        # Grid of points around the metal
        n_reach = int(np.ceil(round(reach/spacing, 9)))
        low = np.min(points, axis=0) - n_reach*spacing
        high = np.max(points, axis=0) + n_reach*spacing
        nx, ny = np.ceil(np.round((high - low)/spacing, 9)).astype(int) + 1
        XX, YY = np.meshgrid(low[0] + spacing*np.arange(nx), 
                             low[1] + spacing*np.arange(ny))
        x, y = XX.flatten(), YY.flatten()
        
        # Select the points within reach of any side of the metal
        within = np.zeros(len(x), dtype=bool)
        for start, end in zip(points[:-1], points[1:]):
            side = end - start
            length2 = side @ side
            if length2 == 0:
                continue
            # Closest point of the side: start + part*side
            part = ((x - start[0])*side[0] + (y - start[1])*side[1])/length2
            part = np.clip(part, 0, 1)
            distance = np.hypot(x - start[0] - part*side[0], 
                                y - start[1] - part*side[1])
            within |= distance <= reach + 1e-9
        if not stand_inside:
            within &= ~points_in_polygon(np.column_stack((x, y)), points)
        x, y = x[within], y[within]
        
        # Highest voltage between the metal and the ground
        V_touch = np.abs(V_metal - self.surface_potential_points(x, y))
        index = np.argmax(V_touch)
        return np.round((x[index], y[index]), 3), np.round(V_touch[index], 3)
        
    def step_voltage_map(self, x, y, step_size=1, progress=None, potential=None):
        """ Find step voltage on a grid of points
        
            x, y: Coordinates of the grid, see surface_potential_map(). The
                  spacing must be equal along x and y, and not more than half
                  of the step size. Use a quarter or less, see below.
            step_size: Step size for step voltage calculation (m)
            progress: Function to report progress, see generate_model()
            potential: Result of surface_potential_map(x, y), if already known.
                       Points less than one step from the edge of the grid then
                       have no value (nan), as the potential outside is not known.
            Returns: Array of voltages, V[row, column]. Each value is the highest
                     voltage to the points one step away, in 16 directions.
            
            Each step goes from one grid point to another, so its length is 
            rounded and the voltage is scaled to the step size. This gives an 
            error on a coarse grid. In a test with a 20 m grid it was 4 to 5 % too
            high for a spacing of half a step, and within 0.5 % for a quarter.
        """
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)
        
        # Check the spacing of the points
        spacing = x[1] - x[0]
        all_spacings = np.concatenate((np.diff(x), np.diff(y)))
        if np.any(np.abs(all_spacings - spacing) > 1e-6*spacing):
            raise ValueError('The points must be evenly spaced')
        if spacing > step_size/2*(1 + 1e-9):
            raise ValueError('The spacing must not be more than half a step')
        n = int(np.ceil(round(step_size/spacing, 9)))  # Points in one step
        
        if potential is not None:
            # Use the known potential, and remove the values near the edge
            potential = np.array(potential)
            if potential.shape != (len(y), len(x)):
                raise ValueError('potential must have a value for each point of the grid')
            V_step = self._get_step_voltages(potential, 1/spacing, step_size)
            result = np.full(potential.shape, np.nan)
            result[n:-n, n:-n] = V_step[n:-n, n:-n]
            return result
            
        # Extend the grid by one step on all sides, so that a step outwards
        # from the points at the edge is covered also
        margin = spacing*np.arange(1, n+1)
        x_ext = np.concatenate((x[0] - margin[::-1], x, x[-1] + margin))
        y_ext = np.concatenate((y[0] - margin[::-1], y, y[-1] + margin))
        V = self.surface_potential_map(x_ext, y_ext, progress)
        
        # Find step voltages and remove the added points
        V_step = self._get_step_voltages(V, 1/spacing, step_size)
        return V_step[n:-n, n:-n]
        
    def voltages_along_line(self, start, end, subnet=0, step_size=1, 
                            spacing=0.1, progress=None):
        """ Find the voltages at points along a straight line on the ground
        
            start, end: Ends of the line, (x, y) in m
            subnet: Number of the subnet for the touch voltage. It applies where
                    a person at the point can touch metal of this subnet.
            step_size: Step size for step voltage calculation (m)
            spacing: Largest distance between the points (m)
            progress: Function to report progress, see generate_model()
            Returns: Dictionary of arrays, with one value for each point
                distance: Distance from the start of the line (m)
                x, y: Coordinates (m)
                potential: Potential of the ground surface (V)
                touch: Voltage between the subnet and the ground surface (V)
                step: Highest voltage to a point one step away, in any 
                      direction and not only along the line (V)
        """
        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)
        length = norm(end - start)
        if length == 0:
            raise ValueError('The ends of the line must be different')
            
        # Step 1: Place points at equal distances, with one at each end
        n = int(np.ceil(round(length/spacing, 9))) + 1
        distance = np.linspace(0, length, n)
        x, y = start[:, np.newaxis] + np.outer((end - start)/length, distance)
        
        # Step 2: Around each point, add the points which are one step away in 
        # 16 directions. Row 0 has the points of the line, and each of the other
        # rows has the points in one direction.
        angles = 2*pi*np.arange(16)/16
        x_shift = np.append(0, step_size*np.cos(angles))
        y_shift = np.append(0, step_size*np.sin(angles))
        X = x + x_shift[:, np.newaxis]
        Y = y + y_shift[:, np.newaxis]
        
        # Step 3: Calculate all the potentials together, and compare them
        V = self.surface_potential_points(X, Y, progress)
        potential = V[0]
        return {'distance': distance, 'x': x, 'y': y, 'potential': potential,
                'touch': np.abs(self.V[subnet] - potential),
                'step': np.max(np.abs(V[1:] - potential), axis=0)}
        
    def _get_step_voltages(self, V, mesh_no, step_size):
        """ Find the highest voltage between each grid point and the points one
            step away from it
            
            V: Potentials on a grid, V[row, column]
            mesh_no: Number of grid points per m
            step_size: Step size (m)
            Returns: Array of step voltages. The values less than one step from
                     the edge of the grid are not valid.
        """
        # Compute step voltage array in various directions
        # Each direction is used forwards and backwards, 16 directions in all
        directions = np.array([(1,0) , (0,1),
                               (0.707,0.707), (-0.707, 0.707),
                               (0.5, 0.866), (-0.5, 0.866),
                               (0.866, 0.5), (-0.866, 0.5)])
        step_array = np.round(directions * mesh_no * step_size)
        V_steps = np.zeros((*V.shape, directions.shape[0]))
        for slno, shift_values in enumerate(step_array.astype('i')):
            x_shift, y_shift = shift_values
            # Shift the grid by one step, so that each point is compared with the
            # points one step ahead and one step behind
            # V is indexed [y, x]
            V0 = np.roll(V, (-y_shift, -x_shift), axis=(0, 1))
            V1 = np.roll(V, (y_shift, x_shift), axis=(0, 1))
            # Rounding the shift to whole samples changes the step length
            # slightly; scale the difference back to step_size.
            scale = step_size*mesh_no/np.hypot(x_shift, y_shift)
            V_steps[:,:,slno] = scale*np.maximum(np.absolute(V0-V),
                                                 np.absolute(V1-V))
            
        return np.max(V_steps, axis=2)
        
    def mesh_voltage(self, polygon_points, mesh_no=10, 
                     plot=False, plot_type='fill', levels=10, grid_spacing=1,
                     subnet=0):
        """ Find mesh voltage in the passed polygon
        
            Parameters:
                polygon: Corner points of polygon (m)
                mesh_no: Number of points per m for calculation
                plot: Plot mesh voltages
                plot_type: May take values 'contour', 'fill', 'values'
                levels: Number of levels for contour/ fill plot
                grid_spacing: Spacing of plot grid
            Returns:
                (location of max mesh voltage, maximum mesh voltage)
        """
        polygon_array = np.array(polygon_points)
        
        # Find limits of polygon and find voltages at corresponding mesh
        x0 = np.min(polygon_array[:,0])
        x1 = np.max(polygon_array[:,0])
        y0 = np.min(polygon_array[:,1]) + 1/mesh_no  # Hack to cutoff transition 
                                                     # from 0 to first point
        y1 = np.max(polygon_array[:,1])
        xlim = (x0,x1)
        ylim = (y0,y1)
        x_samples = int((x1-x0)*mesh_no) + 1
        y_samples = int((y1-y0)*mesh_no) + 1
        grid = (x_samples, y_samples)
        V = self.solve_surface_potential_fast(grid, xlim, ylim, 
                                              save_results=False)
        
        # Prepare mask with polygon
        xx, yy = np.meshgrid(np.linspace(x0, x1, x_samples),
                             np.linspace(y0, y1, y_samples))
        index_array = np.hstack((xx.flatten()[:,np.newaxis], 
                                 yy.flatten()[:,np.newaxis]))
        flags = points_in_polygon(index_array, polygon_array).reshape((grid[1], grid[0]))
             
        # Find mesh voltage from masked voltage
        # Use the size of the voltage. The difference is negative if the ground is 
        # at a higher voltage than the subnet, and complex for complex currents.
        V_masked = np.abs(self.gpr()[subnet] - V) * flags
        v_max = np.max(V_masked)
        index_max = np.where(V_masked == v_max)
        loc_max = (xx[index_max][0], yy[index_max][0])
        
        # Plot if called for
        if plot:
            self.plot_surface_potential(xlim, ylim, plot_type=plot_type, 
                                        plot_data=(xx, yy, V_masked), 
                                        title='Mesh voltage profile',
                                        levels=levels, 
                                        grid_spacing=grid_spacing)
                                    
        return np.round(loc_max, 3), np.round(v_max, 3)
        
    def step_voltage(self, polygon_points, mesh_no=14, step_size=1, 
                     plot=False, plot_type='fill', levels=10, grid_spacing=1):
        """ Find step voltage in the passed polygon
            Function shifts voltage mesh grids in 8 directions for evaluation
            of step voltage at various points
            
            Parameters:
                polygon: Corner points of polygon (m)
                mesh_no: Number of points per m for calculation
                step_size: Step size for step voltage calculation (m)
                plot: Plot mesh voltages
                plot_type: May take values 'contour', 'fill', 'values'
                levels: Number of levels for contour/ fill plot
                grid_spacing: Spacing of plot grid
            Returns:
                (location of max step voltage, maximum step voltage)
        """
        polygon_array = np.array(polygon_points)
        offset = step_size  # Offset for computation 
        
        # Find limits of polygon and find voltages at corresponding mesh
        # Sample spacing is exactly 1/mesh_no and the grid starts one step
        # outside the polygon, so polygon corners lie on grid points and a
        # shift of mesh_no*step_size samples is one step long.
        x0 = np.min(polygon_array[:,0]) - offset
        y0 = np.min(polygon_array[:,1]) - offset
        x_samples = int(np.ceil(round((np.max(polygon_array[:,0]) + offset
                                       - x0)*mesh_no, 9))) + 1
        y_samples = int(np.ceil(round((np.max(polygon_array[:,1]) + offset
                                       - y0)*mesh_no, 9))) + 1
        x1 = x0 + (x_samples - 1)/mesh_no
        y1 = y0 + (y_samples - 1)/mesh_no
        xlim = (x0, x1)
        ylim = (y0, y1)
        grid = (x_samples, y_samples)
        V = self.solve_surface_potential_fast(grid, xlim, ylim, 
                                              save_results=False)
        
        # Prepare mask with polygon
        xx, yy = np.meshgrid(np.linspace(x0, x1, x_samples),
                             np.linspace(y0, y1, y_samples))
        index_array = np.hstack((xx.flatten()[:,np.newaxis], 
                                 yy.flatten()[:,np.newaxis]))
        flags = points_in_polygon(index_array, polygon_array).reshape((grid[1], grid[0]))
        
        # Compute step voltage array in various directions
        V_step = self._get_step_voltages(V, mesh_no, step_size)
        
        # Mask required values
        V_masked = V_step * flags
        v_max = np.max(V_masked)
        index_max = np.where(V_masked == v_max)
        loc_max = (xx[index_max][0], yy[index_max][0])
        
        # Plot if called for
        if plot:
            self.plot_surface_potential(xlim, ylim, plot_type=plot_type, 
                                        plot_data=(xx, yy, V_masked), 
                                        title='Step voltage profile',
                                        levels=levels, 
                                        grid_spacing=grid_spacing)
        return np.round(loc_max, 3), np.round(v_max, 3)
        
    def plot_surface_potential(self, xlim=(-20, 20), ylim=(-20, 20), 
                               plot_type='fill', levels=10, grid_spacing=1, 
                               plot_data=None, 
                               title='Surface potential distribution',
                               show=True):
        """ Plot surface potential evaluated using solve_surface_potential(...) 
            or solve_surface_potential_fast(...)
        
            xlim: x limits for plot
            ylim: y limits for plot            
            plot_type: May take values 'contour', 'fill', 'values'
            levels: Number of levels for contour/ fill plot
            grid_spacing: Spacing of plot grid
            plot_data: (xx, yy, v) -> use custom plot data
            title: Display title
            show: True: Display the plot now. False: Only draw it, so that it 
                  can be changed or saved first
            Returns: Matplotlib axes of the plot
        """
        
        if plot_data is None:
            if self.Vg is None:
                raise Exception('Surface potential not solved')
            XX = self.XX
            YY = self.YY
            V = self.Vg
        else:
            XX, YY, V = plot_data
        V = _plot_values(V)
            
        plt = _import_pyplot()
        ax = plt.figure().add_subplot()
        
        # Plot surface potential
        if plot_type == 'fill':
            contour_plot = ax.contourf(XX, YY, V, levels, cmap="plasma")
            cbar = plt.colorbar(contour_plot)
            # cbar.set_label('Volts', loc='bottom')
        elif plot_type == 'values':
            ax.scatter(XX, YY, color='blue', marker='.')  # plot points
            for i in range(XX.shape[0]):
                for j in range(XX.shape[1]):
                    value = round(V[i,j])
                    ax.annotate(str(value),xy=(XX[i,j], YY[i,j]))
        elif plot_type == 'contour':
            contour_plot = ax.contour(XX, YY, V, levels, cmap="plasma")
            ax.clabel(contour_plot, inline=True)

        
        self._draw_electrodes(ax)
        
        ax.set_xticks(np.arange(*xlim, grid_spacing))
        ax.set_yticks(np.arange(*ylim, grid_spacing))
        ax.grid()
        ax.set(xlim=xlim, ylim=ylim, xlabel='X', ylabel='Y')
        ax.set_aspect('equal')  # 1 m is equally long along x and y
        ax.set_title(title)
        if show:
            plt.show()
        return ax
    
    def plot_voltages_along_line(self, start, end, subnet=0, step_size=1, 
                                 spacing=0.1, title='Voltages along line',
                                 show=True):
        """ Plot surface potential, touch and step voltage along a line
        
            start, end, subnet, step_size, spacing: see voltages_along_line()
            title: Display title
            show: True: Display the plot now. False: Only draw it, so that it 
                  can be changed or saved first
            Returns: Matplotlib axes of the plot
        """
        line = self.voltages_along_line(start, end, subnet=subnet, 
                                        step_size=step_size, spacing=spacing)
        
        plt = _import_pyplot()
        ax = plt.figure().add_subplot()
        # These colours can also be told apart by colour-blind persons
        ax.plot(line['distance'], _plot_values(line['potential']), 
                color='#257de0', linewidth=2, label='Surface potential')
        ax.plot(line['distance'], line['touch'], 
                color='#f47230', linewidth=2, label='Touch voltage')
        ax.plot(line['distance'], line['step'], 
                color='#00b894', linewidth=2, 
                label='Step voltage, %g m' % step_size)
        ax.set(xlabel='Distance from start of line (m)', ylabel='Voltage (V)')
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        if show:
            plt.show()
        return ax
        
    def plot_geometry_3d(self, xlim=(-20, 20), ylim=(-20, 20), zlim=(-5, 5), 
                         ground=True, ground_pot=False, 
                         current_distribution=False, 
                         normal=False, normal_scale=0.5, 
                         title='Problem geometry', layer=True, show=True):
        """ Display problem geometry and solutions in 3D
           
            xlim: x limits for plot
            ylim: y limits for plot   
            zlim: z limits for plot
            ground: Display ground
            ground_pot: Plot surface potential
            current_distribution: Plot current distribution
            normal: Show discrete element normal vectors
            normal_scale: Discrete element normal vector scale
            title: Display title
            layer: Display the place where the two soil layers meet, if there are
                   two and the depth is within zlim
            show: True: Display the plot now. False: Only draw it, so that it 
                  can be changed or saved first
            Returns: Matplotlib axes of the plot
        """
        
        if ((ground_pot is True) or (current_distribution is True) \
           or (normal is True)) and self.X is None:
            raise Exception('Model not solved')
            
        plt = _import_pyplot()
        ax = plt.figure().add_subplot(projection='3d')
        
        if ground:
            # Plot XY plane
            X, Y = np.meshgrid(np.linspace(*xlim), np.linspace(*ylim))
            Z = X*0
            ax.plot_surface(X, Y, Z, alpha=0.1, color='blue')
            
        depth = self.soil.layer_depth
        if layer and depth is not None and -depth >= zlim[0]:
            # Plot the bottom of the upper soil layer
            X, Y = np.meshgrid(np.linspace(*xlim), np.linspace(*ylim))
            ax.plot_surface(X, Y, X*0 - depth, alpha=0.2, color='brown')
        
        if ground_pot:
            # Plot surface voltage contour
            contour_plot = ax.contourf(self.XX, self.YY, _plot_values(self.Vg), zdir='z', 
                                       offset=0, cmap="plasma", alpha=0.7)
            cbar = plt.colorbar(contour_plot, pad=0.1)
            # cbar.set_label('Volts', loc='bottom')
            
        # Plot direction vectors for discrete elements
        if normal:
            X = []
            Y = []
            Z = []
            U = []
            V = []
            W = []    
            for desc_element in self.discrete_elements:
                if isinstance(desc_element, DiscreteElementPlate):
                    x, y, z = desc_element.loc
                    u, v, w = desc_element.normal
                    X.append(x)
                    Y.append(y)
                    Z.append(z)
                    U.append(u*normal_scale)
                    V.append(v*normal_scale)
                    W.append(w*normal_scale)
            ax.quiver(X, Y, Z, U, V, W)  # quiver
        
        if current_distribution:
            # Plot problem geometry with current as weight
            X = []
            Y = []
            Z = []
            for slno, element in enumerate(self.discrete_elements):
                loc = element.loc
                X.append(loc[0])
                Y.append(loc[1])
                Z.append(loc[2])
            scat_plot = ax.scatter(X, Y, Z, c=_plot_values(self.I), s=5, cmap='viridis')
            cbar = plt.colorbar(scat_plot, pad=0.1)
            # cbar.set_label('Amps', loc='bottom')
        else:
            self._draw_electrodes(ax, in_3d=True)
            
        # Set plot general properties    
        ax.set(xlim=xlim, ylim=ylim, zlim=zlim,
               xlabel='X', ylabel='Y', zlabel='Z')
        ax.set_title(title)
        if show:
            plt.show()
        return ax
        
    def _draw_electrodes(self, ax, in_3d=False):
        """ Draw the electrodes as lines, each subnet in its own colour
        
            ax: Matplotlib axes
            in_3d: True: The axes are 3D. False: The electrodes are seen from 
                   above
        """
        # The colours are repeated if there are more subnets than colours
        for subnet, style in zip(self.elements, cycle(plot_cycler())):
            for element in subnet:
                X, Y, Z = element.outline().T
                if in_3d:
                    ax.plot(X, Y, Z, **style, linewidth=eplot_linewidth)
                else:
                    ax.plot(X, Y, **style, linewidth=eplot_linewidth)
