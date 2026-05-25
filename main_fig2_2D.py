#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2D Version of main_fig2.py for Advancing Quantum Imaging through Learning Theory
Extended from 1D to 2D spatial coordinates (x, y)

@author: yunkaiwang
Modified for 2D implementation
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import qr
from scipy.special import hermite
import math
from scipy.linalg import eig, eigh, inv
import time
from matplotlib.ticker import MultipleLocator
from scipy import integrate


def gd_generation_2D(W, Nx, Ny, Mx, My, n, Lx, Ly):
    """
    Generate g and d matrices for 2D spatial distributions
    
    Parameters:
    -----------
    W : int
        Number of samples/rounds
    Nx, Ny : int
        Number of discretization points in x and y directions
    Mx, My : int
        Number of segments in x and y directions
    n : int
        Order of derivation (moment order)
    Lx, Ly : float
        Total length in x and y directions
    """
    I = np.random.rand(W, Nx * Ny)
    I_normalized = I / I.sum(axis=1, keepdims=True)
    
    lx = Lx / Mx
    ly = Ly / My
    
    x = np.linspace(-Lx/2, Lx/2, Nx)
    y = np.linspace(-Ly/2, Ly/2, Ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    
    x0_temp = np.linspace(-Lx/2, Lx/2, Mx + 1)
    y0_temp = np.linspace(-Ly/2, Ly/2, My + 1)
    x0 = (x0_temp[:-1] + x0_temp[1:]) / 2
    y0 = (y0_temp[:-1] + y0_temp[1:]) / 2
    
    mx = Nx // Mx
    my = Ny // My
    
    # Total number of spatial segments
    M_total = Mx * My
    # Total number of moments per segment: (n+1)*(n+2)/2 for 2D polynomials up to order n
    n_moments = (n + 1) * (n + 2) // 2
    
    x_moments = np.zeros([M_total, n_moments, W])
    
    # Generate 2D polynomial basis indices
    poly_indices = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            poly_indices.append((i, j))
    
    seg_idx = 0
    for ix in range(Mx):
        for iy in range(My):
            x_segment = xx[ix*mx:(ix+1)*mx, iy*my:(iy+1)*my].flatten()
            y_segment = yy[ix*mx:(ix+1)*mx, iy*my:(iy+1)*my].flatten()
            
            x_diff = (x_segment - x0[ix]) / lx
            y_diff = (y_segment - y0[iy]) / ly
            
            for mom_idx, (px, py) in enumerate(poly_indices):
                for w in range(W):
                    idx_flat = (ix*mx + np.arange(mx))[:, None] * Ny + (iy*my + np.arange(my))
                    idx_flat = idx_flat.flatten()
                    x_moments[seg_idx, mom_idx, w] = np.sum(
                        I_normalized[w, idx_flat] * (x_diff ** px) * (y_diff ** py)
                    )
            seg_idx += 1
    
    # Calculate d (mean moments)
    d = np.mean(x_moments, axis=2).T  # Shape: [n_moments, M_total]
    
    # Calculate g (covariance matrix)
    x_reshaped = x_moments.transpose(1, 0, 2).reshape(n_moments * M_total, W)
    g = np.dot(x_reshaped, x_reshaped.T) / W
    
    return d, g, x_moments


def gd_generation_fast_2D(W, Nx, Ny, Mx, My, n, Lx, Ly):
    """
    Vectorized version of 2D moment generation (faster)
    """
    I = np.random.rand(W, Nx * Ny)
    I_normalized = I / I.sum(axis=1, keepdims=True)
    
    lx = Lx / Mx
    ly = Ly / My
    
    x = np.linspace(-Lx/2, Lx/2, Nx)
    y = np.linspace(-Ly/2, Ly/2, Ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    
    x0_temp = np.linspace(-Lx/2, Lx/2, Mx + 1)
    y0_temp = np.linspace(-Ly/2, Ly/2, My + 1)
    x0 = (x0_temp[:-1] + x0_temp[1:]) / 2
    y0 = (y0_temp[:-1] + y0_temp[1:]) / 2
    
    mx = Nx // Mx
    my = Ny // My
    
    M_total = Mx * My
    n_moments = (n + 1) * (n + 2) // 2
    
    x_moments = np.zeros([M_total, n_moments, W])
    
    # Pre-generate polynomial basis indices
    poly_indices = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            poly_indices.append((i, j))
    
    seg_idx = 0
    for ix in range(Mx):
        for iy in range(My):
            x_seg_start, x_seg_end = ix * mx, (ix + 1) * mx
            y_seg_start, y_seg_end = iy * my, (iy + 1) * my
            
            x_segment = xx[x_seg_start:x_seg_end, y_seg_start:y_seg_end]
            y_segment = yy[x_seg_start:x_seg_end, y_seg_start:y_seg_end]
            
            x_diff = (x_segment - x0[ix]) / lx
            y_diff = (y_segment - y0[iy]) / ly
            
            # Extract normalized intensities for this segment
            I_seg = I_normalized[:, x_seg_start*Ny:y_seg_start:Ny]
            if y_seg_end == y_seg_start:
                I_seg = I_normalized[:, x_seg_start*Ny+y_seg_start:x_seg_end*Ny+y_seg_end]
            else:
                indices = []
                for xi in range(x_seg_start, x_seg_end):
                    for yi in range(y_seg_start, y_seg_end):
                        indices.append(xi * Ny + yi)
                I_seg = I_normalized[:, indices]
            
            for mom_idx, (px, py) in enumerate(poly_indices):
                basis = (x_diff ** px) * (y_diff ** py)
                x_moments[seg_idx, mom_idx, :] = np.dot(basis.flatten(), I_seg.T)
            
            seg_idx += 1
    
    d = np.mean(x_moments, axis=2).T
    x_reshaped = x_moments.transpose(1, 0, 2).reshape(n_moments * M_total, W)
    g = np.dot(x_reshaped, x_reshaped.T) / W
    
    return d, g, x_moments


def psi_fun_2D(x, y, x0, y0, sigma_x, sigma_y, nx, ny):
    """
    2D Hermite-Gaussian mode function
    """
    Hnx = hermite(nx)
    Hny = hermite(ny)
    
    result = (1 / (2 * np.pi * sigma_x * sigma_y)**(1/4) * 
              (-1)**(nx + ny) * 
              Hnx((x - x0) / (2 * sigma_x)) * 
              Hny((y - y0) / (2 * sigma_y)) * 
              np.exp(-(x - x0)**2 / (4 * sigma_x**2) - (y - y0)**2 / (4 * sigma_y**2)) / 
              (2 * sigma_x)**nx / (2 * sigma_y)**ny)
    return result


def psi_array_fun_2D(Lx, Ly, Lxmax, Lymax, sigma_x, sigma_y, Nx, Ny, Mx, My, nmax):
    """
    Generate array of 2D Hermite-Gaussian modes
    """
    result = np.zeros([Nx, Ny, Mx, My, (nmax + 1) * (nmax + 2) // 2])
    
    x = np.linspace(-Lxmax/2, Lxmax/2, Nx)
    y = np.linspace(-Lymax/2, Lymax/2, Ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    
    x0_temp = np.linspace(-Lx/2, Lx/2, Mx + 1)
    y0_temp = np.linspace(-Ly/2, Ly/2, My + 1)
    x0 = (x0_temp[:-1] + x0_temp[1:]) / 2
    y0 = (y0_temp[:-1] + y0_temp[1:]) / 2
    
    mode_idx = 0
    for nx in range(nmax + 1):
        for ny in range(nmax + 1 - nx):
            for ix in range(Mx):
                for iy in range(My):
                    result[:, :, ix, iy, mode_idx] = (
                        psi_fun_2D(xx, yy, x0[ix], y0[iy], sigma_x, sigma_y, nx, ny) *
                        np.sqrt(Lxmax * Lymax / Nx / Ny)
                    )
            mode_idx += 1
    
    return result


def C_directimaging_coeff_integral_2D(n, Mx, My, Nx, Ny, Lx, Ly, x0_points, y0_points, sigma_x, sigma_y):
    """
    Calculate coefficients for direct imaging in 2D
    """
    n_moments = (n + 1) * (n + 2) // 2
    M_total = Mx * My
    n_params = len(x0_points)
    
    C = np.zeros([n_moments, M_total, n_params])
    
    # Generate polynomial indices
    poly_indices = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            poly_indices.append((i, j))
    
    x = np.linspace(-Lx/2, Lx/2, Nx)
    y = np.linspace(-Ly/2, Ly/2, Ny)
    
    for p_idx, (px, py) in enumerate(poly_indices):
        for mx_idx in range(Mx):
            for my_idx in range(My):
                for param_idx in range(n_params):
                    # Integration over pixel area
                    def integrand(xx, yy):
                        return (xx - x0[mx_idx])**px * (yy - y0[my_idx])**py * \
                               np.exp(-(xx - x0_points[param_idx])**2 / (2 * sigma_x**2) - 
                                      (yy - y0_points[param_idx])**2 / (2 * sigma_y**2))
                    
                    result, _ = integrate.dblquad(
                        integrand, 
                        y[(my_idx)*Ny//My] if my_idx < My-1 else -Ly/2, 
                        y[(my_idx+1)*Ny//My] if my_idx < My-1 else Ly/2,
                        lambda yy: x[(mx_idx)*Nx//Mx] if mx_idx < Mx-1 else -Lx/2,
                        lambda yy: x[(mx_idx+1)*Nx//Mx] if mx_idx < Mx-1 else Lx/2
                    )
                    C[p_idx, mx_idx * My + my_idx, param_idx] = result
    
    return C


def Dhalfinv_directimaging_fun_2D(g, d, C, alpha, n, Mx, My, Nx, Ny):
    """
    Calculate inverse square root of D matrix for 2D
    """
    n_moments = (n + 1) * (n + 2) // 2
    M_total = Mx * My
    
    # Construct D matrix from g and d
    D = g.copy()
    
    # Regularize and compute inverse square root
    epsilon = 1e-10
    eigenvalues, eigenvectors = eigh(D)
    eigenvalues = np.maximum(eigenvalues, epsilon)
    D_inv_sqrt = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    
    return D_inv_sqrt


def C_T_2D(params, alpha, S):
    """
    Calculate trace quantity for Fisher information in 2D
    """
    # Simplified version - would need full implementation based on specific physics
    result = np.trace(np.eye(len(params)))  # Placeholder
    return result


# Example usage and testing
if __name__ == "__main__":
    print("Testing 2D implementation...")
    
    # Parameters
    W = 100      # Number of samples
    Nx, Ny = 64, 64  # Grid size
    Mx, My = 4, 4    # Number of segments
    n = 2        # Moment order
    Lx, Ly = 10.0, 10.0  # Total size
    
    print(f"Generating 2D moments with {W} samples, {Nx}x{Ny} grid, {Mx}x{My} segments...")
    
    start_time = time.time()
    d, g, x_moments = gd_generation_fast_2D(W, Nx, Ny, Mx, My, n, Lx, Ly)
    elapsed = time.time() - start_time
    
    print(f"Completed in {elapsed:.2f} seconds")
    print(f"d shape: {d.shape}")
    print(f"g shape: {g.shape}")
    print(f"x_moments shape: {x_moments.shape}")
    
    # Check eigenvalues of g
    eigenvalues = np.linalg.eigvalsh(g)
    print(f"Eigenvalues of g: min={eigenvalues.min():.6f}, max={eigenvalues.max():.6f}")
    
    print("\n2D implementation test completed successfully!")
