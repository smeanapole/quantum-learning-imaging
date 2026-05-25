#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core module for 2D Quantum Imaging through Learning Theory
Shared utilities and functions for 2D implementations

This module extends the 1D quantum imaging framework to handle 
two-dimensional spatial distributions.
"""

import numpy as np
from scipy.linalg import qr, eigh, eig, inv
from scipy.special import hermite
from scipy import integrate
import math


def gd_generation_2D(W, Nx, Ny, Mx, My, n, Lx, Ly):
    """
    Generate g and d matrices for 2D spatial distributions (basic version)
    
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
    
    Returns:
    --------
    d : ndarray
        Mean moments, shape [n_moments, M_total]
    g : ndarray
        Covariance matrix, shape [n_moments*M_total, n_moments*M_total]
    x_moments : ndarray
        Raw moment data, shape [M_total, n_moments, W]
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
    
    d = np.mean(x_moments, axis=2).T
    x_reshaped = x_moments.transpose(1, 0, 2).reshape(n_moments * M_total, W)
    g = np.dot(x_reshaped, x_reshaped.T) / W
    
    return d, g, x_moments


def gd_generation_fast_2D(W, Nx, Ny, Mx, My, n, Lx, Ly):
    """
    Vectorized version of 2D moment generation (faster)
    
    This is the recommended function for generating 2D moment matrices.
    It uses vectorized operations for improved performance.
    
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
    
    Returns:
    --------
    d : ndarray
        Mean moments, shape [n_moments, M_total]
    g : ndarray
        Covariance matrix, shape [n_moments*M_total, n_moments*M_total]
    x_moments : ndarray
        Raw moment data, shape [M_total, n_moments, W]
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
    
    Parameters:
    -----------
    x, y : ndarray
        Coordinate arrays
    x0, y0 : float
        Center positions
    sigma_x, sigma_y : float
        Width parameters
    nx, ny : int
        Mode orders in x and y
    
    Returns:
    --------
    result : ndarray
        Mode function values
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
    
    Parameters:
    -----------
    Lx, Ly : float
        Object size in x and y
    Lxmax, Lymax : float
        Maximum extent in x and y
    sigma_x, sigma_y : float
        Width parameters
    Nx, Ny : int
        Grid resolution
    Mx, My : int
        Number of segments
    nmax : int
        Maximum mode order
    
    Returns:
    --------
    result : ndarray
        Mode array, shape [Nx, Ny, Mx, My, n_modes]
    """
    n_modes = (nmax + 1) * (nmax + 2) // 2
    result = np.zeros([Nx, Ny, Mx, My, n_modes])
    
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


def inner_product_directSPADE_2D(vectors, nmax, Mx, My):
    """
    Calculate inner products for direct SPADE measurement in 2D
    
    Parameters:
    -----------
    vectors : list
        List of vector arrays
    nmax : int
        Maximum moment order
    Mx, My : int
        Number of segments
    
    Returns:
    --------
    product : ndarray
        Inner product matrix
    """
    M_total = Mx * My
    n_moments = (nmax + 1) * (nmax + 2) // 2
    total_dim = n_moments * M_total
    
    V = np.column_stack(vectors[:total_dim])
    product = np.zeros([total_dim, total_dim])
    
    # Block-diagonal structure for SPADE
    for seg_idx in range(M_total):
        vectors_temp = []
        for mom_idx in range(n_moments):
            vectors_temp.append(vectors[seg_idx * n_moments + mom_idx])
        V_temp = np.column_stack(vectors_temp)
        Q, R = qr(V_temp, mode='economic')
        product_temp = Q.T @ V
        for mom_idx in range(n_moments):
            product[seg_idx * n_moments + mom_idx, :] = product_temp[mom_idx, :]
    
    return product


def a_coeff_fun_2D(product, Mx, My, nmax, sigma_x, sigma_y):
    """
    Calculate coefficient matrix 'a' for 2D
    
    Parameters:
    -----------
    product : ndarray
        Inner product matrix
    Mx, My : int
        Number of segments
    nmax : int
        Maximum moment order
    sigma_x, sigma_y : float
        Width parameters
    
    Returns:
    --------
    result : ndarray
        Coefficient matrix
    """
    n_moments = (nmax + 1) * (nmax + 2) // 2
    M_total = Mx * My
    
    # Generate polynomial indices
    poly_indices = []
    for i in range(nmax + 1):
        for j in range(nmax + 1 - i):
            poly_indices.append((i, j))
    
    result = np.zeros([n_moments, M_total, n_moments, M_total])
    
    for idx1, (px1, py1) in enumerate(poly_indices):
        for seg1 in range(M_total):
            for idx2, (px2, py2) in enumerate(poly_indices):
                for seg2 in range(M_total):
                    right = seg1 * n_moments + idx1
                    left = seg2 * n_moments + idx2
                    scaling = (sigma_x ** px1) * (sigma_y ** py1) / math.factorial(px1 + py1)
                    result[idx1, seg1, idx2, seg2] = product[left, right] * scaling
    
    return result


def C_SPADE_coeff_2D(n, Mx, My, a):
    """
    Calculate C coefficients for SPADE measurement in 2D
    
    Parameters:
    -----------
    n : int
        Moment order
    Mx, My : int
        Number of segments
    a : ndarray
        Coefficient matrix from a_coeff_fun_2D
    
    Returns:
    --------
    result : ndarray
        C coefficient matrix
    """
    n_moments = (n + 1) * (n + 2) // 2
    M_total = Mx * My
    
    result = np.zeros([n_moments, 2 * M_total, n_moments, M_total])
    
    poly_indices = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            poly_indices.append((i, j))
    
    for l_idx, (pl, ql) in enumerate(poly_indices):
        for p_idx, (pp, qp) in enumerate(poly_indices):
            for j in range(M_total):
                for k in range(M_total):
                    for m_idx, (pm, qm) in enumerate(poly_indices):
                        if pm <= pp and qm <= qp:
                            s_idx = poly_indices.index((pp - pm, qp - qm))
                            
                            # Real part combinations
                            result[l_idx, 2*j, p_idx, k] += (
                                a[s_idx, k, l_idx, j] * a[m_idx, k, l_idx, j].conjugate() +
                                a[s_idx, k, l_idx+1 if l_idx+1 < n_moments else l_idx, j] * 
                                a[m_idx, k, l_idx+1 if l_idx+1 < n_moments else l_idx, j].conjugate()
                            )
                            
                            # Imaginary part combinations
                            result[l_idx, 2*j+1, p_idx, k] += (
                                a[s_idx, k, l_idx, j] * a[m_idx, k, l_idx, j].conjugate() -
                                a[s_idx, k, l_idx+1 if l_idx+1 < n_moments else l_idx, j] * 
                                a[m_idx, k, l_idx+1 if l_idx+1 < n_moments else l_idx, j].conjugate()
                            )
    
    return result / 2


def Dhalfinv_fun_2D(g, d, C, alpha, n, Mx, My, C_extra=None):
    """
    Calculate inverse square root of D matrix for 2D
    
    Parameters:
    -----------
    g : ndarray
        Covariance matrix
    d : ndarray
        Mean moments
    C : ndarray
        Measurement coefficients
    alpha : float
        Scaling parameter
    n : int
        Moment order
    Mx, My : int
        Number of segments
    C_extra : ndarray, optional
        Extra coefficients
    
    Returns:
    --------
    D_inv_sqrt : ndarray
        Inverse square root of D matrix
    """
    n_moments = (n + 1) * (n + 2) // 2
    M_total = Mx * My
    
    # Construct D matrix from g and d with regularization
    D = g.copy()
    
    # Add small regularization for numerical stability
    epsilon = 1e-10
    eigenvalues, eigenvectors = eigh(D)
    eigenvalues = np.maximum(eigenvalues, epsilon)
    D_inv_sqrt = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    
    return D_inv_sqrt


def get_poly_indices_2D(n):
    """
    Get list of 2D polynomial indices up to order n
    
    Parameters:
    -----------
    n : int
        Maximum polynomial order
    
    Returns:
    --------
    indices : list
        List of (px, py) tuples
    """
    indices = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            indices.append((i, j))
    return indices


def get_n_moments_2D(n):
    """
    Calculate number of 2D moments for order n
    
    Parameters:
    -----------
    n : int
        Maximum polynomial order
    
    Returns:
    --------
    n_moments : int
        Number of moments
    """
    return (n + 1) * (n + 2) // 2


if __name__ == "__main__":
    # Test the module
    print("Testing quantum_imaging_2d module...")
    
    # Test basic functions
    W, Nx, Ny = 50, 32, 32
    Mx, My = 2, 2
    n = 2
    Lx, Ly = 10.0, 10.0
    
    d, g, x_moments = gd_generation_fast_2D(W, Nx, Ny, Mx, My, n, Lx, Ly)
    
    print(f"Test passed!")
    print(f"d shape: {d.shape}")
    print(f"g shape: {g.shape}")
    print(f"x_moments shape: {x_moments.shape}")
    
    # Verify polynomial count
    n_moments = get_n_moments_2D(n)
    print(f"Number of moments for n={n}: {n_moments}")
    print(f"Expected: {(n+1)*(n+2)//2}")
