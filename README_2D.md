# Code Repository for *Advancing Quantum Imaging through Learning Theory* - 2D Extension

This repository contains the source code used to generate all results presented in the paper *Advancing Quantum Imaging through Learning Theory*, extended from 1D to 2D spatial coordinates. The scripts reproduce every figure in both the main text and the Supplemental Material using two-dimensional spatial distributions.

## Overview

The original implementation handled 1D spatial distributions (single coordinate y). This 2D extension generalizes the approach to handle two-dimensional spatial coordinates (x, y), enabling analysis of more complex quantum imaging scenarios with planar source distributions.

### Key Changes from 1D to 2D:

1. **Spatial Coordinates**: Extended from single coordinate `y` to 2D grid `(x, y)`
2. **Moment Generation**: Changed from 1D moments (powers of y) to 2D moments (polynomials in x and y)
3. **Segment Grid**: Changed from M segments to Mx × My rectangular segments
4. **Basis Functions**: Extended Hermite-Gaussian modes to 2D separable form
5. **Moment Count**: For order n, changed from n moments per segment to (n+1)(n+2)/2 moments per segment

## File Organization

The scripts are organized to reproduce every figure in both the main text and the Supplemental Material:

- **Main Text Figures**: `main_fig*_2D.py`  
- **Supplemental Material Figures**: `SM_fig*_2D.py`  
- **Core Module**: `quantum_imaging_2d.py` (shared utilities)

Expected output: plots corresponding to the figures in the paper (2D versions).  
Expected runtime: less than 24 hours on a normal desktop computer (increased due to 2D complexity).

## System Requirements

- **Programming language**: Python 3.12  
- **Dependencies**: 
  - NumPy (v1.26.4+)
  - SciPy (v1.13.1+)
  - Matplotlib (v3.9.2+)
  - scikit-learn (v1.5.1+)
- **Non-standard hardware**: None (runs on a normal desktop/laptop computer)  
- **Operating systems tested**: Windows 11, Linux

## Installation Guide

Clone this repository and install the required dependencies:  

```bash
git clone https://github.com/ykwang-phys/quantum-learning-imaging-2d
cd quantum-learning-imaging-2d
pip install numpy scipy matplotlib scikit-learn
```

Typical installation time: less than 5 minutes on a normal desktop computer.

## Usage

### Running 2D Scripts

To run the 2D version of any figure script:

```bash
python main_fig2_2D.py    # Main Figure 2 (2D version)
python SM_fig1_2D.py      # Supplemental Figure 1 (2D version)
```

### Parameter Configuration

Key parameters for 2D simulations:

- `W`: Number of samples/rounds
- `Nx, Ny`: Grid resolution in x and y directions
- `Mx, My`: Number of segments in x and y directions  
- `n`: Moment order (polynomial degree)
- `Lx, Ly`: Total physical size in x and y directions
- `sigma_x, sigma_y`: Gaussian width parameters

Example configuration:
```python
W = 100          # samples
Nx, Ny = 64, 64  # grid points
Mx, My = 4, 4    # segments
n = 2            # moment order
Lx, Ly = 10.0, 10.0  # physical size
```

## Core Functions (2D Implementation)

### gd_generation_fast_2D
Vectorized generation of 2D moment matrices g and d from random intensity distributions.

**Parameters:**
- `W`: Number of samples
- `Nx, Ny`: Grid dimensions
- `Mx, My`: Number of segments
- `n`: Moment order
- `Lx, Ly`: Physical dimensions

**Returns:**
- `d`: Mean moments [n_moments, M_total]
- `g`: Covariance matrix [n_moments*M_total, n_moments*M_total]
- `x_moments`: Raw moment data [M_total, n_moments, W]

### psi_array_fun_2D
Generate 2D Hermite-Gaussian mode basis functions.

### C_directimaging_coeff_integral_2D
Calculate measurement coefficients for direct imaging in 2D.

## Mathematical Background

### 1D vs 2D Moments

**1D (Original):**
- Moments: μ_j = ∫ I(y) · (y-y₀)^j dy
- Number of moments per segment: n

**2D (Extended):**
- Moments: μ_{px,py} = ∬ I(x,y) · (x-x₀)^{px} · (y-y₀)^{py} dx dy
- Number of moments per segment: (n+1)(n+2)/2
- Polynomial basis: {(x-x₀)^{px}(y-y₀)^{py} : px+py ≤ n}

### Scaling Considerations

The 2D extension increases computational complexity:
- Memory: O((Mx·My·n²)²) vs O((M·n)²)
- Computation: Approximately (Mx·My/M)² times slower
- Recommended: Use smaller n or coarser segmentation for initial testing

## Verification

To verify the 2D implementation:

```bash
python main_fig2_2D.py
```

Expected output includes:
- Shape information for d, g matrices
- Eigenvalue analysis
- Execution time

## Citation

If you use this code in your research, please cite:

```
@article{quantum_learning_imaging,
  title={Advancing Quantum Imaging through Learning Theory},
  author={...},
  journal={...},
  year={2024}
}
```

## License

[Add license information here]

## Contact

For questions or issues, please contact the authors.
