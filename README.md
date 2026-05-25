# Code Repository for *Advancing Quantum Imaging through Learning Theory*

This repository contains the source code used to generate all results presented in the paper *Advancing Quantum Imaging through Learning Theory*. The scripts reproduce every figure in both the main text and the Supplemental Material.

## File Organization

The scripts are organized to reproduce every figure in both the main text and the Supplemental Material:

- **Main Text Figures**: `main_fig*.py`  
- **Supplemental Material Figures**: `SM_fig*.py`  
- **2D Extensions**: `*_2D.py` files and `quantum_imaging_2d.py` module

Expected output: plots corresponding to the figures in the paper.  
Expected runtime: less than 12 hours on a normal desktop computer.

## Usage

### 1D Implementation (Original)
To reproduce figures in the main text, run the corresponding `main_figX.py` script.  
To reproduce figures in the Supplemental Material, run the corresponding `SM_figX.py` script.

Each script is self-contained and can be executed directly to reproduce the corresponding figure.  
No external dataset is required; each script generates all necessary data internally.

### 2D Implementation (Extended)
For 2D spatial distributions, use the extended versions:
- `main_fig2_2D.py` - 2D version of main figure 2
- `quantum_imaging_2d.py` - Core module with shared 2D utilities
- See `README_2D.md` for complete documentation on the 2D extension

## System Requirements
- **Programming language**: Python 3.12  
- **Dependencies**: 
  - NumPy (v1.26.4)
  - SciPy (v1.13.1)
  - Matplotlib (v3.9.2)
  - scikit-learn (v1.5.1)
- **Non-standard hardware**: None (runs on a normal desktop/laptop computer)  
- **Operating systems tested**: Windows 11
  
## Installation Guide

Clone this repository and install the required dependencies:  
```bash
git clone https://github.com/ykwang-phys/quantum-learning-imaging
cd quantum-learning-imaging
pip install numpy scipy matplotlib scikit-learn
```

Typical installation time: less than 5 minutes on a normal desktop computer.

## Project Summary

This project implements quantum imaging techniques enhanced by learning theory. The core methodology involves:

1. **Moment-based characterization**: Generating statistical moments (g, d matrices) from intensity distributions
2. **Measurement optimization**: Comparing direct imaging vs. SPADE (Spatial Mode Demultiplexing) techniques
3. **Fisher information analysis**: Evaluating estimation precision for source parameters
4. **Learning-theoretic bounds**: Establishing fundamental limits on imaging performance

### Key Functions (1D)
- `gd_generation_fast()`: Generate moment matrices from 1D intensity distributions
- `psi_array_fun()`: Hermite-Gaussian mode basis functions
- `C_directimaging_coeff_*()`: Measurement coefficients for direct imaging
- `C_SPADE_coeff_*()`: Measurement coefficients for SPADE
- `inner_product_directSPADE()`: Inner product calculations for SPADE measurements

### Key Functions (2D Extension)
- `gd_generation_fast_2D()`: Generate moment matrices from 2D intensity distributions
- `psi_array_fun_2D()`: 2D Hermite-Gaussian mode basis functions
- `get_n_moments_2D()`: Calculate number of 2D moments for given order
- `get_poly_indices_2D()`: Get 2D polynomial basis indices

## Citation

If you use this code in your research, please cite the original paper.

## License

[Add license information here]

## Contact

For questions or issues, please contact the authors.








