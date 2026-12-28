# Physics-Informed Neural Network for 1D Viscous Burgers' Equation

A PyTorch implementation of a physics-informed neural network (PINN) for the one-dimensional viscous Burgers' equation, trained with Adam followed by L-BFGS and evaluated against a finite-difference/BDF numerical reference.

## Problem

Solve

\[
u_t + u u_x - \nu u_{xx}=0,
\qquad \nu=\frac{0.01}{\pi},
\]

for \(x\in[-1,1]\), \(t\in[0,1]\), subject to

\[
u(0,x)=-\sin(\pi x),\qquad
u(t,-1)=u(t,1)=0.
\]

## Method

- **Network:** fully connected multilayer perceptron with four hidden layers of 50 neurons and `tanh` activations.
- **Automatic differentiation:** PyTorch autograd computes \(u_t\), \(u_x\), and \(u_{xx}\).
- **Objective:** sum of initial-condition, boundary-condition, and PDE-residual mean-squared losses.
- **Training:** Adam warm-up followed by L-BFGS fine-tuning.
- **Collocation:** uniform interior sampling combined with additional samples concentrated near \(x=0\), where steep gradients develop.
- **Reference:** central finite differences in space with SciPy's implicit BDF integrator in time.

## Recorded validation results

The notebook export supplied with this project reports the following comparison on a \(100\times401\) space-time evaluation grid:

| Metric | Recorded value |
|---|---:|
| Relative L2 error | 9.266610e-03 |
| Mean squared error | 3.234446e-05 |
| Root mean squared error | 5.687219e-03 |
| Maximum absolute error | 1.243588e-01 |

These are the recorded results from the included run, not a guarantee that every environment or rerun will reproduce identical values. The relative L2 error is approximately 0.93%. The larger maximum error indicates that discrepancies are localized rather than uniformly distributed; inspect the absolute-error plot and the maximum-error location printed by the notebook.

**Important:** the finite-difference/BDF result is a numerical reference, not an exact analytical solution. Its discretization error has not been quantified through a spatial grid-refinement study.

## Repository structure

```text
1D-Burgers-Equation-PINN/
├── README.md
├── burgers_equation_pinn.ipynb
├── requirements.txt
├── .gitignore
└── results/
    └── .gitkeep
```

When the notebook is run from the repository root, it saves the generated figures into `results/`:

- `pinn_solution.png`
- `reference_pinn_error_comparison.png`
- `time_slice_comparison.png`

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab
```

Open `burgers_equation_pinn.ipynb` and run all cells from top to bottom. The notebook automatically selects CUDA when available and otherwise runs on CPU. Training with second-order derivatives and L-BFGS can be computationally expensive, especially on CPU.

## Reproducibility notes

- NumPy and PyTorch seeds are set to `42`.
- The notebook records the device used at runtime.
- Small numerical differences may occur across CPU/GPU devices, CUDA/cuDNN versions, and library releases.
- The notebook's saved outputs represent the run captured in the supplied notebook export. Re-run all cells to regenerate outputs and figures for your environment.

## Limitations and possible extensions

- PINN accuracy can deteriorate near steep gradients.
- Performance depends on collocation sampling, loss weighting, architecture, and optimizer settings.
- Second-order automatic differentiation is computationally demanding.
- The finite-difference reference has its own spatial discretization error.

Potential extensions include collocation-count ablations, uniform-versus-focused sampling comparisons, spatial grid-refinement tests for the reference solver, and training-time/memory comparisons.

## References

1. M. Raissi, P. Perdikaris, and G. E. Karniadakis, “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,” *Journal of Computational Physics*, 378, 686–707, 2019. https://doi.org/10.1016/j.jcp.2018.10.045
2. PyTorch documentation: https://pytorch.org/docs/stable/
3. SciPy `solve_ivp` documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
