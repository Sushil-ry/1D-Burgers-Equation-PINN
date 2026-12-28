# Physics-Informed Neural Network for 1D Viscous Burgers' Equation

A PyTorch implementation of a physics-informed neural network (PINN) for the one-dimensional viscous Burgers' equation. The network is trained using Adam followed by L-BFGS, then evaluated against an independently computed finite-difference reference solution.

## Problem formulation

The one-dimensional viscous Burgers' equation is

\[
\frac{\partial u}{\partial t}
+u\frac{\partial u}{\partial x}
-\nu\frac{\partial^2 u}{\partial x^2}=0,
\qquad (t,x)\in[0,1]\times[-1,1],
\]

where the viscosity is

\[
\nu=\frac{0.01}{\pi}.
\]

The initial condition is

\[
u(0,x)=-\sin(\pi x), \qquad -1\leq x\leq 1,
\]

and the Dirichlet boundary conditions are

\[
u(t,-1)=0,\qquad u(t,1)=0,
\qquad 0\leq t\leq 1.
\]

The PINN approximates the solution \(u(t,x)\) by a neural network and penalizes violations of the initial condition, boundary conditions, and governing PDE.

## Methodology

### PINN architecture

- Fully connected feed-forward neural network.
- Four hidden layers, each containing 50 neurons.
- `tanh` activation functions.
- Xavier-normal weight initialization and zero bias initialization.
- Network input: time \(t\) and spatial coordinate \(x\); output: predicted solution \(u(t,x)\).

### Automatic differentiation and PDE residual

PyTorch autograd is used to calculate

\[
u_t=\frac{\partial u}{\partial t},\qquad
u_x=\frac{\partial u}{\partial x},\qquad
u_{xx}=\frac{\partial^2 u}{\partial x^2}.
\]

The PDE residual is

\[
f(t,x)=u_t+u\,u_x-\nu u_{xx}.
\]

### Training data and loss

The notebook uses:

- 200 initial-condition points.
- 200 time points on each boundary (400 boundary evaluations in total).
- 15,000 uniformly sampled interior collocation points.
- 10,000 additional collocation points sampled around \(x=0\), where steep gradients develop.

The total loss is the sum of the three mean-squared-error terms:

\[
\mathcal{L}
=\mathcal{L}_{\mathrm{IC}}
+\mathcal{L}_{\mathrm{BC}}
+\mathcal{L}_{\mathrm{PDE}},
\]

where

\[
\mathcal{L}_{\mathrm{IC}}
=\frac{1}{N_u}\sum_{i=1}^{N_u}
\left|u_\theta(0,x_i)-u_0(x_i)\right|^2,
\]

\[
\mathcal{L}_{\mathrm{BC}}
=\frac{1}{N_b}\sum_{i=1}^{N_b}
\left|u_\theta(t_i,-1)\right|^2
+\frac{1}{N_b}\sum_{i=1}^{N_b}
\left|u_\theta(t_i,1)\right|^2,
\]

and

\[
\mathcal{L}_{\mathrm{PDE}}
=\frac{1}{N_f}\sum_{i=1}^{N_f}
\left|f(t_i^{(f)},x_i^{(f)})\right|^2.
\]

### Optimization

Training uses a two-stage optimization schedule:

1. Adam optimizer for 5,000 epochs, with learning rate \(10^{-3}\).
2. L-BFGS fine-tuning, using PyTorch's L-BFGS optimizer with strong-Wolfe line search.

The L-BFGS configuration in the notebook uses `max_iter=5000`, `history_size=50`, `tolerance_grad=1e-7`, and `tolerance_change=1e-9`.

## Numerical reference and validation

To assess the PINN approximation, the notebook computes a separate numerical reference:

- Central finite differences are used for the first and second spatial derivatives.
- The resulting semi-discrete system of ODEs is integrated using SciPy's BDF method (`solve_ivp`).
- The reference grid contains 401 spatial points and 100 time points.
- The BDF solver uses relative tolerance \(10^{-7}\) and absolute tolerance \(10^{-9}\).

**The finite-difference/BDF solution is a numerical reference, not an exact analytical solution.** Its discretization error has not been quantified through a spatial grid-refinement study.

### Recorded validation results

The included notebook run reports the following errors on the \(100\times401\) space-time evaluation grid:

| Metric | Recorded value |
|---|---:|
| Relative \(L^2\) error | \(9.266610\times10^{-3}\) |
| Mean squared error (MSE) | \(3.234446\times10^{-5}\) |
| Root mean squared error (RMSE) | \(5.687219\times10^{-3}\) |
| Maximum absolute error | \(1.243588\times10^{-1}\) |

The relative \(L^2\) error is approximately **0.93%**. The larger maximum absolute error indicates that the discrepancy is not uniform across the domain and is more pronounced in localized regions, particularly around steep gradients. The error visualization should therefore be considered alongside the global metrics.

These values correspond to the saved notebook run. Re-execution can produce slightly different results depending on hardware, software versions, and numerical execution details.

## Results

The notebook saves the following figures in the `results/` directory:

| Figure | Description |
|---|---|
| `pinn_solution.png` | PINN-predicted solution over the space-time domain |
| `reference_pinn_error_comparison.png` | Finite-difference reference, PINN prediction, and absolute-error fields |
| `time_slice_comparison.png` | Reference and PINN solution profiles at selected times |

### PINN solution

![PINN solution](results/pinn_solution.png)

### Reference solution and absolute error

![Reference, PINN, and absolute error comparison](results/reference_pinn_error_comparison.png)

### Time-slice comparison

![Time-slice comparison](results/time_slice_comparison.png)

## Repository structure

```text
1D-Burgers-Equation-PINN/
├── .gitignore
├── README.md
├── requirements.txt
├── Burgers_Eqn_1D_PINN_.ipynb
└── results/
    ├── pinn_solution.png
    ├── reference_pinn_error_comparison.png
    └── time_slice_comparison.png
```

If you rename the notebook, update the filename in this tree accordingly. The figures are saved by the notebook to relative paths under `results/`; run the notebook with the repository root as the working directory so that the files are written to the expected folder.

## Installation and execution

Python 3.10 or 3.11 is recommended. Install the dependencies in `requirements.txt`:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the packages and launch Jupyter:

```bash
pip install -r requirements.txt
jupyter lab
```

Open `Burgers_Eqn_1D_PINN_.ipynb` and run the cells from top to bottom. The notebook selects CUDA when available and otherwise uses the CPU. Because the PDE residual requires second-order automatic differentiation and L-BFGS repeatedly evaluates the loss, training can be computationally demanding, especially on a CPU or a GPU with limited memory.

## Reproducibility

- NumPy and PyTorch random seeds are set to `42`.
- The notebook reports the selected compute device.
- Small numerical differences may occur across CPU/GPU hardware, CUDA versions, and library versions.
- The recorded validation metrics above are from the included run; re-running the notebook is not guaranteed to reproduce every digit exactly.

## Limitations and possible extensions

- PINNs can have difficulty resolving steep gradients, even when the global relative error is small.
- Accuracy depends on collocation-point sampling, loss balance, network architecture, and optimizer settings.
- Second-order automatic differentiation is computationally and memory intensive.
- The finite-difference reference has spatial discretization error; a grid-refinement study is needed to assess its sensitivity.
- The current study reports one configuration rather than a systematic hyperparameter comparison.

Possible extensions include comparing uniform and focused collocation sampling, studying the effect of collocation-point count, refining the reference grid, and reporting training time and peak memory.

## References

1. M. Raissi, P. Perdikaris, and G. E. Karniadakis, “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,” *Journal of Computational Physics*, 378, 686–707, 2019. [https://doi.org/10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)
2. [PyTorch documentation](https://pytorch.org/docs/stable/)
3. [SciPy `solve_ivp` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)
