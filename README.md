# Fourier Neural Operators on 2D Darcy flow: resolution and spectral truncation

A small set of experiments I ran to understand how Fourier Neural Operators (FNO) behave, using the
[`neuraloperator`](https://github.com/neuraloperator/neuraloperator) library and its small 2D Darcy flow dataset:

$$-\nabla\cdot\big(a(x)\,\nabla u(x)\big) = 1 \ \text{in}\ [0,1]^2, \qquad u = 0 \ \text{on the boundary}$$

The input is a binary permeability field a(x) and the output is the pressure u(x).
All models are trained on **16×16** grids (1,000 samples) and tested on **16×16** and on **32×32**, a resolution never seen in training.
Everything runs on a laptop CPU in about 10 minutes.

## Results at a glance

| Model | Parameters | Test error 16×16 | Test error 32×32 |
|---|---|---|---|
| CNN baseline (6 conv 3×3 layers) | 85k | 12.1 % | **46.9 %** |
| FNO, `n_modes=8` | 177k | 9.2 % | **11.9 %** |
| FNO, `n_modes=8`, domain padding 0.25 | 177k | 9.1 % | 11.3 % |

*Relative L2 error, 20 epochs, seed 0.*

## 1. The FNO transfers to a finer grid; the CNN does not

Both models are trained identically on 16×16 data only. The CNN learns 3×3 kernels defined in pixels: on a grid twice as fine, each kernel
covers half the physical area, and its error jumps from 12 % to 47 %. The FNO learns its weights on Fourier modes, which correspond to physical
wavenumbers, and the rest of each layer acts pointwise, so the same weights apply at any resolution (9 % → 12 %).
This is the motivation for extending neural architectures to function spaces (Berner et al., *Nature Machine Intelligence*, 2026).

![FNO prediction on 32x32](fig_01_prediction_32.png)

## 2. Where the error is

The error concentrates in two kinds of places:

- **At the walls**, where the pressure drops steeply to zero.
- **At permeability interfaces**, where the flux a∇u is continuous, so ∇u jumps and the pressure has a kink.

Both are high-frequency features, which a truncated Fourier representation struggles with.
The FFT also treats the field as periodic: the value matches across opposite walls (u = 0), but the slope does not.
Padding the domain before the FFT (`domain_padding=0.25`) reduced the 32×32 error from 11.9 % to 11.3 %.
Periodicity therefore explains part of the boundary error, but not all of it; the steep gradients that 16×16 data resolves poorly probably account for the rest.

## 3. How many Fourier modes? A U-shaped curve

In `neuraloperator`, `n_modes=m` keeps m frequencies per direction in total (|k| < m/2). On a 16×16 grid, m = 16 is the full spectrum, up to the Nyquist frequency.

| `n_modes` | Parameters | 16×16 | 32×32 |
|---|---|---|---|
| 1 | 17k | 22.6 % | 23.6 % |
| 2 | 30k | 13.4 % | 15.5 % |
| 4 | 62k | 10.8 % | 13.6 % |
| 8 | 177k | **9.2 %** | **11.9 %** |
| 16 | 603k | 9.6 % | 15.4 % |

![Error vs number of modes](fig_02_error_vs_modes.png)

- **`n_modes=1`:** only the mean mode is kept, so the layers can barely exchange information across the domain.
  Darcy is elliptic, so the pressure at a point depends on the permeability everywhere: a non-local operator is essential.
- **`n_modes=16`:** the error at the training resolution barely changes (9.2 → 9.6 %), but it rises clearly at 32×32 (11.9 → 15.4 %).
  This does not look like classic overfitting, since the data are noise-free numerical solutions.
  My hypothesis is that the modes near the Nyquist frequency of the 16×16 grid carry aliased content. What the model learns there is then specific
  to that grid and does not transfer to a finer one. I have not verified this yet; training at 32×32 and testing at 64×64 would be one way to check.

## 4. Spectral truncation is not an LES-style filter

![Energy spectrum](fig_02_spectrum.png)

In an LES with a sharp spectral filter at k_c, the resolved field has no energy beyond k_c.
Here, even with `n_modes=2` (|k| ≤ 1 in the spectral convolutions), the predicted spectrum follows the true one up to |k| ≈ 5, and then has
**too much** energy at high wavenumbers. The pointwise nonlinearity in each layer regenerates small scales, somewhat like the nonlinear term of
Navier–Stokes transfers energy to high wavenumbers. Truncation therefore does not remove small scales; it just leaves them uncontrolled.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python 01_fno_darcy.py     # ~1 min, FNO trained at 16x16, tested at 16x16 and 32x32
python 03_cnn_baseline.py  # ~1 min, CNN baseline under the same conditions
python 02_modes_sweep.py   # ~5 min, sweep over the number of Fourier modes + energy spectra
python 04_padding.py       # ~3 min, effect of domain padding
```

## What I would try next

- Train at 32×32 and test at 64×64, to check the aliasing hypothesis and see whether the boundary error shrinks with resolution.
- Compare with a physics-informed loss (PINO) near the walls and interfaces.
- Move to a time-dependent problem, e.g. 2D Navier–Stokes, and compare the energy spectrum of long rollouts with the true one.
