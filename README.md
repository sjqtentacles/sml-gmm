# sml-gmm

[![CI](https://github.com/sjqtentacles/sml-gmm/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-gmm/actions/workflows/ci.yml)

Gaussian Mixture Model (GMM) fitting via the Expectation-Maximization (EM)
algorithm for Standard ML. Fits k-component 1D Gaussian mixtures to data.

## Algorithm

`em data k` runs full EM until convergence or 200 iterations:

- **Init**: split the sorted data into k near-equal chunks; use chunk means as
  initial µ, the mean squared distance to the nearest µ as initial σ², equal
  weights.
- **E-step**: compute per-point responsibilities r[i][j] = P(z=j | x[i]).
- **M-step**: update µ[j], σ²[j], π[j] from the weighted data.
- **Convergence**: stop when the summed change of µ, σ² and π in one step,
  with µ and σ² measured relative to the standard deviation and variance of the
  data, is < 1e-7.

Densities are combined in the log domain and every tolerance is relative to the
spread of the data, so the fit does not depend on the data's order or unit.

`emKmeansPP data k seed` runs the same EM but seeds the means with **k-means++**
(first centre uniform, each subsequent centre drawn ∝ squared distance to the
nearest chosen centre) using a small deterministic LCG keyed by `seed`, so a
fixed seed always produces the same fit. `emBest data k restarts` runs the
chunk-init fit plus `restarts-1` k-means++ fits (seeds `1..restarts-1`) and
keeps the model with the highest log-likelihood, which makes recovery far more
robust to bad initialisations.

## API sketch

```sml
(* Bimodal data: 10 points near 0.0 and 10 points near 5.0 *)
val data = [~0.1, 0.2, ~0.3, 0.1, 0.0, 0.15, ~0.2, 0.05, ~0.05, 0.1,
             4.9,  5.1,  4.8, 5.2, 5.0, 4.95,  5.05, 4.9,  5.1,   5.0]

val model : Gmm.model = Gmm.em data 2          (* equal-chunk init *)
val model = Gmm.emKmeansPP data 2 7            (* k-means++ init, seed 7 *)
val model = Gmm.emBest data 2 4                (* best of 4 restarts *)

val { means, weights, vars } = model
(* means   ≈ [0.0, 5.0]    (order may vary) *)

(* Density, posteriors, hard assignment *)
val p   = Gmm.gaussianPdf (0.0, 0.0, 1.0)      (* ≈ 0.3989 *)
val rs  = Gmm.responsibilities model 0.0       (* P(comp | x), sums to 1 *)
val c   = Gmm.predict model 5.5                (* most-probable component idx *)

(* Model selection *)
val ll  = Gmm.logLikelihood model data         (* total log-likelihood *)
val s   = Gmm.bic model data                   (* lower is better *)
```

## API

```sml
exception Invalid of string                            (* bad data or k *)
val gaussianPdf      : real * real * real -> real      (* (x, mu, var) *)
val em               : real list -> int -> model       (* chunk init *)
val emKmeansPP       : real list -> int -> int -> model (* data, k, seed *)
val emBest           : real list -> int -> int -> model (* data, k, restarts *)
val logLikelihood    : model -> real list -> real
val bic              : model -> real list -> real       (* -2 logL + (3k-1) log n *)
val responsibilities : model -> real -> real list       (* sums to 1 *)
val predict          : model -> real -> int             (* argmax component *)
```

## Types

```sml
type model = { means   : real list
             , weights : real list   (* sum to 1.0 *)
             , vars    : real list   (* variances, > 0 *)
             }
```

## Known limitations

- **1D only**: the implementation models univariate Gaussians; 2D/multivariate
  GMMs with full covariance matrices are not supported.
- **Convergence not guaranteed**: EM can converge to local optima. `emBest`
  mitigates this via multi-restart; for hard cases increase `restarts`.
- **Deterministic RNG**: k-means++ uses a tiny built-in LCG (not crypto-grade)
  so results are reproducible per seed but not statistically high-quality
  randomness.
- **Degenerate components**: variances are floored at 1e-9 times the variance of
  the data. A component that captures no points keeps its last mean and variance
  and gets weight ~0.
- **1 ≤ k ≤ data size**: any other k raises `Gmm.Invalid`, as do empty data and
  NaN or infinite points.

## Example

`make example` builds and runs [`examples/demo.sml`](examples/demo.sml), which
fits a 1-D Gaussian mixture to three well-separated clusters with equal-chunk
EM, seeded k-means++ EM, and a multi-restart search, then queries the fitted
model's responsibilities and predictions (output is byte-identical under
MLton and Poly/ML):

```
GMM demo
em (equal-chunk init)   : means=[1.000,5.080,10.000] weights=[0.385,0.385,0.231] vars=[0.020,0.030,0.007]
  logLikelihood = ~6.3044, bic = 33.1283
emKmeansPP (seed 42)    : means=[1.000,5.080,10.000] weights=[0.385,0.385,0.231] vars=[0.020,0.030,0.007]
emBest (4 restarts)     : means=[1.000,10.000,5.080] weights=[0.385,0.231,0.385] vars=[0.020,0.007,0.030]
  logLikelihood = ~6.3044, bic = 33.1283
responsibilities m3 at x=5.0 = [0.0000,0.0000,1.0000]
predict m3 x=1.0  -> component 0
predict m3 x=10.0 -> component 1
gaussianPdf(0.0; mu=0.0, var=1.0) = 0.398942
```

## Installing with smlpkg

```sh
smlpkg add github.com/sjqtentacles/sml-gmm
smlpkg sync
```

Reference from your `.mlb`:

```
lib/github.com/sjqtentacles/sml-gmm/gmm.mlb
```

## Building and testing

```sh
make test        # MLton
make test-poly   # Poly/ML
make all-tests   # both
make clean
```

## Project layout

```
sml.pkg
Makefile
lib/github.com/sjqtentacles/sml-gmm/
  gmm.sig     GMM signature
  gmm.sml     EM algorithm (E-step + M-step + convergence loop)
  gmm.mlb
test/
  test.sml    bimodal recovery test (means within 0.5 of 0.0 and 5.0)
```

## License

MIT. See [LICENSE](LICENSE).
