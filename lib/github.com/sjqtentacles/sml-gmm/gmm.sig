signature GMM =
sig
  type model = { means : real list, weights : real list, vars : real list }

  (* Raised by the fitting functions when the data is empty, k < 1 or k exceeds
     the data size, and by every function that takes data when a point is NaN or
     infinite. Fitting also raises it when the spread of the data is so extreme
     that its variance is not representable. *)
  exception Invalid of string

  (* 1-D Gaussian density N(x; mu, var). *)
  val gaussianPdf : real * real * real -> real

  (* EM for a 1-D k-component mixture, equal-chunk initialisation:
     the starting means are the means of k consecutive chunks of the sorted data,
     so the order of the data does not matter. *)
  val em : real list -> int -> model

  (* EM initialised with k-means++ seeds drawn with the given RNG seed (so it is
     deterministic for a fixed seed). *)
  val emKmeansPP : real list -> int -> int -> model   (* data, k, seed *)

  (* Multi-restart EM: run `restarts` fits (chunk init plus k-means++ from
     successive seeds) and keep the model with the highest log-likelihood. *)
  val emBest : real list -> int -> int -> model        (* data, k, restarts *)

  (* Total log-likelihood of the data under the model. *)
  val logLikelihood : model -> real list -> real

  (* Bayesian information criterion (lower is better):
        -2 logL + p log n,  p = 3k - 1 free params (k means, k vars, k-1 weights). *)
  val bic : model -> real list -> real

  (* Posterior component responsibilities for a single point (sums to 1). *)
  val responsibilities : model -> real -> real list

  (* The index of the most probable component for a point (0-based). *)
  val predict : model -> real -> int
end
