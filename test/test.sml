structure Tests = struct open Harness structure G = Gmm
fun run () = let
  (* 20 points: 10 tightly clustered near 0.0, 10 near 5.0 *)
  val lows  = List.tabulate (10, fn i => Real.fromInt i * 0.1)          (* 0.0 .. 0.9 *)
  val highs = List.tabulate (10, fn i => 5.0 + Real.fromInt i * 0.1)   (* 5.0 .. 5.9 *)
  val data  = lows @ highs

  val m  = G.em data 2
  val ms = #means m

  val () = section "EM two-cluster means (0.0 and 5.0)"
  (* After convergence both cluster means should be recovered within 0.5 *)
  val () = checkRealTol 0.5 "low cluster mean"  (0.0, List.nth (ms, 0))
  val () = checkRealTol 0.5 "high cluster mean" (5.0, List.nth (ms, 1))

  (* Weights should sum to 1 *)
  val wsum = List.foldl op+ 0.0 (#weights m)
  val () = checkRealTol 1E~6 "weights sum to 1" (1.0, wsum)

  (* Variances should be positive *)
  val () = check "all vars positive" (List.all (fn v => v > 0.0) (#vars m))

  (* Recovered clusters must be TIGHT: each true cluster spans only 0..0.9,
     so the fitted variance is ~0.0825.  A density that mis-assigns points
     (e.g. an inverted Gaussian kernel) would pool far-apart points into one
     component and blow the variance up well past 0.5. *)
  val () = check "low cluster variance tight"  (List.nth (#vars m, 0) < 0.5)
  val () = check "high cluster variance tight" (List.nth (#vars m, 1) < 0.5)
  (* Means must stay separated and correctly ordered (low component first). *)
  val () = check "clusters separated and ordered"
                 (List.nth (ms, 1) - List.nth (ms, 0) > 3.0)

  (* --- gaussianPdf --- *)
  val () = section "gaussianPdf"
  (* Peak of N(x;0,1) is 1/sqrt(2 pi) ~ 0.39894 at x = mu *)
  val () = checkRealTol 1E~5 "pdf at mean" (0.3989422804, G.gaussianPdf (0.0, 0.0, 1.0))
  val () = check "pdf decreases away from mean"
                 (G.gaussianPdf (1.0, 0.0, 1.0) < G.gaussianPdf (0.0, 0.0, 1.0))

  (* --- responsibilities / predict --- *)
  val () = section "responsibilities / predict"
  val rLow  = G.responsibilities m 0.0
  val rHigh = G.responsibilities m 5.5
  val () = checkRealTol 1E~6 "responsibilities sum to 1 (low)"  (1.0, List.foldl op+ 0.0 rLow)
  val () = checkRealTol 1E~6 "responsibilities sum to 1 (high)" (1.0, List.foldl op+ 0.0 rHigh)
  val () = checkInt "predict low point -> comp 0"  (0, G.predict m 0.0)
  val () = checkInt "predict high point -> comp 1" (1, G.predict m 5.5)

  (* --- logLikelihood / bic --- *)
  val () = section "logLikelihood / bic"
  val ll = G.logLikelihood m data
  val () = check "logLikelihood finite and negative" (Real.isFinite ll andalso ll < 0.0)
  (* A 2-component fit of clearly bimodal data should beat a 1-component fit on BIC *)
  val m1 = G.em data 1
  val () = check "bic prefers k=2 over k=1" (G.bic m data < G.bic m1 data)

  (* --- emKmeansPP / emBest --- *)
  val () = section "emKmeansPP / emBest"
  val mpp = G.emKmeansPP data 2 7
  val mppMeans = #means mpp
  val lowPP  = Real.min (List.nth (mppMeans, 0), List.nth (mppMeans, 1))
  val highPP = Real.max (List.nth (mppMeans, 0), List.nth (mppMeans, 1))
  val () = checkRealTol 0.6 "kmeans++ low mean"  (0.0, lowPP)
  val () = checkRealTol 0.6 "kmeans++ high mean" (5.0, highPP)
  (* Determinism: same seed -> same fit *)
  val mpp2 = G.emKmeansPP data 2 7
  val () = checkRealTol 1E~12 "kmeans++ deterministic"
                 (List.nth (#means mpp, 0), List.nth (#means mpp2, 0))
  val mb = G.emBest data 2 4
  val () = check "emBest >= chunk-init logLikelihood"
                 (G.logLikelihood mb data >= G.logLikelihood m data - 1E~6)
in Harness.run () end end
