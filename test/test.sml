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
  (* --- fits do not depend on the unit or the order of the data --- *)
  val () = section "scale and order invariance"
  fun checkList tol name (expected, actual) =
    check name (List.length expected = List.length actual
                andalso ListPair.all (fn (a, b) => Real.abs (a - b) <= tol)
                          (expected, actual))
  fun checkScaled c =
    let
      val name = " (data x " ^ Real.fmt (StringCvt.FIX (SOME 2)) c ^ ")"
      val m = G.em (List.map (fn x => c * x) data) 2
    in
      checkList 1E~6 ("means" ^ name)
        ([0.45, 5.45], List.map (fn x => x / c) (#means m));
      checkList 1E~6 ("weights" ^ name) ([0.5, 0.5], #weights m);
      checkList 1E~6 ("vars" ^ name)
        ([0.0825, 0.0825], List.map (fn x => x / (c * c)) (#vars m))
    end
  val () = List.app checkScaled [1.0, 0.01, 100.0, 1000.0]
  val small = List.map (fn x => 0.01 * x) data
  val () = checkRealTol 0.01 "logLikelihood (data x 0.01)"
             (74.81, G.logLikelihood (G.em small 2) small)
  val () = checkList 1E~6 "unsorted data is separated"
             ([0.0, 10.0], #means (G.em [0.0, 10.0, 10.0, 0.0] 2))
  val () = checkList 1E~6 "reversed data gives the same means"
             (#means m, #means (G.em (List.rev data) 2))
  val () = checkList 1E~18 "variance of small-unit data is not floored"
             ([1.25E~12], #vars (G.em [0.0, 1E~6, 2E~6, 3E~6] 1))
  val () = checkList 1E~6 "constant data keeps its mean"
             ([3.0, 3.0], #means (G.em [3.0, 3.0, 3.0] 2))
  val () = checkList 1E~6 "k = n is allowed"
             ([1.0, 2.0], #means (G.em [2.0, 1.0] 2))

  (* --- overlapping clusters: a too wide start ends in a worse optimum --- *)
  val () = section "quality of the fit on overlapping clusters"
  fun checkFit k expected xs =
    checkRealTol 0.01 ("logLikelihood, k = " ^ Int.toString k)
      (expected, G.logLikelihood (G.em xs k) xs)
  val () = checkFit 3 ~39.662
             [2.0,3.0,3.0,5.0,9.0,10.0,11.0,18.0,24.0,26.0,34.0,39.0]
  val () = checkFit 3 ~39.246
             [3.0,7.0,15.0,16.0,16.0,18.0,18.0,24.0,27.0,31.0,35.0,36.0]
  val () = checkFit 4 ~39.613
             [4.0,6.0,9.0,11.0,13.0,16.0,19.0,27.0,28.0,29.0,32.0,36.0]

  (* --- points where every density underflows to 0 --- *)
  val () = section "points far from every component"
  val far = { means = [0.0, 5.0], weights = [0.5, 0.5], vars = [0.1, 0.1] }
  val () = checkList 1E~9 "responsibilities at 20" ([0.0, 1.0], G.responsibilities far 20.0)
  val () = checkInt "predict at 20" (1, G.predict far 20.0)
  (* ln 0.5 - (15^2/0.1 + ln (2 pi 0.1)) / 2 *)
  val () = checkRealTol 1E~6 "logLikelihood at 20"
             (Math.ln 0.5 - 0.5 * (2250.0 + Math.ln (0.2 * Math.pi)),
              G.logLikelihood far [20.0])
  val () = checkRealTol 1E~9 "responsibilities sum to 1 at 1E200"
             (1.0, List.foldl op+ 0.0 (G.responsibilities far 1E200))

  (* --- argument validation --- *)
  val () = section "invalid arguments"
  fun invalid name f =
    check name ((ignore (f ()); false) handle G.Invalid _ => true | _ => false)
  val nan = Real.posInf - Real.posInf
  val () = invalid "em, k = 0" (fn () => G.em data 0)
  val () = invalid "em, k > n" (fn () => G.em [1.0, 2.0] 4)
  val () = invalid "em, k = n + 1" (fn () => G.em [1.0, 2.0] 3)
  val () = invalid "em, no data" (fn () => G.em [] 1)
  val () = invalid "em, NaN" (fn () => G.em [1.0, nan] 1)
  val () = invalid "em, infinity" (fn () => G.em [1.0, Real.posInf] 1)
  val () = invalid "em, variance overflows" (fn () => G.em [~1E200, 1E200] 1)
  val () = invalid "emKmeansPP, k = 0" (fn () => G.emKmeansPP [1.0, 2.0] 0 1)
  val () = invalid "emKmeansPP, k > n" (fn () => G.emKmeansPP [1.0, 2.0] 3 1)
  val () = invalid "emKmeansPP, no data" (fn () => G.emKmeansPP [] 1 1)
  val () = invalid "emBest, k = 0" (fn () => G.emBest data 0 3)
  val () = invalid "logLikelihood, NaN" (fn () => G.logLikelihood far [nan])
  val () = invalid "responsibilities, NaN" (fn () => G.responsibilities far nan)
  val () = invalid "predict, NaN" (fn () => G.predict far nan)

  (* seed + 1 does not fit in a 32-bit int *)
  val () = section "largest 32-bit seed"
  val mSeed = G.emKmeansPP data 2 2147483647
  val () = checkRealTol 1E~6 "weights sum to 1" (1.0, List.foldl op+ 0.0 (#weights mSeed))
in Harness.run () end end
