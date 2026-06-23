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
in Harness.run () end end
