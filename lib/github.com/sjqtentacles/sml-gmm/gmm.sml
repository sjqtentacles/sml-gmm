structure Gmm :> GMM =
struct
  type model = { means : real list, weights : real list, vars : real list }

  exception Invalid of string

  val twoPi = 2.0 * Math.pi

  (* 1-D Gaussian density N(x; mu, sigma^2) *)
  fun gaussian (x, mu, var) =
    let val v = Real.max (var, 1E~300)
    in Math.exp (~0.5 * (x - mu) * (x - mu) / v) / (Math.sqrt (twoPi * v)) end

  fun gaussianPdf args = gaussian args

  (* ln N(x; mu, var). Stays finite where the density itself underflows to 0. *)
  fun logGaussian (x, mu, var) =
    let val v = Real.max (var, 1E~300)
        val d = x - mu
    in ~0.5 * (d * d / v + Math.ln twoPi + Math.ln v) end

  fun checkPoint x =
    if Real.isFinite x then ()
    else raise Invalid "data points must be finite"

  fun checkFit data k =
    let
      val n = List.length data
      val () = if n = 0 then raise Invalid "data must be non-empty" else ()
      val () = if k < 1 then raise Invalid "k must be at least 1" else ()
      val () = if k > n then raise Invalid "k must not exceed the data size"
               else ()
    in List.app checkPoint data end

  (* The log of each component's share of the density at x,
     ln (weight_j N(x; mu_j, var_j)), in component order. *)
  fun logTerms ({ means, weights, vars } : model) x =
    List.tabulate (List.length means, fn j =>
      Math.ln (List.nth (weights, j))
      + logGaussian (x, List.nth (means, j), List.nth (vars, j)))

  fun largest ts = List.foldl Real.max Real.negInf ts

  (* ln (sum_j exp t_j), scaled by the largest term so it cannot underflow. *)
  fun logSumExp ts =
    let val top = largest ts
    in
      if Real.isFinite top
      then top + Math.ln (List.foldl (fn (t, s) => s + Math.exp (t - top)) 0.0 ts)
      else top
    end

  (* So far out that even the log densities overflow: all the weight goes to
     the live component that is nearest in standard deviations. *)
  fun nearestOnly ({ means, weights, vars } : model) x =
    let
      val k = List.length means
      fun dist j =
        if List.nth (weights, j) > 0.0
        then Real.abs (x - List.nth (means, j))
             / Math.sqrt (Real.max (List.nth (vars, j), 1E~300))
        else Real.posInf
      fun best (j, b) =
        if j >= k then b
        else best (j + 1, if dist j < dist b then j else b)
      val b = best (1, 0)
    in List.tabulate (k, fn j => if j = b then 1.0 else 0.0) end

  fun posterior m x =
    let
      val ts = logTerms m x
      val top = largest ts
    in
      if Real.isFinite top then
        let
          val ps = List.map (fn t => Math.exp (t - top)) ts
          val total = List.foldl op+ 0.0 ps
        in List.map (fn p => p / total) ps end
      else nearestOnly m x
    end

  (* The population variance of the data, which sets the scale for the variance
     floor and the stopping test. Constant data has no
     scale, so it gets 1.0. *)
  fun dataVariance data =
    let
      val n = real (List.length data)
      val lo = List.foldl Real.min Real.posInf data
      val hi = List.foldl Real.max Real.negInf data
      val mean = List.foldl op+ 0.0 data / n
      val var = List.foldl (fn (x, s) => s + (x - mean) * (x - mean)) 0.0 data / n
    in
      if Real.== (lo, hi) then 1.0
      else if Real.isFinite var andalso var * 1E~9 >= 1E~300 then var
      else raise Invalid "data spread is too large or too small"
    end

  (* EM iteration shared by all initialisers: given starting means, run E/M
     steps to convergence. Every component starts with the mean squared distance
     from a point to its nearest starting mean as its variance. (The variance of
     all the data is much wider when the clusters are separated: EM is then slow
     to leave the start and more often ends in a worse optimum.) Every constant
     is relative to the data, so rescaling the data rescales the fit. *)
  fun emFrom data k means0 =
    let
      val n = List.length data
      val da = Array.fromList data
      val scale = dataVariance data
      val sd = Math.sqrt scale
      val minVar = 1E~9 * scale
      fun nearestD2 x =
        List.foldl (fn (c, acc) => Real.min (acc, (x - c) * (x - c)))
                   Real.posInf means0
      val var0 = Real.max (minVar,
                   List.foldl (fn (x, s) => s + nearestD2 x) 0.0 data / real n)

      fun emStep (m as { means, weights = _, vars } : model) =
        let
          val resp = Array.tabulate (n, fn i => posterior m (Array.sub (da, i)))

          fun nk j = Array.foldl (fn (rs, s) => s + List.nth (rs, j)) 0.0 resp

          fun computeParams j =
            let
              val nkj = nk j
            in
              (* a component that holds no data stays where it was *)
              if nkj < 1E~15 then
                (List.nth (means, j), List.nth (vars, j), nkj)
              else
                let
                  val mu  = Array.foldli
                              (fn (i, rs, s) => s + List.nth (rs, j) * Array.sub (da, i))
                              0.0 resp / nkj
                  val var = Array.foldli
                              (fn (i, rs, s) =>
                                let val d = Array.sub (da, i) - mu
                                in s + List.nth (rs, j) * d * d end)
                              0.0 resp / nkj
                in (mu, Real.max (var, minVar), nkj) end
            end

          val params = List.tabulate (k, computeParams)
        in { means = List.map #1 params
           , weights = List.map (fn (_, _, nkj) => nkj / real n) params
           , vars = List.map #2 params } end

      fun change (xs, ys) =
        ListPair.foldl (fn (a, b, acc) => acc + Real.abs (a - b)) 0.0 (xs, ys)

      fun iterate (m : model) iter =
        if iter >= 200 then m
        else
          let
            val m' = emStep m
            val diff = change (#means m, #means m') / sd
                       + change (#vars m, #vars m') / scale
                       + change (#weights m, #weights m')
          in
            if diff < 1E~7 then m' else iterate m' (iter + 1)
          end
    in
      iterate { means = means0
              , weights = List.tabulate (k, fn _ => 1.0 / real k)
              , vars = List.tabulate (k, fn _ => var0) } 0
    end

  fun sortReals (xs : real list) =
    let
      fun merge ([], ys, acc) = List.revAppend (acc, ys)
        | merge (xs, [], acc) = List.revAppend (acc, xs)
        | merge (x :: xs, y :: ys, acc) =
            if x <= y then merge (xs, y :: ys, x :: acc)
            else merge (x :: xs, ys, y :: acc)
      fun sort [] = []
        | sort [x] = [x]
        | sort xs =
            let val h = List.length xs div 2
            in merge (sort (List.take (xs, h)), sort (List.drop (xs, h)), []) end
    in sort xs end

  (* EM with equal-chunk initialisation: the starting means are the means of k
     consecutive, near-equal chunks of the sorted data. *)
  fun em data k =
    let
      val () = checkFit data k
      val da = Array.fromList (sortReals data)
      val n = Array.length da
      val (q, r) = (n div k, n mod k)
      fun start i = i * q + Int.min (i, r)
      fun chunkMean i =
        let
          val lo  = start i
          val len = start (i + 1) - lo
          val s   = List.foldl op+ 0.0
                      (List.tabulate (len, fn j => Array.sub (da, lo + j)))
        in s / real len end
    in emFrom data k (List.tabulate (k, chunkMean)) end

  (* A tiny deterministic LCG producing reals in [0,1). Word32 explicitly:
     the default Word is 32-bit under MLton but 63-bit under Poly/ML, which
     would make the multiply/mask below wrap differently and produce a
     different sequence (and different EM clustering) per compiler. *)
  fun mkRng seed =
    let val state = ref (Word32.+ (Word32.fromInt seed, 0w1))
    in fn () =>
         let val s = Word32.* (!state, 0w1103515245)
             val s = Word32.+ (s, 0w12345)
             val s = Word32.andb (s, 0wx7FFFFFFF)
             val () = state := s
         in real (Word32.toInt s) / 2147483648.0 end
    end

  (* k-means++ seeding of the means: first centre uniformly at random, each
     subsequent centre chosen with probability proportional to squared distance
     to the nearest existing centre. *)
  fun kmeansPPInit data k seed =
    let
      val da = Array.fromList data
      val n = Array.length da
      val rng = mkRng seed
      fun nearestD2 chosen x =
        List.foldl (fn (c, acc) => Real.min (acc, (x - c) * (x - c)))
                   Real.posInf chosen
      val first = Array.sub (da, Int.min (n - 1, Real.floor (rng () * real n)))
      fun pick chosen 0 = List.rev chosen
        | pick chosen left =
            let
              val d2 = List.tabulate (n, fn i => nearestD2 chosen (Array.sub (da, i)))
              val total = List.foldl op+ 0.0 d2
            in
              if total <= 0.0 then
                (* all points coincide with a centre: just reuse the first *)
                pick (List.hd chosen :: chosen) (left - 1)
              else
                let
                  val target = rng () * total
                  fun walk (i, acc) =
                    if i >= n - 1 then Array.sub (da, n - 1)
                    else
                      let val acc' = acc + List.nth (d2, i)
                      in if acc' >= target then Array.sub (da, i) else walk (i + 1, acc') end
                in pick (walk (0, 0.0) :: chosen) (left - 1) end
            end
      val means = pick [first] (k - 1)
    in means end

  fun emKmeansPP data k seed =
    (checkFit data k; emFrom data k (kmeansPPInit data k seed))

  fun logLikelihood (m : model) data =
    (List.app checkPoint data;
     List.foldl (fn (x, acc) => acc + logSumExp (logTerms m x)) 0.0 data)

  fun bic (m : model) data =
    let val k = List.length (#means m)
        val n = List.length data
        val p = real (3 * k - 1)   (* means + vars + (k-1) weights *)
    in ~2.0 * logLikelihood m data + p * Math.ln (real (Int.max (n, 1))) end

  fun responsibilities (m : model) x = (checkPoint x; posterior m x)

  fun predict (m : model) x =
    let
      val rs = responsibilities m x
      fun argmax (i, [], _, best) = best
        | argmax (i, r :: rest, bv, best) =
            if r > bv then argmax (i + 1, rest, r, i)
            else argmax (i + 1, rest, bv, best)
    in argmax (0, rs, Real.negInf, 0) end

  fun emBest data k restarts =
    let
      val candidates =
        em data k
        :: List.tabulate (Int.max (0, restarts - 1), fn s => emKmeansPP data k (s + 1))
      fun better (a, b) =
        if logLikelihood a data >= logLikelihood b data then a else b
    in
      case candidates of
          [] => em data k
        | c :: rest => List.foldl better c rest
    end
end
