structure Gmm :> GMM =
struct
  type model = { means : real list, weights : real list, vars : real list }

  val twoPi = 2.0 * Math.pi

  (* 1-D Gaussian density N(x; mu, sigma^2) *)
  fun gaussian (x, mu, var) =
    let val v = Real.max (var, 1E~300)
    in Math.exp (~0.5 * (x - mu) * (x - mu) / v) / (Math.sqrt (twoPi * v)) end

  fun gaussianPdf args = gaussian args

  (* EM iteration shared by all initialisers: given starting means/vars/weights,
     run E/M steps to convergence. *)
  fun emFrom data k (means0, vars0, weights0) =
    let
      val n = List.length data
      val da = Array.fromList data

      fun emStep means vars weights =
        let
          val resp = Array.tabulate (n, fn i =>
            let
              val x     = Array.sub (da, i)
              val probs = List.tabulate (k, fn j =>
                List.nth (weights, j) * gaussian (x, List.nth (means, j), List.nth (vars, j)))
              val total = List.foldl op+ 0.0 probs
              val total' = Real.max (total, 1E~300)
            in List.map (fn p => p / total') probs end)

          fun nk j = Array.foldl (fn (rs, s) => s + List.nth (rs, j)) 0.0 resp

          fun computeParams j =
            let
              val nkj = Real.max (nk j, 1E~15)
              val mu  = Array.foldli
                          (fn (i, rs, s) => s + List.nth (rs, j) * Array.sub (da, i))
                          0.0 resp / nkj
              val var = Array.foldli
                          (fn (i, rs, s) =>
                            let val d = Array.sub (da, i) - mu
                            in s + List.nth (rs, j) * d * d end)
                          0.0 resp / nkj
            in (mu, Real.max (var, 1E~9), nkj) end

          val params   = List.tabulate (k, computeParams)
          val means'   = List.map #1 params
          val vars'    = List.map #2 params
          val weights' = List.map (fn (_, _, nkj) => nkj / real n) params
        in (means', vars', weights') end

      fun iterate means vars weights iter =
        if iter >= 200 then { means = means, weights = weights, vars = vars }
        else
          let
            val (m', v', w') = emStep means vars weights
            val diff = ListPair.foldl (fn (a, b, acc) => acc + Real.abs (a - b)) 0.0 (means, m')
          in
            if diff < 1E~7 then { means = m', weights = w', vars = v' }
            else iterate m' v' w' (iter + 1)
          end
    in
      iterate means0 vars0 weights0 0
    end

  (* EM with equal-chunk initialisation (the original behaviour). *)
  fun em data k =
    let
      val n = List.length data
      val da = Array.fromList data
      val split = Int.max (1, n div k)
      fun chunkMean i =
        let
          val lo  = i * split
          val hi  = Int.min (lo + split, n)
          val len = hi - lo
          val s   = List.foldl op+ 0.0
                      (List.tabulate (len, fn j => Array.sub (da, lo + j)))
        in s / real (Int.max (len, 1)) end
      val means0   = List.tabulate (k, chunkMean)
      val vars0    = List.tabulate (k, fn _ => 1.0)
      val weights0 = List.tabulate (k, fn _ => 1.0 / real k)
    in emFrom data k (means0, vars0, weights0) end

  (* A tiny deterministic LCG producing reals in [0,1). Word32 explicitly:
     the default Word is 32-bit under MLton but 63-bit under Poly/ML, which
     would make the multiply/mask below wrap differently and produce a
     different sequence (and different EM clustering) per compiler. *)
  fun mkRng seed =
    let val state = ref (Word32.fromInt (seed + 1))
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
    let
      val means0   = kmeansPPInit data k seed
      val vars0    = List.tabulate (k, fn _ => 1.0)
      val weights0 = List.tabulate (k, fn _ => 1.0 / real k)
    in emFrom data k (means0, vars0, weights0) end

  fun logLikelihood (m : model) data =
    let val { means, weights, vars } = m
        val k = List.length means
        fun pointLL x =
          let val mix = List.foldl op+ 0.0
                          (List.tabulate (k, fn j =>
                             List.nth (weights, j)
                             * gaussian (x, List.nth (means, j), List.nth (vars, j))))
          in Math.ln (Real.max (mix, 1E~300)) end
    in List.foldl (fn (x, acc) => acc + pointLL x) 0.0 data end

  fun bic (m : model) data =
    let val k = List.length (#means m)
        val n = List.length data
        val p = real (3 * k - 1)   (* means + vars + (k-1) weights *)
    in ~2.0 * logLikelihood m data + p * Math.ln (real (Int.max (n, 1))) end

  fun responsibilities (m : model) x =
    let val { means, weights, vars } = m
        val k = List.length means
        val probs = List.tabulate (k, fn j =>
          List.nth (weights, j) * gaussian (x, List.nth (means, j), List.nth (vars, j)))
        val total = Real.max (List.foldl op+ 0.0 probs, 1E~300)
    in List.map (fn p => p / total) probs end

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
