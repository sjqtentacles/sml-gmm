structure Gmm :> GMM =
struct
  type model = { means : real list, weights : real list, vars : real list }

  val twoPi = 2.0 * Math.pi

  (* 1-D Gaussian density N(x; mu, sigma^2) *)
  fun gaussian (x, mu, var) =
    let val v = Real.max (var, 1E~300)
    in Math.exp (~0.5 * (x - mu) * (x - mu) / v) / (Math.sqrt (twoPi * v)) end

  (* EM for a 1-D k-component Gaussian mixture.
     Initialisation: split data into k equal chunks; use chunk means. *)
  fun em data k =
    let
      val n = List.length data
      val da = Array.fromList data

      (* Initial parameters from equal-sized chunks *)
      val split = Int.max (1, n div k)
      fun chunkMean i =
        let
          val lo  = i * split
          val hi  = Int.min (lo + split, n)
          val len = hi - lo
          val s   = List.foldl op+ 0.0
                      (List.tabulate (len, fn j => Array.sub (da, lo + j)))
        in s / real len end

      val means0   = List.tabulate (k, chunkMean)
      val vars0    = List.tabulate (k, fn _ => 1.0)
      val weights0 = List.tabulate (k, fn _ => 1.0 / real k)

      fun emStep means vars weights =
        (* E-step: responsibilities r[i][j] = P(component j | x_i) *)
        let
          val resp = Array.tabulate (n, fn i =>
            let
              val x     = Array.sub (da, i)
              val probs = List.tabulate (k, fn j =>
                List.nth (weights, j) * gaussian (x, List.nth (means, j), List.nth (vars, j)))
              val total = List.foldl op+ 0.0 probs
              val total' = Real.max (total, 1E~300)
            in List.map (fn p => p / total') probs end)

          (* M-step: update parameters *)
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
end
