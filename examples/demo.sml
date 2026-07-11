(* demo.sml - fit a 1-D Gaussian mixture to three well-separated clusters via
   EM (equal-chunk init, then k-means++ seeded with a literal seed, then a
   multi-restart search), and query the fitted model. Deterministic: fixed
   data and a literal RNG seed, no wall clock. Identical output on every run
   and both compilers. *)

structure G = Gmm

fun fmtR n r =
  let val r = if Real.== (r, 0.0) then 0.0 else r
  in Real.fmt (StringCvt.FIX (SOME n)) r end
fun fmtRList n xs = "[" ^ String.concatWith "," (List.map (fmtR n) xs) ^ "]"

fun printModel tag (m : G.model) =
  print (tag ^ ": means=" ^ fmtRList 3 (#means m)
         ^ " weights=" ^ fmtRList 3 (#weights m)
         ^ " vars=" ^ fmtRList 3 (#vars m) ^ "\n")

val () = print "GMM demo\n"

(* Three well-separated 1-D clusters around 1, 5, and 10. *)
val data = [1.0, 1.2, 0.8, 1.1, 0.9, 5.0, 5.3, 4.8, 5.1, 5.2, 9.9, 10.1, 10.0]

val m1 = G.em data 3
val () = printModel "em (equal-chunk init)   " m1
val () = print ("  logLikelihood = " ^ fmtR 4 (G.logLikelihood m1 data)
                ^ ", bic = " ^ fmtR 4 (G.bic m1 data) ^ "\n")

val m2 = G.emKmeansPP data 3 42
val () = printModel "emKmeansPP (seed 42)    " m2

val m3 = G.emBest data 3 4
val () = printModel "emBest (4 restarts)     " m3
val () = print ("  logLikelihood = " ^ fmtR 4 (G.logLikelihood m3 data)
                ^ ", bic = " ^ fmtR 4 (G.bic m3 data) ^ "\n")

val () = print ("responsibilities m3 at x=5.0 = " ^ fmtRList 4 (G.responsibilities m3 5.0) ^ "\n")
val () = print ("predict m3 x=1.0  -> component " ^ Int.toString (G.predict m3 1.0) ^ "\n")
val () = print ("predict m3 x=10.0 -> component " ^ Int.toString (G.predict m3 10.0) ^ "\n")

val () = print ("gaussianPdf(0.0; mu=0.0, var=1.0) = " ^ fmtR 6 (G.gaussianPdf (0.0, 0.0, 1.0)) ^ "\n")
