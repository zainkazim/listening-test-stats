# Step 19 check (decided AFTER the run, 20 Oct 2026, labelled as such). Same specification as s17, other optimizer settings.
# (a) Q3 base model (R1) failed the 0.001 gradient rule (0.00117): refit with ucminf and with nlminb started from the
#     ucminf solution; the three Q3 tests that use it are recomputed only if a refit meets the rule.
# (b) Q4 no_distr and Q5 sig_no_sh met the rule but logged inner-loop iteration warnings: refit with ucminf, compare logLik.
# (c) Coding: treatment contrasts (reference Mushroom, C1, speech, OFF). In the 'sig' model, signal:condition is present,
#     so the coefficient signalsax is sax vs speech at C1 only. Re-extract the within-group signal estimate averaged over
#     C1..C5 (mean of the five condition-specific log odds ratios). Nothing in table_secondary_* is overwritten.
src <- readLines("s17_secondary_signal_distractor.R"); cut <- grep("^B <- ", src)
eval(parse(text = src[1:(cut - 1)]))
B <- "hwd * condition + signal + distractor"
one <- function(fx, re, d, ctrl, nAGQ = 1) {
  w <- NULL
  m <- withCallingHandlers(tryCatch(clmm(as.formula(paste("rating ~", fx, "+", re)), data = d, link = "logit", nAGQ = nAGQ, control = ctrl),
         error = function(e) { w <<- c(w, conditionMessage(e)); NULL }),
         warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  list(m = m, warn = length(w), grad = if (is.null(m)) NA else max(abs(m$gradient)), ll = if (is.null(m)) NA else as.numeric(logLik(m)))
}
CTRL <- list(ucminf = clmm.control(method = "ucminf", maxIter = 500, gradTol = 1e-8),
             ucminf_long = clmm.control(method = "ucminf", maxit = 5000, maxIter = 1000, gradTol = 1e-10, innerCtrl = "noWarn"))
ROWS <- list(); add <- function(...) ROWS[[length(ROWS) + 1]] <<- data.frame(...)

# (a) Q3, R1
d3 <- prep("q3")
for (nm in names(CTRL)) {
  r <- one(B, RE$R1, d3, CTRL[[nm]]); add(question = "q3", model = "base", structure = "R1", optimizer = nm,
                                         max_gradient = r$grad, logLik = r$ll, n_warnings = r$warn, meets_rule = isTRUE(r$grad <= GRAD_TOL))
  if (isTRUE(r$grad <= GRAD_TOL)) BASE3 <- r$m
}
r0 <- one(B, RE$R1, d3, clmm.control()); add(question = "q3", model = "base", structure = "R1", optimizer = "nlminb (as planned)",
  max_gradient = r0$grad, logLik = r0$ll, n_warnings = r0$warn, meets_rule = isTRUE(r0$grad <= GRAD_TOL))
TESTS <- NULL
if (exists("BASE3")) {
  others <- list(no_signal = "hwd * condition + distractor", no_distr = "hwd * condition + signal", dis_hwd = paste(B, "+ hwd:distractor"))
  M <- lapply(others, function(fx) fit(fx, RE$R1, d3, 1))
  lr <- function(a, b) { s <- 2 * (as.numeric(logLik(a)) - as.numeric(logLik(b))); c(chisq = s, p = pchisq(max(s, 0), 1, lower.tail = FALSE)) }
  TESTS <- rbind(
    data.frame(term = "signal (main)", t(lr(BASE3, M$no_signal$m)), conv_other = M$no_signal$converged),
    data.frame(term = "distractor/block (main)", t(lr(BASE3, M$no_distr$m)), conv_other = M$no_distr$converged),
    data.frame(term = "headphone x distractor/block", t(lr(M$dis_hwd$m, BASE3)), conv_other = M$dis_hwd$converged))
  TESTS$question <- "q3"; TESTS$structure <- "R1 (refit, check)"
  print(TESTS, row.names = FALSE)
}

# (b) warned fits
w <- list(list(q = "q4", fx = "hwd * condition + signal", nm = "no_distr", ref = "base", rfx = B),
          list(q = "q5", fx = paste(B, "+ signal:condition"), nm = "sig_no_sh", ref = "sig", rfx = paste(B, "+ signal:condition + signal:hwd")))
for (x in w) {
  d <- prep(x$q)
  for (nm in names(CTRL)) {
    r <- one(x$fx, RE$R1, d, CTRL[[nm]]); add(question = x$q, model = x$nm, structure = "R1", optimizer = nm,
      max_gradient = r$grad, logLik = r$ll, n_warnings = r$warn, meets_rule = isTRUE(r$grad <= GRAD_TOL))
    if (nm == "ucminf") { f <- one(x$rfx, RE$R1, d, CTRL[[nm]])
      add(question = x$q, model = x$ref, structure = "R1", optimizer = nm, max_gradient = f$grad, logLik = f$ll,
          n_warnings = f$warn, meets_rule = isTRUE(f$grad <= GRAD_TOL)) }
  }
}
FITS <- do.call(rbind, ROWS); print(FITS, row.names = FALSE)
write.csv(FITS, file.path(OUT, "check_stability_after_run.csv"), row.names = FALSE)
if (!is.null(TESTS)) write.csv(TESTS, file.path(OUT, "check_q3_R1_refit_tests.csv"), row.names = FALSE)

# (c) within-group signal estimate averaged over C1..C5, planned 'sig' model refitted with the planned rule
EST <- list()
for (q in c("q1", "q2", "q3", "q4", "q5")) {
  d <- prep(q); st <- if (q %in% c("q1", "q2")) "R0" else "R1"
  m <- fit(paste(B, "+ signal:condition + signal:hwd"), RE[[st]], d, NAGQ[[st]])$m
  sc <- paste0("condition", COND[-1], ":signalsax")
  wM <- c(signalsax = 1, setNames(rep(1 / 5, 4), sc)); wD <- c(wM, "hwddt770:signalsax" = 1)
  for (g in c("Mushroom", "DT770")) { ww <- if (g == "Mushroom") wM else wD; l <- lincomb(m, ww)
    EST[[length(EST) + 1]] <- data.frame(question = q, headphone = g, contrast = "sax vs speech, mean over C1..C5",
      odds_ratio = exp(l[["estimate"]]), or_lo = exp(l[["lo"]]), or_hi = exp(l[["hi"]]), p_raw = l[["p"]]) }
}
E <- do.call(rbind, EST); print(E, row.names = FALSE)
write.csv(E, file.path(OUT, "check_signal_within_group_mean_over_conditions.csv"), row.names = FALSE)
