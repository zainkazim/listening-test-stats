# Step 12: the overall headphone x room test with an ordinal mixed model (CLMM), only for the gap the per-condition
# tests cannot fill (decided 18 Oct 2026, option A).
#
# Model per scope (the 7 scopes of 00_data/signal_scopes.csv, as every other step):
#   rating ~ hwd * condition + distractor [+ signal when pooled] + listener random effects, conditions C1 to C5 (C6 is
#   the separate anchor). Every single rating is kept; the listener random effect handles the repeated answers.
#   Test: likelihood ratio test of hwd x condition (4 df) against the same model without it. Holm over the 6 scopes
#   of Q1..Q4, Q5 alone (refresh 18 Oct 2026; first run: Holm over 7).
#   Follow-up, only where the test is detected: the 4 interaction contrasts (DT770 change minus Mushroom change, Ck vs
#   C1) as Wald estimates on the log odds scale, Holm over 4.
#   Check (table only): proportional odds, nominal_test on the same fixed part without random effects.
#   Comparison line: the October model (one per question, signal as an adjustment term, 5 questions, Holm over 5).
# Fit rule, random structure rule (R1 unless its listener x condition SD is below 0.01, then R0) and quadrature are
# copied unchanged from the archived October helpers (_archive\20261018_october_stats_CLMM\MOM\revisions\scripts\common.R).
# Sources: Christensen and Brockhoff 2013; Burkner and Vuorre 2019.
# Run from scripts\:  Rscript s12_ordinal_interaction.R

.libPaths(c(file.path(Sys.getenv("LOCALAPPDATA"), "R/win-library/4.6"), .libPaths()))
suppressPackageStartupMessages(library(ordinal))
args <- commandArgs(trailingOnly = FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
ROOT <- dirname(here); OUT <- file.path(ROOT, "16_ordinal_interaction"); dir.create(OUT, showWarnings = FALSE)
COND <- c("C1", "C2", "C3", "C4", "C5"); K <- COND[-1]
RE <- list(R1 = "(1|participant) + (1|participant:condition)", R0 = "(1|participant)")
NAGQ <- c(R1 = 1, R0 = 10); BOUNDARY_SD <- 0.01; GRAD_TOL <- 1e-3

TR <- read.csv(file.path(ROOT, "00_data", "trials_long.csv"), stringsAsFactors = FALSE)
SC <- read.csv(file.path(ROOT, "00_data", "signal_scopes.csv"), stringsAsFactors = FALSE)
SC$split <- toupper(as.character(SC$split_by_signal)) == "TRUE"
SCOPES <- do.call(rbind, lapply(seq_len(nrow(SC)), function(i)
  data.frame(question = SC$question[i], signal = if (SC$split[i]) c("speech", "sax") else "pooled")))

prep <- function(q, sig) {
  d <- TR[TR$condition %in% COND & (sig == "pooled" | TR$signal == sig), ]
  data.frame(rating = factor(d[[q]], levels = 1:6, ordered = TRUE),
             hwd = factor(tolower(d$headphone), levels = c("mushroom", "dt770")),
             condition = factor(d$condition, levels = COND), signal = factor(d$signal, levels = c("speech", "sax")),
             distractor = factor(d$drums, levels = c("off", "on")), participant = factor(d$participant))
}

# ---- fit rule, unchanged from the October common.R
fit <- function(fixed, re, d, nAGQ = 1) {
  one <- function(ctrl) {
    w <- NULL
    m <- withCallingHandlers(
      tryCatch(clmm(as.formula(paste("rating ~", fixed, "+", re)), data = d, link = "logit", nAGQ = nAGQ, control = ctrl),
               error = function(e) { w <<- c(w, conditionMessage(e)); NULL }),
      warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
    list(m = m, warn = paste(unique(w), collapse = " | "))
  }
  bad <- function(r) is.null(r$m) || max(abs(r$m$gradient)) > GRAD_TOL
  r <- one(clmm.control()); r$optimizer <- "nlminb"
  if (bad(r) && !grepl("+", re, fixed = TRUE)) {
    r2 <- one(clmm.control(method = "ucminf")); r2$optimizer <- "ucminf (refit)"
    if (!is.null(r2$m) && (is.null(r$m) || as.numeric(logLik(r2$m)) >= as.numeric(logLik(r$m)) - 1e-6)) r <- r2
  }
  tight <- list(
    "nlminb tight (refit)" = clmm.control(method = "nlminb", eval.max = 5000, iter.max = 5000, rel.tol = 1e-14, x.tol = 1e-14),
    "nlminb tight + inner (refit)" = clmm.control(method = "nlminb", eval.max = 5000, iter.max = 5000, rel.tol = 1e-14, x.tol = 1e-14,
                                                  maxIter = 500, gradTol = 1e-8))
  for (nm in names(tight)) {
    if (!bad(r)) break
    r3 <- one(tight[[nm]]); r3$optimizer <- nm
    if (!is.null(r3$m) && (is.null(r$m) || (as.numeric(logLik(r3$m)) >= as.numeric(logLik(r$m)) - 1e-4 &&
                                             max(abs(r3$m$gradient)) < max(abs(r$m$gradient))))) r <- r3
  }
  r$converged <- !bad(r); r$max_gradient <- if (is.null(r$m)) NA else max(abs(r$m$gradient))
  r
}
sd_of <- function(m, g) { s <- m$ST[[g]]; if (is.null(s)) NA else as.numeric(s[1]) }
lrt <- function(full, reduced) {
  s <- 2 * (as.numeric(logLik(full)) - as.numeric(logLik(reduced))); df <- length(coef(full)) - length(coef(reduced))
  c(chisq = s, df = df, p = pchisq(max(s, 0), df, lower.tail = FALSE))
}
lincomb <- function(m, w) {
  b <- coef(m); v <- setNames(numeric(length(b)), names(b)); v[names(w)] <- w
  est <- sum(v * b); se <- sqrt(as.numeric(t(v) %*% vcov(m)[names(b), names(b)] %*% v))
  c(estimate = est, se = se, lo = est - 1.96 * se, hi = est + 1.96 * se, p = 2 * pnorm(-abs(est / se)))
}
w_inter <- function(k) setNames(1, paste0("hwddt770:condition", k))

LOG <- list()
note <- function(scope, model, st, r) LOG[[length(LOG) + 1]] <<- data.frame(scope = scope, model = model, structure = st,
  converged = r$converged, max_gradient = r$max_gradient, optimizer = r$optimizer, warnings = r$warn)

test_scope <- function(d, fixed, fixed_red, label) {
  r1 <- fit(fixed, RE$R1, d, NAGQ[["R1"]]); sd_pc <- if (is.null(r1$m)) NA else sd_of(r1$m, "participant:condition")
  if (!is.na(sd_pc) && sd_pc >= BOUNDARY_SD) { st <- "R1"; full <- r1 } else { st <- "R0"; full <- fit(fixed, RE$R0, d, NAGQ[["R0"]]) }
  red <- fit(fixed_red, RE[[st]], d, NAGQ[[st]])
  note(label, "full", st, full); note(label, "reduced", st, red)
  l <- lrt(full$m, red$m)
  list(full = full, row = data.frame(scope = label, structure = st, nAGQ = NAGQ[[st]], sd_listener_x_condition_R1 = sd_pc,
       chisq = l[["chisq"]], df = l[["df"]], p = l[["p"]], n_listeners = nlevels(d$participant), n_ratings = nrow(d),
       converged = full$converged && red$converged))
}

tests <- list(); fits <- list(); po <- list()
for (i in seq_len(nrow(SCOPES))) {
  q <- SCOPES$question[i]; sig <- SCOPES$signal[i]; label <- paste(q, sig, sep = "_")
  d <- prep(q, sig)
  adj <- if (sig == "pooled") " + signal + distractor" else " + distractor"
  res <- test_scope(d, paste0("hwd * condition", adj), paste0("hwd + condition", adj), label)
  tests[[label]] <- cbind(question = q, signal = sig, res$row); fits[[label]] <- res$full$m
  nt <- nominal_test(clm(as.formula(paste0("rating ~ hwd * condition", adj)), data = d))
  po[[label]] <- data.frame(question = q, signal = sig, term = rownames(nt)[-1], LRT = nt$LRT[-1], df = nt$Df[-1], p = nt[["Pr(>Chi)"]][-1])
  cat(label, "chisq", round(res$row$chisq, 2), "p", signif(res$row$p, 3), res$row$structure, "\n")
}
# Holm over the 6 scopes of Q1..Q4, Q5 alone (CORRECTION_FAMILIES.txt; before the 18 Oct 2026 refresh: Holm over 7)
T <- do.call(rbind, tests); T$p_holm <- T$p; q14 <- T$question != "q5"; T$p_holm[q14] <- p.adjust(T$p[q14], "holm")
T$detected <- T$p_holm < .05
write.csv(T, file.path(OUT, "table_ordinal_tests.csv"), row.names = FALSE)

con <- list()
for (label in T$scope[T$detected]) {
  m <- fits[[label]]; r <- T[T$scope == label, ]
  cc <- do.call(rbind, lapply(K, function(k) data.frame(question = r$question, signal = r$signal, contrast = paste(k, "vs C1"),
                                                         t(lincomb(m, w_inter(k))))))
  cc$p_holm <- p.adjust(cc$p, "holm"); cc$odds_ratio <- exp(cc$estimate); cc$or_lo <- exp(cc$lo); cc$or_hi <- exp(cc$hi)
  con[[label]] <- cc
}
if (length(con)) write.csv(do.call(rbind, con), file.path(OUT, "table_followup_contrasts.csv"), row.names = FALSE)
write.csv(do.call(rbind, po), file.path(OUT, "table_po_check.csv"), row.names = FALSE)

# ---- comparison line: the October model at n = 36 (one model per question, signal as an adjustment term)
oct <- list()
for (q in c("q1", "q2", "q3", "q4", "q5")) {
  res <- test_scope(prep(q, "pooled"), "hwd * condition + signal + distractor", "hwd + condition + signal + distractor", paste0(q, "_october_model"))
  oct[[q]] <- cbind(question = q, res$row)
}
O <- do.call(rbind, oct); O$p_holm <- p.adjust(O$p, "holm")
write.csv(O, file.path(OUT, "table_october_model_n36.csv"), row.names = FALSE)
write.csv(do.call(rbind, LOG), file.path(OUT, "fit_log.csv"), row.names = FALSE)
cat("\nOrdinal test, Holm over 6 scopes (Q1..Q4), Q5 alone:\n"); print(T[, c("scope", "structure", "chisq", "df", "p", "p_holm", "converged")], row.names = FALSE)
if (length(con)) { cat("\nFollow-up contrasts:\n"); print(do.call(rbind, con)[, c("question", "signal", "contrast", "odds_ratio", "or_lo", "or_hi", "p_holm")], row.names = FALSE) }
cat("\nOctober model at n = 36, Holm over 5:\n"); print(O[, c("question", "structure", "chisq", "p", "p_holm", "converged")], row.names = FALSE)
cat("\nAll fits converged:", all(sapply(LOG, function(x) isTRUE(x$converged))), "\n")
writeLines(capture.output(sessionInfo()), file.path(OUT, "session_info.txt"))
