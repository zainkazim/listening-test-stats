# Step 19: formal secondary tests asked by the supervisor (feedback 14 Oct 2026): signal main, signal x headphone,
# distractor/block main, headphone x distractor. Spec = October secondary set (archive MOM\revisions\scripts\models.R),
# one model set per question on all ratings C1..C5 (both signals, both blocks). Plan: 19_secondary_signal_distractor\METHOD.txt
# Fit rule and helpers copied from s12_ordinal_interaction.R.
# Run from scripts\:  Rscript s17_secondary_signal_distractor.R

.libPaths(c(file.path(Sys.getenv("LOCALAPPDATA"), "R/win-library/4.6"), .libPaths()))
suppressPackageStartupMessages(library(ordinal))
args <- commandArgs(trailingOnly = FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
ROOT <- dirname(here); OUT <- file.path(ROOT, "19_secondary_signal_distractor"); dir.create(OUT, showWarnings = FALSE)
COND <- c("C1", "C2", "C3", "C4", "C5")
RE <- list(R1 = "(1|participant) + (1|participant:condition)", R0 = "(1|participant)")
NAGQ <- c(R1 = 1, R0 = 10); BOUNDARY_SD <- 0.01; GRAD_TOL <- 1e-3

TR <- read.csv(file.path(ROOT, "00_data", "trials_long.csv"), stringsAsFactors = FALSE)
prep <- function(q) {
  d <- TR[TR$condition %in% COND, ]
  data.frame(rating = factor(d[[q]], levels = 1:6, ordered = TRUE),
             hwd = factor(tolower(d$headphone), levels = c("mushroom", "dt770")),
             condition = factor(d$condition, levels = COND), signal = factor(d$signal, levels = c("speech", "sax")),
             distractor = factor(d$drums, levels = c("off", "on")), participant = factor(d$participant))
}

# ---- fit rule, unchanged from s12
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

B <- "hwd * condition + signal + distractor"
LOG <- list(); TESTS <- list(); EST <- list()
for (q in c("q1", "q2", "q3", "q4", "q5")) {
  d <- prep(q)
  r1 <- fit(B, RE$R1, d, NAGQ[["R1"]]); sd_pc <- if (is.null(r1$m)) NA else sd_of(r1$m, "participant:condition")
  st <- if (!is.na(sd_pc) && sd_pc >= BOUNDARY_SD) "R1" else "R0"
  fq <- function(fx) fit(fx, RE[[st]], d, NAGQ[[st]])
  m <- list(base = if (st == "R1") r1 else fq(B),
            no_signal = fq("hwd * condition + distractor"),
            no_distr = fq("hwd * condition + signal"),
            sig = fq(paste(B, "+ signal:condition + signal:hwd")),
            sig_no_sh = fq(paste(B, "+ signal:condition")),
            dis_hwd = fq(paste(B, "+ hwd:distractor")))
  for (n in names(m)) LOG[[length(LOG) + 1]] <- data.frame(question = q, model = n, structure = st,
    converged = m[[n]]$converged, max_gradient = m[[n]]$max_gradient, optimizer = m[[n]]$optimizer, warnings = m[[n]]$warn)
  TT <- function(term, fl, rd) { l <- lrt(fl$m, rd$m)
    data.frame(question = q, term = term, structure = st, chisq = l[["chisq"]], df = l[["df"]], p = l[["p"]],
               converged = fl$converged && rd$converged, max_gradient = max(fl$max_gradient, rd$max_gradient)) }
  TESTS[[q]] <- rbind(TT("signal (main)", m$base, m$no_signal), TT("signal x headphone", m$sig, m$sig_no_sh),
                      TT("distractor/block (main)", m$base, m$no_distr), TT("headphone x distractor/block", m$dis_hwd, m$base))
  E <- function(term, contrast, mod, w) data.frame(question = q, term = term, contrast = contrast, t(lincomb(mod, w)))
  EST[[q]] <- rbind(
    E("signal (main)", "sax vs speech, both headphones", m$base$m, c(signalsax = 1)),
    E("signal x headphone", "(sax vs speech) DT770 relative to Mushroom", m$sig$m, c("hwddt770:signalsax" = 1)),
    E("signal x headphone", "sax vs speech inside Mushroom", m$sig$m, c(signalsax = 1)),
    E("signal x headphone", "sax vs speech inside DT770", m$sig$m, c(signalsax = 1, "hwddt770:signalsax" = 1)),
    E("distractor/block (main)", "ON (block 2) vs OFF (block 1), both headphones", m$base$m, c(distractoron = 1)),
    E("headphone x distractor/block", "(ON vs OFF) DT770 relative to Mushroom", m$dis_hwd$m, c("hwddt770:distractoron" = 1)),
    E("headphone x distractor/block", "ON vs OFF inside Mushroom", m$dis_hwd$m, c(distractoron = 1)),
    E("headphone x distractor/block", "ON vs OFF inside DT770", m$dis_hwd$m, c(distractoron = 1, "hwddt770:distractoron" = 1)))
  cat(q, st, "done\n")
}
T <- do.call(rbind, TESTS); T$p_holm <- NA; T$p_holm_q1to5_october <- NA
for (tm in unique(T$term)) {
  i <- T$term == tm; i14 <- i & T$question != "q5"
  T$p_holm[i14] <- p.adjust(T$p[i14], "holm"); T$p_holm[i & T$question == "q5"] <- T$p[i & T$question == "q5"]
  T$p_holm_q1to5_october[i] <- p.adjust(T$p[i], "holm")
}
T$detected <- T$converged & T$p_holm < .05
X <- do.call(rbind, EST); X$odds_ratio <- exp(X$estimate); X$or_lo <- exp(X$lo); X$or_hi <- exp(X$hi)
write.csv(T, file.path(OUT, "table_secondary_tests.csv"), row.names = FALSE)
write.csv(X, file.path(OUT, "table_secondary_estimates.csv"), row.names = FALSE)
write.csv(do.call(rbind, LOG), file.path(OUT, "fit_log.csv"), row.names = FALSE)
print(T, row.names = FALSE); print(X[, c("question", "term", "contrast", "odds_ratio", "or_lo", "or_hi", "p")], row.names = FALSE)
cat("\nAll fits converged:", all(sapply(LOG, function(x) isTRUE(x$converged))), "\n")
writeLines(capture.output(sessionInfo()), file.path(OUT, "session_info.txt"))
