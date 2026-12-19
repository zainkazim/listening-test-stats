# Step 17: binary mixed models at fixed cut points, as an additional check next to the ordinal model of step 16.
# Plan written before the run: 17_binary_po_check/METHOD.txt (question, cut points, correction, reading rule).
#
# Per scope and cut point c in {4, 3, 5}: y = rating >= c, glmer binomial logit,
#   y ~ hwd * condition + distractor [+ signal when pooled] + (1|participant), conditions C1 to C5.
#   LR test of hwd x condition (4 df). Holm per cut point over the 6 scopes of Q1..Q4; Q5 alone.
#   Where detected: 4 contrasts (DT770 change minus Mushroom change, Ck vs C1), Wald, Holm over 4.
# Run from scripts\:  Rscript s14_binary_po_check.R

.libPaths(c(file.path(Sys.getenv("LOCALAPPDATA"), "R/win-library/4.6"), .libPaths()))
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
ROOT <- dirname(here); OUT <- file.path(ROOT, "17_binary_po_check")
COND <- c("C1", "C2", "C3", "C4", "C5"); K <- COND[-1]; CUTS <- c(4, 3, 5)
MAX_EST <- 10; MAX_SE <- 5

TR <- read.csv(file.path(ROOT, "00_data", "trials_long.csv"), stringsAsFactors = FALSE)
SC <- read.csv(file.path(ROOT, "00_data", "signal_scopes.csv"), stringsAsFactors = FALSE)
SC$split <- toupper(as.character(SC$split_by_signal)) == "TRUE"
SCOPES <- do.call(rbind, lapply(seq_len(nrow(SC)), function(i)
  data.frame(question = SC$question[i], signal = if (SC$split[i]) c("speech", "sax") else "pooled")))

prep <- function(q, sig, cut) {
  d <- TR[TR$condition %in% COND & (sig == "pooled" | TR$signal == sig), ]
  data.frame(y = as.integer(d[[q]] >= cut),
             hwd = factor(tolower(d$headphone), levels = c("mushroom", "dt770")),
             condition = factor(d$condition, levels = COND), signal = factor(d$signal, levels = c("speech", "sax")),
             distractor = factor(d$drums, levels = c("off", "on")), participant = factor(d$participant))
}

fit <- function(f, d) {
  w <- NULL
  m <- withCallingHandlers(
    tryCatch(glmer(as.formula(f), data = d, family = binomial,
                   control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))),
             error = function(e) { w <<- c(w, conditionMessage(e)); NULL }),
    warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  conv <- !is.null(m) && is.null(m@optinfo$conv$lme4$messages)
  list(m = m, converged = conv, warn = paste(unique(w), collapse = " | "))
}
separated <- function(m) { s <- summary(m)$coefficients; any(abs(s[, 1]) > MAX_EST | s[, 2] > MAX_SE) }

tests <- list(); con <- list(); LOG <- character()
for (cut in CUTS) for (i in seq_len(nrow(SCOPES))) {
  q <- SCOPES$question[i]; sig <- SCOPES$signal[i]; label <- paste(q, sig, sep = "_")
  d <- prep(q, sig, cut)
  adj <- if (sig == "pooled") " + signal + distractor" else " + distractor"
  full <- fit(paste0("y ~ hwd * condition", adj, " + (1|participant)"), d)
  red <- fit(paste0("y ~ hwd + condition", adj, " + (1|participant)"), d)
  ok <- full$converged && red$converged && !separated(full$m)
  chisq <- if (ok) as.numeric(2 * (logLik(full$m) - logLik(red$m))) else NA
  tests[[length(tests) + 1]] <- data.frame(cut = paste0(">=", cut), question = q, signal = sig, scope = label,
    share_yes = mean(d$y), chisq = chisq, df = 4, p = if (ok) pchisq(max(chisq, 0), 4, lower.tail = FALSE) else NA,
    estimable = ok, n_ratings = nrow(d))
  LOG <- c(LOG, sprintf("cut >=%d %-10s converged full %s reduced %s separated %s %s", cut, label, full$converged,
                        red$converged, if (is.null(full$m)) NA else separated(full$m), full$warn))
  assign(paste0("M_", cut, "_", label), full$m)
}
T <- do.call(rbind, tests)
T$family <- ifelse(T$question == "q5", "Q5 alone", "Q1-Q4, 6 scopes")
T$p_holm <- NA
# not estimable: stays in its family with p = 1, family size fixed at 6 (CORRECTION_FAMILIES.txt; the first run left
# such scopes out, kept in _superseded_20261018b_before_families)
T$p_family <- ifelse(T$estimable, T$p, 1)
for (cut in unique(T$cut)) {
  s <- T$cut == cut & T$question != "q5"; T$p_holm[s] <- p.adjust(T$p_family[s], "holm")
  s5 <- T$cut == cut & T$question == "q5"; T$p_holm[s5] <- T$p_family[s5]
}
T$p_holm[!T$estimable] <- NA
T$detected <- !is.na(T$p_holm) & T$p_holm < .05
write.csv(T, file.path(OUT, "table_binary_tests.csv"), row.names = FALSE)

for (j in which(T$detected)) {
  m <- get(paste0("M_", sub(">=", "", T$cut[j]), "_", T$scope[j])); b <- fixef(m); V <- as.matrix(vcov(m))
  cc <- do.call(rbind, lapply(K, function(k) {
    nm <- paste0("hwddt770:condition", k); est <- b[[nm]]; se <- sqrt(V[nm, nm])
    data.frame(cut = T$cut[j], scope = T$scope[j], contrast = paste(k, "vs C1"), estimate = est, se = se,
               odds_ratio = exp(est), or_lo = exp(est - 1.96 * se), or_hi = exp(est + 1.96 * se), p = 2 * pnorm(-abs(est / se)))
  }))
  cc$p_holm <- p.adjust(cc$p, "holm"); con[[length(con) + 1]] <- cc
}
if (length(con)) write.csv(do.call(rbind, con), file.path(OUT, "table_binary_contrasts.csv"), row.names = FALSE)

out <- c(LOG, "", capture.output(print(T[, c("cut", "scope", "share_yes", "chisq", "p", "p_holm", "estimable", "detected")], row.names = FALSE)))
if (length(con)) out <- c(out, "", capture.output(print(do.call(rbind, con)[, c("cut", "scope", "contrast", "odds_ratio", "or_lo", "or_hi", "p_holm")], row.names = FALSE)))
writeLines(out, file.path(OUT, "log.txt")); cat(out, sep = "\n")
