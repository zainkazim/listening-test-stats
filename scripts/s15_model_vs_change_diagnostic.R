# Step 18 (diagnostic, added after inspecting results): step 16 contrasts for ALL scopes, without the overall gate,
# next to the step 12 change from C1 test. Plan: 18_model_vs_change_diagnostic/METHOD.txt.
# The model, fit rule and contrast code are taken from s12 itself (its definitions up to the main loop are evaluated
# here), so this step cannot drift from step 16.
# Run from scripts\:  Rscript s15_model_vs_change_diagnostic.R

args <- commandArgs(trailingOnly = FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
src <- readLines(file.path(here, "s12_ordinal_interaction.R"))
stop_at <- grep("^tests <- list\\(\\)", src)[1]; stopifnot(!is.na(stop_at))
local({ commandArgs <- function(trailingOnly = FALSE) args; eval(parse(text = src[1:(stop_at - 1)]), envir = globalenv()) })
OUT <- file.path(ROOT, "18_model_vs_change_diagnostic")

CH <- read.csv(file.path(ROOT, "12_exploratory_change", "table_change_from_C1.csv"), stringsAsFactors = FALSE)
CH <- CH[CH$condition %in% K, ]
CH$p_holm4 <- ave(CH$p, CH$question, CH$signal, FUN = function(p) p.adjust(p, "holm"))

rows <- list()
for (i in seq_len(nrow(SCOPES))) {
  q <- SCOPES$question[i]; sig <- SCOPES$signal[i]; label <- paste(q, sig, sep = "_")
  d <- prep(q, sig); adj <- if (sig == "pooled") " + signal + distractor" else " + distractor"
  res <- test_scope(d, paste0("hwd * condition", adj), paste0("hwd + condition", adj), label)
  m <- res$full$m
  cc <- do.call(rbind, lapply(K, function(k) data.frame(question = q, signal = sig, condition = k, t(lincomb(m, w_inter(k))))))
  cc$model_odds_ratio <- exp(cc$estimate); cc$model_p_holm4 <- p.adjust(cc$p, "holm")
  cc$model_overall_p <- res$row$p; cc$ratings_per_listener_condition <- nrow(d) / (nlevels(d$participant) * length(COND))
  rows[[label]] <- cc
}
M <- do.call(rbind, rows); names(M)[names(M) == "p"] <- "model_p"
S <- merge(M, CH[, c("question", "signal", "condition", "median_change_mushroom", "median_change_dt770", "p", "p_holm4")],
           by = c("question", "signal", "condition"))
names(S)[names(S) == "p"] <- "change_p"; names(S)[names(S) == "p_holm4"] <- "change_p_holm4"
S <- S[order(S$question, S$signal, S$condition), c("question", "signal", "condition", "ratings_per_listener_condition",
       "model_overall_p", "model_odds_ratio", "model_p", "model_p_holm4", "median_change_mushroom", "median_change_dt770",
       "change_p", "change_p_holm4")]
write.csv(S, file.path(OUT, "table_side_by_side.csv"), row.names = FALSE)
out <- capture.output(print(S, digits = 3, row.names = FALSE)); writeLines(out, file.path(OUT, "log.txt")); cat(out, sep = "\n")
