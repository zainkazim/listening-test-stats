# Step 19 check (decided AFTER the run, labelled as such): Q3 base model failed the 0.001 gradient rule under R1
# (max |gradient| 0.00117). Q3 signal main, distractor main and headphone x distractor refitted with R0 (listener only).
# Planned result in table_secondary_tests.csv is unchanged; this file is a check only.
src <- readLines("s17_secondary_signal_distractor.R"); cut <- grep("^B <- ", src)
eval(parse(text = src[1:(cut - 1)]))
d <- prep("q3"); f <- function(fx) fit(fx, RE$R0, d, NAGQ[["R0"]])
B <- "hwd * condition + signal + distractor"
m <- list(base = f(B), no_signal = f("hwd * condition + distractor"), no_distr = f("hwd * condition + signal"),
          dis_hwd = f(paste(B, "+ hwd:distractor")))
row <- function(term, a, b) { l <- lrt(a$m, b$m); data.frame(question = "q3", term = term, structure = "R0 (check)",
  chisq = l[["chisq"]], df = l[["df"]], p = l[["p"]], converged = a$converged && b$converged, max_gradient = max(a$max_gradient, b$max_gradient)) }
R <- rbind(row("signal (main)", m$base, m$no_signal), row("distractor/block (main)", m$base, m$no_distr),
           row("headphone x distractor/block", m$dis_hwd, m$base))
print(R, row.names = FALSE); write.csv(R, file.path(OUT, "check_q3_R0_after_run.csv"), row.names = FALSE)
