# Build the brief's figures from docs/results/metrics.json, plus an architecture diagram.
# Run from the repository root:  Rscript docs/brief/make_figures.R

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
HERE <- if (length(script)) dirname(normalizePath(script)) else getwd()
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RESULTS <- file.path(dirname(HERE), "results")
dir.create(FIG, showWarnings = FALSE)

ORDER <- c("Popularity", "ItemKNN", "EASE", "SASRec", "Reranker")
COLORS <- c(Popularity = BRIEF_BASE, ItemKNN = BRIEF_PAL[["slate"]], EASE = BRIEF_PAL[["teal"]],
            SASRec = BRIEF_PAL[["navy"]], Reranker = BRIEF_PAL[["ochre"]])

# ---- Pipeline overview (canvas units are inches) ------------------------------
architecture <- function(path) {
  nodes <- data.frame(
    id = c("data", "split", "base", "ease", "sasrec", "merge", "lgbm", "eval"),
    x  = c(0.5, 1.65, 3.025, 3.025, 3.025, 4.45, 5.5, 3.575),
    y  = c(1.5, 1.5, 2.05, 1.5, 0.95, 1.5, 1.5, 0.2),
    w  = c(0.95, 0.95, 1.2, 1.2, 1.2, 0.95, 0.95, 4.8),
    h  = c(0.62, 0.62, 0.46, 0.46, 0.46, 0.62, 0.62, 0.36),
    label = c("MovieLens-1M\n1.0M ratings\n6,040 users",
              "Chronological\nleave-last-out\ntrain | val | test",
              "Popularity, ItemKNN\n(baselines)",
              "EASE (closed-form,\ntuned on val)",
              "SASRec transformer\n(3 seeds, early stop)",
              "Merge top-100\ncandidates\n+ 10 features",
              "LightGBM\nLambdaRank\n(trained on val)",
              paste0("Full-catalog evaluation on the held-out last item: HR@10, NDCG@10, Recall@K,\n",
                     "catalog coverage, popularity share, bootstrap CIs over users")),
    kind = c("plain", "plain", "plain", "main", "main", "accent", "accent", "plain")
  )
  seg <- function(x, y, xend, yend) data.frame(x = x, y = y, xend = xend, yend = yend)
  ar <- arrow(length = unit(0.11, "cm"), type = "closed")
  # Every retriever is scored on test (dashed frame to evaluation). ItemKNN scores and ranks
  # are re-ranker features, so the baseline box also feeds the merge.
  lines <- rbind(seg(2.125, 1.5, 2.275, 1.5), seg(2.275, 0.95, 2.275, 2.05),
                 seg(3.625, 2.05, 3.825, 2.05), seg(3.625, 1.5, 3.825, 1.5),
                 seg(3.625, 0.95, 3.825, 0.95), seg(3.825, 0.95, 3.825, 2.05))
  arrows <- rbind(seg(0.975, 1.5, 1.175, 1.5),
                  seg(2.275, 2.05, 2.425, 2.05), seg(2.275, 1.5, 2.425, 1.5),
                  seg(2.275, 0.95, 2.425, 0.95),
                  seg(3.825, 1.5, 3.975, 1.5), seg(4.925, 1.5, 5.025, 1.5),
                  seg(3.025, 0.66, 3.025, 0.38), seg(5.5, 1.19, 5.5, 0.38))
  p <- diagram_brief(nodes, xlim = c(0, 6), ylim = c(0, 2.4), size = 2.75) +
    annotate("rect", xmin = 2.36, xmax = 3.69, ymin = 0.66, ymax = 2.34, fill = NA,
             colour = BRIEF_PAL[["slate"]], linewidth = 0.45, linetype = "dashed") +
    geom_segment(data = lines, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = "#555555", linewidth = 0.45) +
    geom_segment(data = arrows, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = "#555555", linewidth = 0.45, arrow = ar)
  save_brief(p, path, width = 6.0, height = 2.48)
}

model_names <- function(m) ORDER[ORDER %in% names(m$models)]

# ---- Accuracy bars ------------------------------------------------------------
accuracy_bars <- function(m, path) {
  names <- model_names(m)
  df <- do.call(rbind, lapply(list(c("ndcg10", "NDCG@10 (test, 95% bootstrap CI)"),
                                   c("hr10", "HR@10 (test, 95% bootstrap CI)")), function(k)
    do.call(rbind, lapply(names, function(n) {
      v <- m$models[[n]][[k[1]]]
      data.frame(model = n, panel = k[2], mean = v$mean, lo = v$lo, hi = v$hi)
    }))))
  df$model <- factor(df$model, levels = names)
  df$panel <- factor(df$panel, levels = unique(df$panel))
  # headroom per panel for the value labels
  top <- aggregate(hi ~ panel, df, max)
  top$hi <- top$hi * 1.15
  p <- ggplot(df, aes(model, mean, fill = model)) +
    geom_col(width = 0.68) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.22, linewidth = 0.35, colour = "#444444") +
    geom_text(aes(y = hi, label = sprintf("%.3f", mean)), vjust = -0.5, size = 2.6,
              family = BRIEF_FONT, colour = BRIEF_INK) +
    geom_blank(data = top, aes(x = 1, y = hi), inherit.aes = FALSE) +
    facet_wrap(~panel, scales = "free_y") +
    scale_fill_manual(values = COLORS, guide = "none") +
    scale_y_continuous(expand = expansion(mult = c(0, 0.02))) +
    labs(x = NULL, y = NULL) +
    theme_brief(base_size = 9) +
    theme(axis.text.x = element_text(angle = 25, hjust = 1, vjust = 1))
  save_brief(p, path, width = 5.6, height = 2.15)
}

# ---- Accuracy against popularity concentration ---------------------------------
popularity_panel <- function(m) {
  names <- model_names(m)
  df <- do.call(rbind, lapply(names, function(n) {
    d <- m$models[[n]]
    data.frame(model = n, x = d$head_share10, y = d$ndcg10$mean,
               label = sprintf("%s (cov. %.0f%%)", n, 100 * d$coverage10))
  }))
  # Label offsets in data units, chosen so no label covers a point.
  off <- data.frame(model = ORDER, dx = c(-0.02, -0.025, -0.022, 0.022, 0.022),
                    dy = c(-0.013, 0.0, 0.011, -0.011, 0.007), hj = c(1, 1, 1, 0, 0))
  df <- merge(df, off, by = "model")
  df$model <- factor(df$model, levels = names)
  ggplot(df, aes(x, y, colour = model)) +
    geom_point(size = 2.6) +
    geom_text(aes(x = x + dx, y = y + dy, label = label, hjust = hj), size = 2.6,
              family = BRIEF_FONT, colour = BRIEF_INK) +
    scale_colour_manual(values = COLORS, guide = "none") +
    scale_x_continuous(limits = c(0.35, 1.08), breaks = seq(0.4, 1.0, 0.1)) +
    scale_y_continuous(limits = c(0, 0.205)) +
    labs(x = "share of top-10 slots given to\nthe 10% most popular films", y = "test NDCG@10") +
    theme_brief(base_size = 9, grid = "both")
}

training_panel <- function(m) {
  seed_cols <- unname(BRIEF_PAL[c("navy", "ochre", "plum")])
  curves <- do.call(rbind, lapply(names(m$sasrec_curves), function(s) {
    pts <- Filter(function(e) !is.null(e$val_ndcg10), m$sasrec_curves[[s]])
    if (!length(pts)) return(NULL)
    data.frame(series = paste("seed", s), epoch = vapply(pts, function(e) e$epoch, 0),
               ndcg = vapply(pts, function(e) e$val_ndcg10, 0))
  }))
  tun <- m$tuning
  keys <- names(tun$ease_lambda_val_ndcg10)
  ease <- tun$ease_lambda_val_ndcg10[[keys[as.numeric(keys) == as.numeric(tun$ease_best_lambda)]]]
  lev <- c(unique(curves$series), "EASE")
  cols <- setNames(c(seed_cols[seq_along(unique(curves$series))], COLORS[["EASE"]]), lev)
  ltys <- setNames(c(rep("solid", length(lev) - 1), "dashed"), lev)
  hl <- data.frame(series = factor("EASE", levels = lev), y = ease)
  curves$series <- factor(curves$series, levels = lev)
  ggplot(curves, aes(epoch, ndcg, colour = series, linetype = series)) +
    geom_hline(data = hl, aes(yintercept = y, colour = series, linetype = series), linewidth = 0.55) +
    geom_line(linewidth = 0.55) +
    geom_point(size = 0.7) +
    scale_colour_manual(values = cols, breaks = lev) +
    scale_linetype_manual(values = ltys, breaks = lev) +
    labs(x = "epoch", y = "validation NDCG@10") +
    theme_brief(base_size = 9, grid = "both") +
    theme(legend.position = "inside", legend.position.inside = c(0.98, 0.13),
          legend.justification = c(1, 0), legend.key.width = unit(1.3, "lines"),
          legend.background = element_rect(fill = "white", colour = NA))
}

popularity_and_training <- function(m, path) {
  a <- popularity_panel(m) + panel_label("Accuracy vs. popularity concentration")
  b <- training_panel(m) + panel_label("SASRec early stopping")
  save_brief_row(list(a, b), path, width = 6.1, height = 2.55)
}

# ---- Recall@K -----------------------------------------------------------------
recall_curve <- function(m, path) {
  names <- model_names(m)
  df <- do.call(rbind, lapply(names, function(n) {
    rc <- m$models[[n]]$recall_curve
    ks <- sort(as.integer(names(rc)))
    data.frame(model = n, k = ks, recall = vapply(as.character(ks), function(k) rc[[k]], 0))
  }))
  df$model <- factor(df$model, levels = names)
  p <- ggplot(df, aes(k, recall, colour = model)) +
    geom_line(linewidth = 0.6) +
    geom_point(size = 1.1) +
    scale_x_log10(breaks = c(1, 5, 10, 20, 50, 100)) +
    scale_colour_manual(values = COLORS) +
    labs(x = "K (log scale)", y = "Recall@K (test)") +
    theme_brief(base_size = 9, grid = "both") +
    theme(legend.position = "inside", legend.position.inside = c(0.02, 0.98),
          legend.justification = c(0, 1), legend.key.height = unit(0.75, "lines"),
          legend.background = element_rect(fill = "white", colour = NA))
  save_brief(p, path, width = 3.75, height = 2.45)
}

architecture(file.path(FIG, "architecture.png"))
mfile <- file.path(RESULTS, "metrics.json")
if (file.exists(mfile)) {
  m <- fromJSON(mfile, simplifyVector = FALSE)
  accuracy_bars(m, file.path(FIG, "accuracy.png"))
  popularity_and_training(m, file.path(FIG, "popularity_training.png"))
  recall_curve(m, file.path(FIG, "recall_curve.png"))
  # Single-panel versions kept in the figures folder (not cited in the brief).
  save_brief(popularity_panel(m), file.path(FIG, "accuracy_vs_popularity.png"), width = 3.6, height = 2.5)
  save_brief(training_panel(m), file.path(FIG, "sasrec_training.png"), width = 3.6, height = 2.4)
}
