library(ggplot2)
library(patchwork)

args <- commandArgs(trailingOnly = TRUE)
revision <- args[1]
skill_scripts <- Sys.getenv("GMS_PANEL_AUDIT_DIR")
audit <- nzchar(skill_scripts)
if (audit) source(file.path(skill_scripts, "panel_alignment.R"))
figures <- file.path(revision, "deliverables_v10", "figures")
qa <- file.path(revision, "v10_work", "qa")
dir.create(figures, recursive = TRUE, showWarnings = FALSE)
dir.create(qa, recursive = TRUE, showWarnings = FALSE)

theme_set(theme_minimal(base_size = 9, base_family = "sans") + theme(
  panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
  panel.grid.major.y = element_line(colour = "#e6eaed", linewidth = .28),
  plot.title = element_text(face = "bold", size = 9.8),
  axis.title = element_text(size = 8.8), legend.position = "bottom",
  legend.title = element_blank(), plot.tag = element_text(face = "bold", size = 10),
  plot.margin = margin(5, 10, 6, 9)))

render <- function(plot, number, height, panel_ids) {
  path <- file.path(figures, paste("Figure", number))
  if (audit) {
    manifest_path <- file.path(qa, paste0("R", number, "_layout.json"))
    # The generic helper's grid unit conversion returns zero for unresolved null
    # tracks on this platform. Measure the rendered panel viewports on the PDF device.
    layout <- suppressWarnings(write_patchwork_panel_layout(plot, manifest_path, 7.04, height, panel_ids))
    probe <- tempfile(fileext = ".pdf")
    grDevices::pdf(probe, width = 7.04, height = height, useDingbats = FALSE)
    grid::grid.newpage()
    grid::grid.draw(patchworkGrob(plot))
    grid::grid.force()
    views <- grid::grid.ls(viewports = TRUE, grobs = FALSE, print = FALSE)$name
    names <- unique(grep("^panel-[0-9]+[.]", views, value = TRUE))
    names <- names[order(as.integer(sub("^panel-([0-9]+).*", "\\1", names)))]
    stopifnot(length(names) == length(panel_ids))
    for (index in seq_along(names)) {
      grid::seekViewport(names[index])
      low <- grid::deviceLoc(grid::unit(0, "npc"), grid::unit(0, "npc"), valueOnly = TRUE)
      high <- grid::deviceLoc(grid::unit(1, "npc"), grid::unit(1, "npc"), valueOnly = TRUE)
      layout$panels[[index]]$bbox_pt <- 72 * c(low$x, low$y, high$x, high$y)
      grid::upViewport(0)
    }
    grDevices::dev.off()
    unlink(probe)
    jsonlite::write_json(layout, manifest_path, auto_unbox = TRUE, pretty = TRUE)
    status <- system2(Sys.getenv("GMS_AUDIT_PYTHON", "python"), c(shQuote(file.path(skill_scripts, "audit_panel_alignment.py")),
        shQuote(manifest_path), "--strict", "--json-out", shQuote(file.path(qa, paste0("R", number, "_alignment.json")))))
    stopifnot(status == 0)
  }
  png <- tempfile(fileext = ".png")
  tiff <- tempfile(fileext = ".tiff")
  ggsave(png, plot, device = ragg::agg_png, width = 7.04, height = height, dpi = 350, bg = "white")
  ggsave(tiff, plot, device = ragg::agg_tiff, width = 7.04, height = height, dpi = 600,
    compression = "lzw", bg = "white")
  stopifnot(file.copy(png, paste0(path, ".png"), overwrite = TRUE),
            file.copy(tiff, paste0(path, ".tiff"), overwrite = TRUE))
  unlink(c(png,tiff))
  ggsave(paste0(path, ".pdf"), plot, device = grDevices::pdf, width = 7.04, height = height,
         useDingbats = FALSE, bg = "white")
  ggsave(paste0(path, ".svg"), plot, device = svglite::svglite, width = 7.04, height = height, bg = "white")
}

world_labels <- c("baseline" = "Historical baseline", "2060_ssp126" = "SSP1-2.6", "2060_ssp370" = "SSP3-7.0",
  "2060_ssp585" = "SSP5-8.5", "2100_ssp126" = "SSP1-2.6", "2100_ssp370" = "SSP3-7.0", "2100_ssp585" = "SSP5-8.5")
region <- read.csv(file.path(revision, "v9_work", "regional", "regional_rri.csv"))
region <- subset(region, domain == "legacy_forest" & group == "All")
stopifnot(nrow(region) == 7, all(region$cells == 1044231))
colors <- c("Historical baseline" = "#333e46", "SSP1-2.6" = "#277679", "SSP3-7.0" = "#6b5897", "SSP5-8.5" = "#c1532e")

trend <- function(prefix, title) {
  tab <- subset(region, startsWith(world, prefix) | world == "baseline")
  annual <- reshape(tab[c("world", paste0("rri_year", 1:5))], direction = "long", varying = list(paste0("rri_year", 1:5)),
    timevar = "year", v.names = "rri", times = 1:5, idvar = "world")
  annual$series <- factor(world_labels[annual$world], levels = names(colors))
  ggplot(annual, aes(year, rri, colour = series, linetype = series)) +
    geom_line(linewidth = .65) + geom_point(size = 1.4) +
    scale_colour_manual(values = colors) + scale_linetype_manual(values = c("dashed", rep("solid", 3))) +
    scale_x_continuous(breaks = 1:5) + scale_y_continuous(breaks = 97:100) +
    coord_cartesian(ylim = c(96.85, 100)) + labs(x = "Year after fire", y = "Regional RRI (%)", title = title)
}

future <- subset(region, world != "baseline")
future$label <- factor(paste(ifelse(startsWith(future$world, "2060"), "Mid", "Late"), world_labels[future$world]),
                       levels = rev(paste(ifelse(startsWith(future$world, "2060"), "Mid", "Late"), world_labels[future$world])))
share <- ggplot(future, aes(y = label)) +
  geom_col(aes(x = -neg_area_pct, fill = "Decline <2 pp"), width = .66) +
  geom_col(aes(x = -at_least_2pp_loss_area_pct, fill = "Decline >=2 pp"), width = .66) +
  geom_col(aes(x = gain_area_pct, fill = "Increase"), width = .66) +
  geom_vline(xintercept = 0, linewidth = .3, colour = "#4a535a") +
  scale_fill_manual(values = c("Decline <2 pp" = "#eaac8d", "Decline >=2 pp" = "#a73522", "Increase" = "#4b819d"),
                    breaks = c("Decline >=2 pp", "Decline <2 pp", "Increase")) +
  scale_x_continuous(breaks = c(-50,-25,0,25,50), labels = function(x) abs(x), limits = c(-56,56)) +
  labs(x = "Share of mapped forest area (%)", y = NULL, title = "Area with baseline-to-future declines and increases") +
  theme(panel.grid.major.x = element_line(colour = "#e6eaed", linewidth = .28), panel.grid.major.y = element_blank())

plot6 <- wrap_plots(trend("2060", "Mid-century 2041-2070"), trend("2100", "Late century 2071-2100"),
  share, design = "AB\nCC", heights = c(1, 1.1), guides = "collect") + plot_annotation(tag_levels = "a")
plot6 <- plot6 & theme(legend.box = "vertical", legend.key.width = grid::unit(13, "pt"),
                       legend.key.height = grid::unit(9, "pt"))
render(plot6, 6, 6.2, c("a", "b", "c"))

pair_path <- file.path(revision, "reanalysis_from_raw", "23_three_forest_review_followup", "run_20261126",
                       "04_p0_pairs", "rri_final_comparison.csv")
pairs <- read.csv(pair_path, fileEncoding = "UTF-8-BOM")
pairs <- subset(pairs, metric %in% c("burned dRRI", "net effect"))
pairs$world <- factor(pairs$world, levels = rev(future$world))
labels <- setNames(as.character(future$label), future$world)
groups <- c("EBF" = "#216861", "DBF" = "#ab491f", "MF" = "#5368a9")
pairs$type <- factor(pairs$type, levels = names(groups))
forest_plot <- function(metric_name, title) {
  tab <- subset(pairs, metric == metric_name)
  dodge <- position_dodge(width = .62, orientation = "y")
  ggplot(tab, aes(estimate, world, colour = type)) +
    geom_vline(xintercept = 0, linetype = "dashed", linewidth = .43, colour = "#505a60") +
    geom_linerange(aes(xmin = lo, xmax = hi), position = dodge, orientation = "y", linewidth = .38) +
    geom_point(aes(shape = type), position = dodge, size = 1.9) +
    scale_colour_manual(values = groups, labels = c("EBF  n = 660", "DBF  n = 70", "MF  n = 427")) +
    scale_shape_manual(values = c(16,17,15), labels = c("EBF  n = 660", "DBF  n = 70", "MF  n = 427")) +
    scale_y_discrete(labels = labels) + scale_x_continuous(breaks = c(-10,-5,0,5,10)) +
    coord_cartesian(xlim = c(min(-10, min(pairs$lo)-.2), max(10, max(pairs$hi)+.2))) +
    labs(x = "Change (percentage points)", y = NULL, title = title) +
    theme(panel.grid.major.x = element_line(colour = "#e6eaed", linewidth = .28))
}
plot8 <- (forest_plot("burned dRRI", "Change at burned sites") + forest_plot("net effect", "Change after control subtraction") +
  plot_layout(guides = "collect")) + plot_annotation(tag_levels = "a")
render(plot8, 8, 3.85, c("a", "b"))
