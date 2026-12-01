library(ggplot2)
library(patchwork)
library(ragg)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
folder <- args[1]
revision <- dirname(dirname(folder))
inputs <- file.path(dirname(folder), "source_data")
shap_folder <- file.path(revision, "reanalysis_from_raw", "23_three_forest_review_followup",
                         "run_20261126", "12_shap")
worlds <- c("baseline", "2060_ssp126", "2060_ssp370", "2060_ssp585",
            "2100_ssp126", "2100_ssp370", "2100_ssp585")
paths <- rep(c("SSP1-2.6", "SSP3-7.0", "SSP5-8.5"), 2)
row_position <- c(11, 8, 7, 6, 4, 3, 2)
row_labels <- c("Historical", "", "2041-2070", paths[1:3], "2071-2100", paths[4:6])
zone_colours <- c(North="#30648D", Central="#397D72", South="#B5502F", All="#242C32")
zone_shapes <- c(North=16, Central=17, South=15, All=18)
theme_set(theme_minimal(base_size = 9, base_family = "Arial") +
  theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
        panel.grid.major.x = element_line(colour = "#E2E7EA", linewidth = .31),
        axis.text = element_text(colour = "#24313A", size = 8.5),
        plot.title = element_text(face = "bold", size = 9.5),
        legend.text = element_text(size = 8.3), legend.position = "bottom"))
pdfFonts(Arial = pdfFonts("Helvetica")[[1]])

save_plot <- function(plot, stem, width, height) {
  ggsave(file.path(folder, paste0(stem, ".pdf")), plot, device = grDevices::pdf,
         family = "Arial", width = width, height = height, units = "mm", useDingbats = FALSE)
  tmp <- tempfile(fileext = ".png")
  ggsave(tmp, plot, device = ragg::agg_png, width = width, height = height, units = "mm", dpi = 600)
  stopifnot(file.copy(tmp, file.path(folder, paste0(stem, ".png")), overwrite = TRUE))
  unlink(tmp)
}

if (args[2] == "npp") {
  x <- subset(read.csv(file.path(inputs, "v14_regional_npp.csv")), zone == "all")
  stopifnot(nrow(x) == length(worlds), !anyDuplicated(x$world), all(x$cells == 1044231))
  x$y <- row_position[match(x$world, worlds)]
  pre <- "Pre-fire year"
  post <- "Mean of post-fire years 1-5"
  series <- rbind(data.frame(value=x$prefire_npp, y=x$y, phase=pre),
                  data.frame(value=x$mean_post_npp, y=x$y, phase=post))
  series$phase <- factor(series$phase, levels=c(pre, post))
  fig <- ggplot(x, aes(y=y)) +
    geom_segment(aes(x=mean_post_npp,xend=prefire_npp,yend=y), colour="#ADBCC3", linewidth=.65) +
    geom_point(data=series, aes(x=value, colour=phase, shape=phase), size=2.8) +
    geom_text(aes(x=mean_post_npp-.0018, label=sprintf("%.3f", mean_post_npp)),
              hjust=1, size=3.1, colour="#1A586C") +
    geom_text(aes(x=prefire_npp+.0018, label=sprintf("%.3f", prefire_npp)),
              hjust=0, size=3.1, colour="#3E4F59") +
    scale_y_continuous(breaks=11:2, labels=row_labels, limits=c(1.45,11.65), expand=c(0,0)) +
    scale_x_continuous(breaks=seq(1.30,1.38,.02), limits=c(1.288,1.386), expand=c(0,0)) +
    scale_colour_manual(values=setNames(c("#506671","#007B95"),c(pre, post)), name=NULL) +
    scale_shape_manual(values=setNames(c(17,16),c(pre, post)), name=NULL) +
    labs(x=expression("Area-weighted NPP (kg C " * m^{-2} * " " * yr^{-1} * ")"), y=NULL) +
    theme(plot.margin=margin(5,11,4,8), axis.text.y=element_text(hjust=1),
          panel.grid.major.x=element_blank())
  save_plot(fig, "Figure 5 regional NPP v15", 151, 112)
}

if (args[2] == "rri") {
  x <- subset(read.csv(file.path(inputs, "regional_rri.csv")),
              domain == "legacy_forest" & world %in% worlds[-1])
  stopifnot(nrow(x)==24, !anyDuplicated(x[c("world","group")]))
  x$y <- row_position[match(x$world, worlds)]
  x$group <- factor(x$group, levels=names(zone_colours))
  total <- subset(x, group=="All")
  zones <- subset(x, group!="All")
  axis <- scale_y_continuous(breaks=9:2, labels=row_labels[3:10],
                             limits=c(1.55, 9.38), expand=c(0,0))
  background <- theme(plot.margin=margin(2,5,1,3),
                      legend.spacing.x=unit(0.9,"mm"),
                      legend.key.width=unit(3.2,"mm"))
  hide_y <- theme(axis.text.y=element_blank(), axis.ticks.y=element_blank())
  separator <- geom_hline(yintercept=5.4, colour="#D2DADE", linewidth=.32)
  g <- ggplot(total, aes(delta_pp,y)) + separator +
    geom_col(fill="#46728E",width=.52,orientation="y") +
    geom_text(aes(x=delta_pp+.025,label=sprintf("+%.2f",delta_pp)), hjust=0,
              size=2.85, colour="#24313A") +
    scale_x_continuous(breaks=c(0,.25,.50,.75), limits=c(0,.9), expand=c(0,0)) +
    axis + labs(x="Change in RRI (pp)", y=NULL,title="g  Regional mean") + background +
    theme(panel.grid.major.x=element_blank())
  h <- ggplot(x, aes(neg_area_pct,y,colour=group,shape=group)) + separator +
    geom_point(size=2.0, position=position_dodge(width=.58,orientation="y")) +
    scale_colour_manual(values=zone_colours, name=NULL) +
    scale_shape_manual(values=zone_shapes, name=NULL) +
    scale_x_continuous(breaks=seq(45,60,5), limits=c(41.5,61.5), expand=c(0,0)) +
    axis + labs(x="% of zone area",y=NULL,title="h  Share with decline") + hide_y + background +
    guides(colour=guide_legend(nrow=2,byrow=TRUE),shape=guide_legend(nrow=2,byrow=TRUE))
  i <- ggplot(zones, aes(neg_area_km2/1000,y,fill=group)) + separator +
    geom_col(width=.55, orientation="y",position=position_stack(reverse=TRUE)) +
    scale_fill_manual(values=zone_colours[1:3], name=NULL) +
    scale_x_continuous(breaks=seq(0,400,100),limits=c(0,440),expand=c(0,0)) +
    axis + labs(x=expression("Area (1,000 " * km^2 * ")"),y=NULL,title="i  Area with decline") +
    hide_y + background + guides(fill=guide_legend(nrow=2,byrow=TRUE))
  fig <- (g+h+i) + plot_annotation(
    title="Below baseline (red), near zero (pale), above baseline (blue)",
    theme=theme(plot.title=element_text(size=8.8,hjust=.5,face="plain"),
                plot.margin=margin(0,4,2,4)))
  width <- 179.324/25.4
  height <- 76/25.4
  grDevices::pdf(file.path(folder,"v15_spatial_stats.pdf"),width=width,height=height,
                 family="Arial",useDingbats=FALSE)
  grid::grid.newpage()
  grid::grid.draw(patchworkGrob(fig))
  grid::grid.force()
  vp <- grid::grid.ls(viewports=TRUE,grobs=FALSE,print=FALSE)$name
  panels <- lapply(seq_len(3), function(index) {
    found <- unique(grep(sprintf("^panel-%d\\.",index),vp,value=TRUE))
    stopifnot(length(found)==1)
    grid::seekViewport(found)
    lower <- grid::deviceLoc(unit(0,"npc"),unit(0,"npc"),valueOnly=TRUE)
    upper <- grid::deviceLoc(unit(1,"npc"),unit(1,"npc"),valueOnly=TRUE)
    grid::upViewport(0)
    list(id=letters[6+index],bbox_pt=72*c(lower$x,lower$y,upper$x,upper$y))
  })
  jsonlite::write_json(list(schema_version=1L,backend="r-patchwork",
       figure=list(width_pt=width*72,height_pt=height*72),panels=panels,
       row_groups=list(c("g","h","i"))), file.path(folder,"Figure 6 statistics v15.alignment.json"),
       auto_unbox=TRUE,pretty=TRUE)
  dev.off()
}

if (args[2] == "shap") {
  data <- read.csv(file.path(shap_folder,"shap_group_share.csv"), fileEncoding="UTF-8-BOM")
  stopifnot(nrow(data)==84, all(abs(aggregate(share ~ world + type,data,sum)$share-1)<1e-8))
  data$column <- match(data$world,worlds)
  data$row <- 15-(match(data$type,c("EBF","DBF","MF"))-1)*5-
    (match(data$group,c("temperature","precipitation","soil","terrain"))-1)
  windows <- data.frame(x=c(1,3,6),label=c("1981-2010","2041-2070","2071-2100"))
  fig <- ggplot(data,aes(column,row)) +
    geom_tile(aes(fill=100*share),width=.96,height=.95) +
    geom_text(aes(label=sprintf("%.0f",100*share)),size=3,colour="#143044") +
    geom_segment(data=windows[-1,],aes(x=x-1.3,xend=x+1.3),
                 y=16.48,yend=16.48,inherit.aes=FALSE,colour="#748D99",linewidth=.3) +
    geom_text(data=windows,aes(x=x,label=label),y=17.04,inherit.aes=FALSE,
              fontface="bold",size=3.05,colour="#143044") +
    annotate("text",x=1:7,y=15.88,label=c("Historical",paths),size=2.85,colour="#143044") +
    annotate("segment",x=c(1.5,4.5),xend=c(1.5,4.5),y=1.55,yend=15.48,
                 colour="#A6BBC5",linewidth=.25) +
    scale_fill_gradient(low="#F4FAFC",high="#64B5D6",limits=c(0,46),
      breaks=c(0,10,20,30,40),name="Share of mean absolute SHAP (%)") +
    scale_x_continuous(breaks=NULL,limits=c(.48,7.52),expand=c(0,0)) +
    scale_y_continuous(breaks=c(15:12,10:7,5:2),limits=c(1.5,17.55),expand=c(0,0),
      labels=c("EBF  Temperature","Precipitation","Soil","Terrain","DBF  Temperature",
               "Precipitation","Soil","Terrain","MF  Temperature","Precipitation","Soil","Terrain")) +
    labs(x=NULL,y=NULL,title="SHAP attribution by forest type and climate window") +
    theme(panel.grid=element_blank(),plot.margin=margin(7,8,4,8))
  save_plot(fig,"Figure 8 SHAP v15",179,124)
}
