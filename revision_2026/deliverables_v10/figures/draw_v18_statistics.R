library(ggplot2)
library(patchwork)
library(ragg)

args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1)
folder <- args[1]
inputs <- file.path(dirname(folder),"source_data")
periods <- c("2041-2070","2071-2100")
paths <- c("SSP1-2.6","SSP3-7.0","SSP5-8.5")
future <- paste0(rep(c("2060","2100"),each=3),rep(c("_ssp126","_ssp370","_ssp585"),2))
worlds <- c("baseline",future)
rows <- setNames(c(9,7,6,5,3,2,1),worlds)
labels <- c("Historical",periods[1],paths,periods[2],paths)
axis_font <- element_text(family="Arial",colour="#24313A",size=8.4)
theme_set(theme_classic(base_size=9,base_family="Arial") +
  theme(axis.line=element_line(colour="#2B3940",linewidth=.42),
        axis.ticks=element_line(colour="#2B3940",linewidth=.42),
        axis.ticks.length=unit(1.35,"mm"),
        axis.text.x=axis_font,axis.text.y=axis_font,
        axis.title=element_text(size=8.5),
        plot.title=element_text(face="bold",size=9.7),
        legend.position="bottom",legend.text=element_text(size=8.25),
        plot.margin=margin(4,7,3,6)))
pdfFonts(Arial=pdfFonts("Helvetica")[[1]])

save_composite <- function(plot,stem,height) {
  width <- 179.324
  pdf(file.path(folder,paste0(stem,".pdf")),width=width/25.4,height=height/25.4,
      family="Arial",useDingbats=FALSE)
  grid::grid.newpage()
  grid::grid.draw(patchworkGrob(plot))
  grid::grid.force()
  vp <- grid::grid.ls(viewports=TRUE,grobs=FALSE,print=FALSE)$name
  rects <- lapply(1:2,function(i) {
    found <- unique(grep(sprintf("^panel-%d\\.",i),vp,value=TRUE))
    stopifnot(length(found)==1)
    grid::seekViewport(found)
    lower <- grid::deviceLoc(unit(0,"npc"),unit(0,"npc"),valueOnly=TRUE)
    upper <- grid::deviceLoc(unit(1,"npc"),unit(1,"npc"),valueOnly=TRUE)
    grid::upViewport(0)
    list(id=letters[i],bbox_pt=72*c(lower$x,lower$y,upper$x,upper$y))
  })
  jsonlite::write_json(list(schema_version=1L,backend="r-patchwork",
    figure=list(width_pt=width/25.4*72,height_pt=height/25.4*72),
    panels=rects,row_groups=list(c("a","b"))),
    file.path(folder,paste0(stem,".alignment.json")),auto_unbox=TRUE,pretty=TRUE)
  dev.off()
  tmp <- tempfile(fileext=".png")
  ggsave(tmp,plot,device=ragg::agg_png,width=width,height=height,units="mm",dpi=550)
  stopifnot(file.copy(tmp,file.path(folder,paste0(stem,".png")),overwrite=TRUE))
  unlink(tmp)
}

climate <- subset(read.csv(file.path(inputs,"grid_climate.csv")),zone=="All" & world %in% future)
stopifnot(nrow(climate)==6,!anyDuplicated(climate$world))
idx <- match(climate$world,future)
climate$window <- rep(1:2,each=3)[idx]
climate$path <- factor(rep(paths,2)[idx],levels=paths)
path_colours <- setNames(c("#176998","#A55418","#974A80"),paths)
path_shapes <- setNames(c(16,18,17),paths)
climate_panel <- function(metric,title,axis,limits) {
  data <- transform(climate,value=climate[[metric]])
  data$label_y <- data$value + ifelse(abs(data$value)<.04,.58,0)
  data$label <- sprintf("%.2f",data$value)
  ggplot(data,aes(window,value,group=path,colour=path,shape=path)) +
    geom_hline(yintercept=0,colour="#91A0A8",linewidth=.36) +
    geom_line(linewidth=.72) + geom_point(size=2.55) +
    geom_text(data=subset(data,window==1),aes(x=window-.067,y=label_y,label=label),
              hjust=1,colour="#24313A",family="Arial",size=2.97,show.legend=FALSE) +
    geom_text(data=subset(data,window==2),aes(x=window+.067,y=label_y,label=label),
              hjust=0,colour="#24313A",family="Arial",size=2.97,show.legend=FALSE) +
    scale_x_continuous(breaks=1:2,labels=periods,limits=c(.61,2.39),expand=c(0,0)) +
    scale_y_continuous(limits=limits,expand=c(0,0)) +
    scale_colour_manual(values=path_colours,name=NULL) +
    scale_shape_manual(values=path_shapes,name=NULL) +
    labs(title=title,x="Climate window",y=axis)
}
climate_figure <- climate_panel("delta_temp_c","a  Annual mean temperature",
                    expression("Change ("*degree*C*")"),c(-.18,4.85)) +
  climate_panel("delta_precip_pct","b  Annual precipitation","Change (%)",c(-.38,10.12)) +
  plot_layout(guides="collect")
save_composite(climate_figure & theme(legend.position="bottom"),"Figure 3 Climate statistics v18",77)

y_axis <- function(historical=FALSE,aligned=FALSE) {
  positions <- if (historical) 9:1 else 8:1
  scale_y_continuous(breaks=positions,labels=labels[10-positions],
                     limits=c(.44,if (historical || aligned) 9.55 else 8.49),expand=c(0,0))
}
npp <- read.csv(file.path(inputs,"v14_regional_npp.csv"))
stopifnot(nrow(npp)==28,!anyDuplicated(npp[c("world","zone")]),
          all(npp$cells[npp$zone=="all"]==1044231))
npp$y <- unname(rows[npp$world])
phase <- c("Pre-fire year","Post-fire years 1-5")
whole <- subset(npp,zone=="all")
paired <- rbind(data.frame(y=whole$y,value=whole$prefire_npp,phase=phase[1]),
                data.frame(y=whole$y,value=whole$mean_post_npp,phase=phase[2]))
paired$phase <- factor(paired$phase,levels=phase)
a <- ggplot(whole,aes(y=y)) +
  geom_segment(aes(x=mean_post_npp,xend=prefire_npp,yend=y),colour="#AABAC0",linewidth=.65) +
  geom_point(data=paired,aes(x=value,shape=phase,colour=phase),size=2.55) +
  geom_text(aes(x=mean_post_npp-.0025,label=sprintf("%.3f",mean_post_npp)),
            hjust=1,family="Arial",size=2.8,colour="#24313A") +
  geom_text(aes(x=prefire_npp+.0025,label=sprintf("%.3f",prefire_npp)),
            hjust=0,family="Arial",size=2.8,colour="#24313A") +
  scale_shape_manual(values=setNames(c(17,16),phase),name=NULL) +
  scale_colour_manual(values=setNames(c("#526771","#00758B"),phase),name=NULL) +
  scale_x_continuous(breaks=seq(1.30,1.38,.02),limits=c(1.280,1.392),expand=c(0,0)) +
  y_axis(historical=TRUE) +
  labs(title="a  Regional NPP",y=NULL,x=expression("NPP (kg C "*m^{-2}*" "*yr^{-1}*")")) +
  guides(colour=guide_legend(nrow=2,byrow=TRUE),shape=guide_legend(nrow=2,byrow=TRUE))
zones <- c("North","Central","South")
regional <- subset(npp,zone!="all" & world!="baseline")
regional$zone <- factor(regional$zone,levels=tolower(zones),labels=zones)
regional$row <- regional$y + c(.20,0,-.20)[as.integer(regional$zone)]
b <- ggplot(regional,aes(change_from_baseline_npp,row,shape=zone,colour=zone)) +
  geom_vline(xintercept=0,colour="#87969E",linewidth=.40) +
  geom_point(size=2.18) +
  scale_shape_manual(values=setNames(c(16,17,15),zones),name=NULL) +
  scale_colour_manual(values=setNames(c("#265E8B","#197A6B","#B1512D"),zones),name=NULL) +
  scale_x_continuous(breaks=seq(-.04,0,.01),limits=c(-.045,.003),expand=c(0,0)) +
  y_axis(aligned=TRUE) + labs(title="b  Post-fire NPP change by zone",y=NULL,
                             x=expression("Change (kg C "*m^{-2}*" "*yr^{-1}*")")) +
  guides(colour=guide_legend(nrow=2,byrow=TRUE),shape=guide_legend(nrow=2,byrow=TRUE))
save_composite(a+b,"Figure 5 NPP statistics v18",100)

pairs <- subset(read.csv(file.path(inputs,"rri_final_comparison.csv"),fileEncoding="UTF-8-BOM"),
                metric %in% c("burned dRRI","net effect"))
types <- c("EBF","DBF","MF")
type_colours <- setNames(c("#216861","#AB491F","#5368A9"),types)
type_shapes <- setNames(c(16,17,15),types)
sample_labels <- c("EBF  n = 660","DBF  n = 70","MF  n = 427")
pairs$type <- factor(pairs$type,levels=types)
stopifnot(nrow(pairs)==36,!anyDuplicated(pairs[c("type","metric","world")]),
          all(pairs$world %in% future),
          all(pairs$n_events==c(660,70,427)[as.integer(pairs$type)]),
          all(pairs$lo<=pairs$estimate),all(pairs$estimate<=pairs$hi))
pairs$y <- unname(rows[pairs$world])+c(-.20,0,.20)[as.integer(pairs$type)]
x_span <- c(min(-10,min(pairs$lo)-.2),max(10,max(pairs$hi)+.2))
forest_panel <- function(metric_name,title) {
  ggplot(subset(pairs,metric==metric_name),aes(estimate,y,colour=type)) +
    geom_vline(xintercept=0,linetype="dashed",linewidth=.41,colour="#61737B") +
    geom_linerange(aes(xmin=lo,xmax=hi),orientation="y",linewidth=.45) +
    geom_point(aes(shape=type),size=2.1) +
    scale_colour_manual(values=type_colours,labels=sample_labels,name=NULL) +
    scale_shape_manual(values=type_shapes,labels=sample_labels,name=NULL) +
    scale_x_continuous(breaks=seq(-10,10,5),limits=x_span,expand=expansion(mult=.018)) +
    y_axis() + labs(x="Change (percentage points)",y=NULL,title=title)
}
forest <- forest_panel("burned dRRI","a  Change at burned sites") +
  forest_panel("net effect","b  Change after control subtraction") + plot_layout(guides="collect")
save_composite(forest & theme(legend.position="bottom"),"Figure 7 Matched RRI v18",100)
