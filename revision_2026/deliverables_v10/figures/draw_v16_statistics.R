library(ggplot2)
library(patchwork)

args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1)
folder <- args[1]
inputs <- file.path(dirname(folder),"source_data")
short <- c("SSP1-2.6","SSP3-7.0","SSP5-8.5")
worlds <- c("baseline", paste0(rep(c("2060","2100"),each=3),rep(c("_ssp126","_ssp370","_ssp585"),2)))
period <- c("2041-2070","2071-2100")
ssp <- setNames(c("#176998","#BB6900","#A84982"),short)
theme_set(theme_minimal(base_size=9,base_family="Helvetica") +
  theme(panel.grid.minor=element_blank(),axis.text=element_text(colour="#26343B",size=8.4),
        plot.title=element_text(size=10,face="bold"),
        plot.margin=margin(4,8,3,6),legend.position="bottom",
        legend.text=element_text(size=8.4),legend.margin=margin(0,0,0,0)))

write_pdf <- function(plot,name,height) {
  ggsave(file.path(folder,name),plot,device=grDevices::pdf,width=179.324,height=height,
         units="mm",family="Helvetica",useDingbats=FALSE)
}

x <- subset(read.csv(file.path(inputs,"grid_climate.csv")), zone=="All" & world %in% worlds[-1])
stopifnot(nrow(x)==6, !anyDuplicated(x$world))
j <- match(x$world,worlds[-1])
x$window <- factor(rep(period,each=3)[j],levels=period)
x$path <- factor(rep(short,2)[j],levels=short)
climate <- function(metric, title, axis) {
  ggplot(x,aes(window,.data[[metric]],group=path,colour=path,shape=path)) +
    geom_hline(yintercept=0,colour="#A1AEB4",linewidth=.38) +
    geom_line(linewidth=.76) + geom_point(size=2.45) +
    scale_colour_manual(values=ssp,name=NULL) +
    scale_shape_manual(values=setNames(c(16,18,17),short),name=NULL) +
    labs(x=NULL,y=axis,title=title) +
    theme(panel.grid.major.x=element_blank())
}
clim <- climate("delta_temp_c","c  Regional temperature",
                expression("Change from baseline (" * degree * C * ")")) +
  climate("delta_precip_pct","d  Regional precipitation","Change from baseline (%)") +
  plot_layout(guides="collect")
clim <- clim & theme(legend.position="bottom")
grDevices::pdf(file.path(folder,"v16_figure3_statistics.pdf"),width=179.324/25.4,
               height=62/25.4,useDingbats=FALSE)
grid::grid.newpage()
grid::grid.draw(patchworkGrob(clim))
grid::grid.force()
vp <- grid::grid.ls(viewports=TRUE,grobs=FALSE,print=FALSE)$name
rects <- lapply(1:2,function(i) {
  found <- unique(grep(sprintf("^panel-%d\\.",i),vp,value=TRUE))
  stopifnot(length(found)==1)
  grid::seekViewport(found)
  l <- grid::deviceLoc(unit(0,"npc"),unit(0,"npc"),valueOnly=TRUE)
  u <- grid::deviceLoc(unit(1,"npc"),unit(1,"npc"),valueOnly=TRUE)
  grid::upViewport(0)
  list(id=c("c","d")[i],bbox_pt=72*c(l$x,l$y,u$x,u$y))
})
jsonlite::write_json(list(schema_version=1L,backend="r-patchwork",
    figure=list(width_pt=179.324/25.4*72,height_pt=62/25.4*72),
    panels=rects,row_groups=list(c("c","d"))),
    file.path(folder,"Figure 3 statistics v16.alignment.json"),auto_unbox=TRUE,pretty=TRUE)
dev.off()

fire <- read.csv(file.path(inputs,"v16_fire_severity_input.csv"))
stopifnot(nrow(fire)==1380,all(is.finite(fire$dnbr)),all(fire$dnbr<=.66))
cohorts <- c("2003-2007","2013-2017")
levels <- c("At or below 0.10","Between 0.10 and 0.27","0.27 to 0.66")
fire$cohort <- factor(fire$cohort,levels=c("2003_2007","2013_2017"),labels=cohorts)
fire$class <- factor(ifelse(fire$dnbr<=.10,levels[1],ifelse(fire$dnbr<.27,levels[2],levels[3])),
                     levels=levels)
num <- as.data.frame(table(fire$cohort,fire$class))
names(num) <- c("cohort","class","n")
num$share <- 100*num$n/as.numeric(table(fire$cohort)[num$cohort])
num$label <- ifelse(num$share>=8,sprintf("%.1f%%",num$share),"")
num$y <- 3-as.integer(num$cohort)
shade <- setNames(c("#A5AFB7","#0072B2","#D97711"),levels)
num$ink <- ifelse(num$class==levels[2],"white","#18252D")
num$centre <- ave(num$share,num$cohort,FUN=function(x) cumsum(x)-x/2)
stat <- ggplot(num,aes(share,y,fill=class,group=class)) +
  geom_col(width=.52,orientation="y",position=position_stack(reverse=TRUE)) +
  geom_text(aes(x=centre,label=label,colour=ink),size=3.03) +
  scale_colour_identity() + scale_fill_manual(values=shade,guide="none") +
  scale_x_continuous(limits=c(0,100.01),breaks=seq(0,100,25),expand=c(0,0)) +
  scale_y_continuous(limits=c(.57,2.46),breaks=2:1,labels=cohorts,expand=c(0,0)) +
  labs(x="Share of records (%)",y=NULL,title="c  Burn-severity composition") +
  theme(panel.grid.major=element_blank(),plot.margin=margin(4,12,4,10))
write_pdf(stat,"v16_figure4_statistics.pdf",43)
write.csv(num[c("cohort","class","n","share")],file.path(inputs,"v16_fire_severity_panel.csv"),row.names=FALSE)

npp <- subset(read.csv(file.path(inputs,"v14_regional_npp.csv")),zone=="all")
stopifnot(nrow(npp)==7,!anyDuplicated(npp$world),all(npp$cells==1044231))
npp$y <- c(10,7,6,5,3,2,1)[match(npp$world,worlds)]
stage <- c("Pre-fire year","Mean of post-fire years 1-5")
series <- rbind(data.frame(value=npp$prefire_npp,y=npp$y,stage=stage[1]),
                data.frame(value=npp$mean_post_npp,y=npp$y,stage=stage[2]))
series$stage <- factor(series$stage,levels=stage)
chart <- ggplot(npp,aes(y=y)) +
  geom_segment(aes(x=mean_post_npp,xend=prefire_npp,yend=y),colour="#A6B8BF",linewidth=.68) +
  geom_point(data=series,aes(x=value,colour=stage,shape=stage),size=2.65) +
  geom_text(aes(x=mean_post_npp-.0018,label=sprintf("%.3f",mean_post_npp)),
            hjust=1,size=3.1,colour="#1A586C") +
  geom_text(aes(x=prefire_npp+.0018,label=sprintf("%.3f",prefire_npp)),
            hjust=0,size=3.1,colour="#3E4F59") +
  scale_y_continuous(breaks=10:1,labels=c("Historical","",period[1],short,period[2],short),
                     limits=c(.48,10.55),expand=c(0,0)) +
  scale_x_continuous(breaks=seq(1.30,1.38,.02),limits=c(1.288,1.386),expand=c(0,0)) +
  scale_colour_manual(values=setNames(c("#506671","#007B95"),stage),name=NULL) +
  scale_shape_manual(values=setNames(c(17,16),stage),name=NULL) +
  labs(title="d  Regional NPP across scenarios",y=NULL,
       x=expression("Area-weighted NPP (kg C " * m^{-2} * " " * yr^{-1} * ")")) +
  theme(panel.grid.major=element_blank(),plot.margin=margin(5,12,3,10))
write_pdf(chart,"v16_figure5_statistics.pdf",91)
