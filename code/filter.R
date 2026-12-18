suppressPackageStartupMessages(library(WGCNA))
folder <- commandArgs(trailingOnly=TRUE)[1]
files <- list.files(folder,pattern="^draw.*[.]tsv$",full.names=TRUE)
stopifnot(length(files)==120)
for(i in seq_along(files)) {
  f <- files[[i]]
  x <- t(as.matrix(read.table(f,header=FALSE,sep="\t")))
  colnames(x) <- paste0("g",seq_len(ncol(x)))
  set.seed(42)
  fit <- blockwiseModules(x,networkType="signed",TOMType="signed",power=12,
          corType="pearson", minModuleSize=10,deepSplit=2,mergeCutHeight=0.15,
          numericLabels=TRUE,randomSeed=42,nThreads=1,verbose=0)
  write.csv(data.frame(signed=fit$colors),sub("[.]tsv$", ".csv", f),row.names=FALSE)
  if(i%%20==0)message("signed WGCNA ",i)
}
