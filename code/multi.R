suppressPackageStartupMessages(library(WGCNA))
folder <- commandArgs(trailingOnly=TRUE)[1]
original <- list.files(folder,pattern="^forward_.*[.]tsv$",full.names=TRUE)
for (f in original){
 name <- sub("[.]tsv$","",f)
 x <- t(as.matrix(read.table(paste0(name,".layers"),header=FALSE,sep="\t")))
 colnames(x)<- paste0("g",seq_len(ncol(x)))
 n <- scan(paste0(name,".sizes"),quiet=TRUE)
 stopifnot(length(n)==11, sum(n)==nrow(x))
 ids <- rep(seq_along(n),n)
 sets <- lapply(seq_along(n),function(j) list(data=x[ids==j,,drop=FALSE]))
 names(sets)<-paste0("S",seq_along(n))
 result <- list()
 for(nt in c("signed","unsigned")){
   set.seed(42)
   model <- blockwiseConsensusModules(sets,networkType=nt,TOMType=nt,power=if(nt=="signed")12 else 6,
     networkCalibration="none",consensusQuantile=0.25,useMean=FALSE,useDiskCache=FALSE,
     minModuleSize=10,deepSplit=2,mergeCutHeight=.15,numericLabels=TRUE,randomSeed=42,nThreads=1,verbose=0)
   result[[paste0("consensus_",nt)]] <- model$colors
 }
 for(kind in c("pooled","equal")){
   weights <- if(kind=="pooled") c(.5,rep(.05,10)) else rep(1/11,11)
   z <- do.call(rbind,lapply(seq_along(n),function(j){
     a <- scale(sets[[j]]$data,center=TRUE,scale=FALSE)
     sweep(a,2,sqrt(colSums(a^2)),"/") * sqrt(weights[j])
   }))
   for (v in c("signed","unsigned","bicor")){
      nt <- if(v=="unsigned") "unsigned" else "signed"
      set.seed(42)
      fit <- blockwiseModules(z, networkType=nt,TOMType=nt,power=if(nt=="signed")12 else 6,
        corType=if(v=="bicor")"bicor" else "pearson",minModuleSize=10,deepSplit=2,mergeCutHeight=.15,
        numericLabels=TRUE,randomSeed=42,nThreads=1,verbose=0)
      result[[paste(kind,v,sep="_")]]<-fit$colors
   }
 }
 write.csv(as.data.frame(result),paste0(name,".multi.csv"),row.names=FALSE)
 message(basename(f)," multi done")
}
