suppressPackageStartupMessages(library(WGCNA))
args <- commandArgs(trailingOnly=TRUE)
root <- args[1]
files <- list.files(root,pattern="[.]tsv$",full.names=TRUE)
stopifnot(length(files)>0)
writeLines(c(R.version.string,as.character(packageVersion("WGCNA"))),file.path(root,"R.txt"))
for(i in seq_along(files)) {
 f <- files[[i]]
 x <- t(as.matrix(read.table(f, header=FALSE, sep="\t")))
 colnames(x) <- paste0("g",seq_len(ncol(x)))
 variants <- c("signed","unsigned","bicor")
 if (grepl("^forward_300_",basename(f))) {
  variants <- c(variants,"signed_min5","unsigned_min5","signed_p6","unsigned_p12")
 }
 out <- list()
 for (v in variants) {
    set.seed(42)
    nt <- if (startsWith(v,"unsigned")) "unsigned" else "signed"
    pw <- if (v=="signed_p6") 6 else if (v=="unsigned_p12") 12 else if (nt=="signed") 12 else 6
    fit <- blockwiseModules(x, networkType=nt, TOMType=nt, power=pw,
        corType=if (v=="bicor") "bicor" else "pearson",
        minModuleSize=if (endsWith(v,"_min5")) 5 else 10, deepSplit=2, mergeCutHeight=0.15,
        numericLabels=TRUE, randomSeed=42, nThreads=1, verbose=0)
    out[[v]] <- fit$colors
 }
 write.csv(as.data.frame(out),sub("[.]tsv$", ".csv", f),row.names=FALSE)
 if (i %% 5==0 || i==length(files)) message(i,"/",length(files)," source panels fitted")
}
