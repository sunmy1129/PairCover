#!/bin/bash
set -eu
w=$1
shift
for k in "$@";do
 folder="$w/$k"
 Rscript --vanilla code/wgcna.R "$folder" >"$folder/single.log" 2>&1
 Rscript --vanilla code/multi.R "$folder" >"$folder/multi.log" 2>&1
 echo "$k fitted"
done
