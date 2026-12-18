#!/bin/bash
# Runs $1 in its own process group and stops that group if available memory falls below ${MIN_MB:-2000} MB.
setsid bash "$1" & P=$!; low=99999
while kill -0 $P 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ $a -lt $low ] && low=$a && echo "lowest available MB $low"
 [ $a -lt ${MIN_MB:-2000} ] && { echo "MEMORY LOW: stopping"; kill -TERM -- -$P; exit 1; }; sleep 3; done; wait $P; echo "exit $?"
