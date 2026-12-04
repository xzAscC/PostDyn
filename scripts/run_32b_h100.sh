#!/usr/bin/env bash
# The 32B pipeline on the REMOTE H100 box: see run_h100.sh.
exec bash "$(dirname "$0")/run_h100.sh" 32b
