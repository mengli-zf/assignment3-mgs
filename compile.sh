#!/bin/bash
set -e

gcc -O2 -std=c11 mgs_blas.c -o mgs -framework Accelerate -Wno-deprecated-declarations

