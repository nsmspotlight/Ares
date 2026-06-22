mpicc -std=c99 -mtune=nocona -O3 -ffast-math -msse2 -lm -I. -g -fopenmp -O4 -lgomp -I /lustre_archive/apps/correlator/cuda-9.1/include -o Ares Ares.c -D_XOPEN_SOURCE=700
