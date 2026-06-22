#! /bin/sh

# For 16+16 system
/lustre_archive/apps/correlator/mpi/bin/mpirun --mca opal_warn_on_missing_libcuda 0 -mca rmaps_dist_device mlx5_0 --mca btl_openib_if_include mlx5_0:1 -mca oob_tcp_if_include ib0 --mca btl_openib_allow_ib true --mca btl openib,self -np 16 -rankfile beam_host_twostage_16nodes.list taskset -c 36 ./Ares 720000
