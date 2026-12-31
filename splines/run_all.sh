#!/bin/sh
# Recomputes the results of the older programs (splines on uniform grids, certified constants) from the data in ../data and ../model.
# Run from this folder.  The simulations of the flow and the computation of the quotient maps are not repeated
# (see README.md).  About half an hour on two cores; the longest steps are exact_resp.py and order_log.py.
set -e
gcc -O3 -march=native -o order_log_c order_log.c -lm
python3 endpoint.py
python3 orbit_speed.py
python3 constants.py
python3 constants_sep.py
python3 check_constants.py 65536            # second computation, in ball arithmetic: the entries of Table D.1
python3 table_constants.py ../paper/tab_const.tex
python3 certify_theta.py
python3 h4norm.py
python3 endpoint_derivs.py
python3 exact_resp.py
python3 resp3.py 2048 4096 8192
python3 resp2.py
python3 taylor_rem.py 16384
python3 cusps.py 8192 16384 32768
python3 local_structure.py 16384
python3 order_log.py
python3 stepsize.py 8192
python3 stepsize_refine.py 8192
python3 stepsize_refine.py 16384
python3 gap.py 1024 2048 4096
python3 corr3.py 4096
python3 rho3.py 4096
python3 rho_exact.py 4096 8192 16384
python3 rho_velocity.py 8192
python3 extras.py
python3 alpha_exp.py
python3 simstats.py
python3 compare_adapted.py
