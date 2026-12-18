
### Isoviscous

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth P2 | n=8 | 0.0053 | 1.04e-03 |
| deepearth | deepearth P2 | n=16 | 0.0173 | 1.22e-04 |
| deepearth | deepearth P2 | n=32 | 0.0957 | 1.50e-05 |
| deepearth | deepearth P2 | n=64 | 0.668 | 1.87e-06 |
| deepearth | deepearth P2 | n=128 | 1.66 | 2.33e-07 |
| deepearth | deepearth P2 | n=256 | 6.55 | 2.91e-08 |
| deepearth | deepearth Q2 | n=8 | 0.0057 | 4.14e-04 |
| deepearth | deepearth Q2 | n=16 | 0.0201 | 5.16e-05 |
| deepearth | deepearth Q2 | n=32 | 0.124 | 6.44e-06 |
| deepearth | deepearth Q2 | n=64 | 0.698 | 8.05e-07 |
| deepearth | deepearth Q2 | n=128 | 1.86 | 1.01e-07 |
| deepearth | deepearth Q2 | n=256 | 7.27 | 1.26e-08 |
| ASPECT | ASPECT | r=3 | 0.0118 | 4.94e-04 |
| ASPECT | ASPECT | r=4 | 0.0235 | 6.16e-05 |
| ASPECT | ASPECT | r=5 | 0.0879 | 7.70e-06 |
| ASPECT | ASPECT | r=6 | 0.419 | 9.62e-07 |
| ASPECT | ASPECT | r=7 | 2.38 | 1.20e-07 |
| ASPECT | ASPECT | r=8 | 11.7 | 1.52e-08 |
| CitcomCU | CitcomCU | L=4 | 0.109 | 1.14e-02 |
| CitcomCU | CitcomCU | L=5 | 0.836 | 2.88e-03 |
| CitcomCU | CitcomCU | L=6 | 5.42 | 7.36e-04 |
| CitcomCU | CitcomCU | L=7 | 44.9 | 1.81e-04 |

Time to reach a given error (Isoviscous, 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth P2 | 0.0053 | 0.00541 | 0.0204 | 0.14 | 0.878 | 2.9 |
| deepearth Q2 | 0.0057 | 0.0057 | 0.0135 | 0.0844 | 0.583 | 1.87 |
| ASPECT | 0.0118 | 0.0118 | 0.02 | 0.0744 | 0.407 | 2.74 |
| CitcomCU | 0.133 | 3.56 | - | - | - | - |
| CitcomCU per y-layer | 0.0155 | 0.13 | - | - | - | - |

### T-dependent (1e4)

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth P2 | n=8 | 0.0043 | 2.03e-02 |
| deepearth | deepearth P2 | n=16 | 0.0173 | 3.00e-03 |
| deepearth | deepearth P2 | n=32 | 0.0964 | 3.89e-04 |
| deepearth | deepearth P2 | n=64 | 0.711 | 4.91e-05 |
| deepearth | deepearth P2 | n=128 | 1.96 | 6.13e-06 |
| deepearth | deepearth P2 | n=256 | 8.2 | 7.86e-07 |
| deepearth | deepearth Q2 | n=8 | 0.0052 | 1.49e-02 |
| deepearth | deepearth Q2 | n=16 | 0.0185 | 2.43e-03 |
| deepearth | deepearth Q2 | n=32 | 0.0929 | 3.24e-04 |
| deepearth | deepearth Q2 | n=64 | 0.675 | 4.12e-05 |
| deepearth | deepearth Q2 | n=128 | 2.07 | 5.28e-06 |
| deepearth | deepearth Q2 | n=256 | 7.75 | 1.45e-06 |
| deepearth | deepearth P2 | n=128 | 2.23 | 6.11e-06 |
| deepearth | deepearth P2 | n=256 | 9.26 | 7.36e-07 |
| deepearth | deepearth Q2 | n=128 | 2.15 | 5.15e-06 |
| deepearth | deepearth Q2 | n=256 | 9.41 | 5.50e-07 |
| ASPECT | ASPECT | r=3 | 0.0118 | 1.89e-02 |
| ASPECT | ASPECT | r=4 | 0.0272 | 2.95e-03 |
| ASPECT | ASPECT | r=5 | 0.106 | 3.89e-04 |
| ASPECT | ASPECT | r=6 | 0.672 | 4.93e-05 |
| ASPECT | ASPECT | r=7 | 3.42 | 6.22e-06 |
| ASPECT | ASPECT | r=8 | 15.6 | 7.42e-07 |
| CitcomCU | CitcomCU | L=4 | 0.193 | 4.05e-02 |
| CitcomCU | CitcomCU | L=5 | 1.34 | 1.06e-02 |
| CitcomCU | CitcomCU | L=6 | 10.5 | 2.68e-03 |
| CitcomCU | CitcomCU | L=7 | 78.6 | 7.37e-04 |

Time to reach a given error (T-dependent (1e4), 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth P2 | 0.00719 | 0.0436 | 0.358 | 1.54 | 7.04 | - |
| deepearth Q2 | 0.00687 | 0.0377 | 0.288 | 1.46 | 8.35 | - |
| ASPECT | 0.0157 | 0.0561 | 0.357 | 2.35 | 12.6 | - |
| CitcomCU | 1.47 | 48.8 | - | - | - | - |
| CitcomCU per y-layer | 0.0892 | 0.899 | - | - | - | - |

### Power law (n=3)

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth newton rtol=1e-08 | n=8 | 0.0383 | 4.75e-03 |
| deepearth | deepearth newton rtol=1e-08 | n=16 | 0.166 | 9.63e-04 |
| deepearth | deepearth newton rtol=1e-08 | n=32 | 0.958 | 1.77e-04 |
| deepearth | deepearth newton rtol=1e-08 | n=64 | 6.72 | 2.72e-05 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=8 | 0.0919 | 4.75e-03 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=16 | 0.423 | 9.63e-04 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=32 | 2.2 | 1.77e-04 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=64 | 13.7 | 2.72e-05 |
| deepearth | deepearth newton rtol=1e-05 | n=16 | 0.146 | 9.54e-04 |
| deepearth | deepearth newton rtol=1e-05 | n=32 | 0.86 | 1.77e-04 |
| deepearth | deepearth newton rtol=1e-05 | n=64 | 4.8 | 2.72e-05 |
| ASPECT | ASPECT nltol=1e-3 | r=3 | 0.124 | 4.81e-03 |
| ASPECT | ASPECT nltol=1e-3 | r=4 | 0.491 | 1.83e-03 |
| ASPECT | ASPECT nltol=1e-3 | r=5 | 2.61 | 2.30e-03 |
| ASPECT | ASPECT nltol=1e-3 | r=6 | 10.4 | 2.39e-03 |
| ASPECT | ASPECT nltol=1e-4 | r=3 | 0.118 | 6.16e-03 |
| ASPECT | ASPECT nltol=1e-4 | r=4 | 0.669 | 9.64e-04 |
| ASPECT | ASPECT nltol=1e-4 | r=5 | 2.7 | 1.69e-04 |
| ASPECT | ASPECT nltol=1e-4 | r=6 | 13.8 | 1.86e-04 |
| ASPECT | ASPECT nltol=1e-5 | r=3 | 0.157 | 6.37e-03 |
| ASPECT | ASPECT nltol=1e-5 | r=4 | 0.962 | 1.07e-03 |
| ASPECT | ASPECT nltol=1e-5 | r=5 | 3.38 | 1.69e-04 |
| ASPECT | ASPECT nltol=1e-5 | r=6 | 14.4 | 2.55e-05 |
| CitcomCU | CitcomCU | L=4 | 0.77 | 4.93e-02 |
| CitcomCU | CitcomCU | L=5 | 5.46 | 1.38e-02 |
| CitcomCU | CitcomCU | L=6 | 43.7 | 4.64e-03 |
| CitcomCU | CitcomCU | L=7 | 347 | 2.32e-03 |

Time to reach a given error (Power law (n=3), 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth newton rtol=1e-08 | 0.0383 | 0.161 | 1.73 | - | - | - |
| deepearth picard-newton rtol=1e-08 | 0.0919 | 0.408 | 3.84 | - | - | - |
| deepearth newton rtol=1e-05 | 0.146 | 0.146 | 1.45 | - | - | - |
| ASPECT nltol=1e-3 | 0.124 | - | - | - | - | - |
| ASPECT nltol=1e-4 | 0.118 | 0.646 | - | - | - | - |
| ASPECT nltol=1e-5 | 0.157 | 1.01 | 5.06 | - | - | - |
| CitcomCU | 10.1 | - | - | - | - | - |
| CitcomCU per y-layer | 0.515 | - | - | - | - | - |

### SolCx (1e6 jump)

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth P2 | n=8 | 0.0043 | 1.24e-02 |
| deepearth | deepearth P2 | n=16 | 0.017 | 1.50e-03 |
| deepearth | deepearth P2 | n=32 | 0.0918 | 1.86e-04 |
| deepearth | deepearth P2 | n=64 | 0.605 | 2.32e-05 |
| deepearth | deepearth P2 | n=128 | 1.86 | 2.89e-06 |
| deepearth | deepearth P2 | n=256 | 8.11 | 3.66e-07 |
| deepearth | deepearth Q2 | n=8 | 0.0054 | 8.98e-03 |
| deepearth | deepearth Q2 | n=16 | 0.0228 | 1.11e-03 |
| deepearth | deepearth Q2 | n=32 | 0.115 | 1.38e-04 |
| deepearth | deepearth Q2 | n=64 | 0.7 | 1.73e-05 |
| deepearth | deepearth Q2 | n=128 | 2.12 | 2.16e-06 |
| deepearth | deepearth Q2 | n=256 | 8.09 | 2.94e-07 |
| ASPECT | ASPECT | r=3 | 0.00583 | 1.06e-02 |
| ASPECT | ASPECT | r=4 | 0.027 | 1.32e-03 |
| ASPECT | ASPECT | r=5 | 0.108 | 1.65e-04 |
| ASPECT | ASPECT | r=6 | 0.672 | 2.07e-05 |
| ASPECT | ASPECT | r=7 | 3.65 | 2.58e-06 |
| ASPECT | ASPECT | r=8 | 18.9 | 3.23e-07 |
| CitcomCU | CitcomCU | L=4 | 0.171 | 5.04e-02 |
| CitcomCU | CitcomCU | L=5 | 1.74 | 1.28e-02 |
| CitcomCU | CitcomCU | L=6 | 13.6 | 3.20e-03 |
| CitcomCU | CitcomCU | L=7 | 113 | 9.89e-04 |

Time to reach a given error (SolCx (1e6 jump), 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth P2 | 0.00494 | 0.0236 | 0.161 | 0.952 | 3.96 | - |
| deepearth Q2 | 0.0054 | 0.0247 | 0.153 | 0.937 | 3.56 | - |
| ASPECT | 0.00609 | 0.0326 | 0.168 | 1.21 | 7.73 | - |
| CitcomCU | 2.5 | 111 | - | - | - | - |
| CitcomCU per y-layer | 0.139 | 1.74 | - | - | - | - |
