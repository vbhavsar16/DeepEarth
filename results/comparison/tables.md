
### Isoviscous

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth P2 | n=8 | 0.0064 | 1.04e-03 |
| deepearth | deepearth P2 | n=16 | 0.0309 | 1.22e-04 |
| deepearth | deepearth P2 | n=32 | 0.182 | 1.50e-05 |
| deepearth | deepearth P2 | n=64 | 0.493 | 1.87e-06 |
| deepearth | deepearth P2 | n=128 | 1.65 | 2.33e-07 |
| deepearth | deepearth P2 | n=256 | 6.38 | 2.91e-08 |
| deepearth | deepearth Q2 | n=8 | 0.0074 | 4.14e-04 |
| deepearth | deepearth Q2 | n=16 | 0.0327 | 5.16e-05 |
| deepearth | deepearth Q2 | n=32 | 0.214 | 6.44e-06 |
| deepearth | deepearth Q2 | n=64 | 0.447 | 8.05e-07 |
| deepearth | deepearth Q2 | n=128 | 1.67 | 1.01e-07 |
| deepearth | deepearth Q2 | n=256 | 6.4 | 1.26e-08 |
| ASPECT | ASPECT | r=3 | 0.012 | 4.94e-04 |
| ASPECT | ASPECT | r=4 | 0.0522 | 6.16e-05 |
| ASPECT | ASPECT | r=5 | 0.204 | 7.70e-06 |
| ASPECT | ASPECT | r=6 | 0.886 | 9.62e-07 |
| ASPECT | ASPECT | r=7 | 4.29 | 1.20e-07 |
| ASPECT | ASPECT | r=8 | 18.9 | 1.52e-08 |
| CitcomCU | CitcomCU | L=4 | 0.238 | 1.14e-02 |
| CitcomCU | CitcomCU | L=5 | 1.54 | 2.88e-03 |
| CitcomCU | CitcomCU | L=6 | 11.4 | 7.36e-04 |
| CitcomCU | CitcomCU | L=7 | 78 | 1.81e-04 |

Time to reach a given error (Isoviscous, 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth P2 | 0.0064 | 0.00658 | 0.0366 | 0.221 | 0.708 | 2.86 |
| deepearth Q2 | 0.0074 | 0.0074 | 0.0204 | 0.144 | 0.414 | 1.67 |
| ASPECT | 0.012 | 0.012 | 0.0371 | 0.172 | 0.862 | 4.9 |
| CitcomCU | 0.285 | 7.25 | - | - | - | - |
| CitcomCU per y-layer | 0.0333 | 0.265 | - | - | - | - |

### T-dependent (1e4)

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth P2 | n=8 | 0.0065 | 2.03e-02 |
| deepearth | deepearth P2 | n=16 | 0.0295 | 3.00e-03 |
| deepearth | deepearth P2 | n=32 | 0.169 | 3.89e-04 |
| deepearth | deepearth P2 | n=64 | 0.578 | 4.91e-05 |
| deepearth | deepearth P2 | n=128 | 1.91 | 6.13e-06 |
| deepearth | deepearth P2 | n=256 | 7.77 | 7.86e-07 |
| deepearth | deepearth Q2 | n=8 | 0.0078 | 1.49e-02 |
| deepearth | deepearth Q2 | n=16 | 0.0318 | 2.43e-03 |
| deepearth | deepearth Q2 | n=32 | 0.196 | 3.24e-04 |
| deepearth | deepearth Q2 | n=64 | 0.526 | 4.13e-05 |
| deepearth | deepearth Q2 | n=128 | 1.85 | 5.28e-06 |
| deepearth | deepearth Q2 | n=256 | 7.27 | 1.45e-06 |
| ASPECT | ASPECT | r=3 | 0.0163 | 1.89e-02 |
| ASPECT | ASPECT | r=4 | 0.0597 | 2.95e-03 |
| ASPECT | ASPECT | r=5 | 0.234 | 3.89e-04 |
| ASPECT | ASPECT | r=6 | 1.08 | 4.93e-05 |
| ASPECT | ASPECT | r=7 | 5.38 | 6.22e-06 |
| ASPECT | ASPECT | r=8 | 24.4 | 7.42e-07 |
| CitcomCU | CitcomCU | L=4 | 0.393 | 4.05e-02 |
| CitcomCU | CitcomCU | L=5 | 2.79 | 1.06e-02 |
| CitcomCU | CitcomCU | L=6 | 19.6 | 2.68e-03 |
| CitcomCU | CitcomCU | L=7 | 140 | 7.37e-04 |

Time to reach a given error (T-dependent (1e4), 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth P2 | 0.0114 | 0.0755 | 0.379 | 1.44 | 6.59 | - |
| deepearth Q2 | 0.0106 | 0.071 | 0.344 | 1.25 | - | - |
| ASPECT | 0.0254 | 0.124 | 0.64 | 3.72 | 19.8 | - |
| CitcomCU | 3.03 | 87.9 | - | - | - | - |
| CitcomCU per y-layer | 0.184 | 1.62 | - | - | - | - |

### Power law (n=3)

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth newton rtol=1e-08 | n=8 | 0.0478 | 4.75e-03 |
| deepearth | deepearth newton rtol=1e-08 | n=16 | 0.234 | 9.63e-04 |
| deepearth | deepearth newton rtol=1e-08 | n=32 | 1.25 | 1.77e-04 |
| deepearth | deepearth newton rtol=1e-08 | n=64 | 9.65 | 2.72e-05 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=8 | 0.123 | 4.75e-03 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=16 | 0.623 | 9.63e-04 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=32 | 3.31 | 1.77e-04 |
| deepearth | deepearth picard-newton rtol=1e-08 | n=64 | 23 | 2.72e-05 |
| deepearth | deepearth newton rtol=1e-05 | n=16 | 0.206 | 9.54e-04 |
| deepearth | deepearth newton rtol=1e-05 | n=32 | 1.26 | 1.77e-04 |
| deepearth | deepearth newton rtol=1e-05 | n=64 | 8.48 | 2.72e-05 |
| ASPECT | ASPECT nltol=1e-3 | r=3 | 0.208 | 4.81e-03 |
| ASPECT | ASPECT nltol=1e-3 | r=4 | 1.02 | 1.83e-03 |
| ASPECT | ASPECT nltol=1e-3 | r=5 | 3.91 | 2.30e-03 |
| ASPECT | ASPECT nltol=1e-3 | r=6 | 17.8 | 2.39e-03 |
| ASPECT | ASPECT nltol=1e-4 | r=3 | 0.271 | 6.16e-03 |
| ASPECT | ASPECT nltol=1e-4 | r=4 | 1.38 | 9.64e-04 |
| ASPECT | ASPECT nltol=1e-4 | r=5 | 5.22 | 1.69e-04 |
| ASPECT | ASPECT nltol=1e-4 | r=6 | 23.7 | 1.86e-04 |
| ASPECT | ASPECT nltol=1e-5 | r=3 | 0.338 | 6.37e-03 |
| ASPECT | ASPECT nltol=1e-5 | r=4 | 1.62 | 1.07e-03 |
| ASPECT | ASPECT nltol=1e-5 | r=5 | 6.29 | 1.69e-04 |
| ASPECT | ASPECT nltol=1e-5 | r=6 | 28.3 | 2.55e-05 |
| CitcomCU | CitcomCU | L=4 | 1.52 | 4.93e-02 |
| CitcomCU | CitcomCU | L=5 | 11.1 | 1.38e-02 |
| CitcomCU | CitcomCU | L=6 | 84.6 | 4.64e-03 |
| CitcomCU | CitcomCU | L=7 | 641 | 2.32e-03 |

Time to reach a given error (Power law (n=3), 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth newton rtol=1e-08 | 0.0478 | 0.226 | 2.33 | - | - | - |
| deepearth picard-newton rtol=1e-08 | 0.123 | 0.6 | 5.97 | - | - | - |
| deepearth newton rtol=1e-05 | 0.206 | 0.206 | 2.25 | - | - | - |
| ASPECT nltol=1e-3 | 0.208 | - | - | - | - | - |
| ASPECT nltol=1e-4 | 0.271 | 1.34 | - | - | - | - |
| ASPECT nltol=1e-5 | 0.338 | 1.71 | 9.56 | - | - | - |
| CitcomCU | 20.3 | - | - | - | - | - |
| CitcomCU per y-layer | 1.03 | - | - | - | - | - |

### SolCx (1e6 jump)

| code | variant | resolution | time (s) | rel. L2 error |
|---|---|---|---:|---:|
| deepearth | deepearth P2 | n=8 | 0.0067 | 1.24e-02 |
| deepearth | deepearth P2 | n=16 | 0.0297 | 1.50e-03 |
| deepearth | deepearth P2 | n=32 | 0.181 | 1.86e-04 |
| deepearth | deepearth P2 | n=64 | 0.568 | 2.32e-05 |
| deepearth | deepearth P2 | n=128 | 1.87 | 2.89e-06 |
| deepearth | deepearth P2 | n=256 | 7.41 | 3.66e-07 |
| deepearth | deepearth Q2 | n=8 | 0.0074 | 8.98e-03 |
| deepearth | deepearth Q2 | n=16 | 0.0323 | 1.11e-03 |
| deepearth | deepearth Q2 | n=32 | 0.211 | 1.38e-04 |
| deepearth | deepearth Q2 | n=64 | 0.533 | 1.73e-05 |
| deepearth | deepearth Q2 | n=128 | 1.85 | 2.16e-06 |
| deepearth | deepearth Q2 | n=256 | 7.44 | 2.94e-07 |
| ASPECT | ASPECT | r=3 | 0.0128 | 1.06e-02 |
| ASPECT | ASPECT | r=4 | 0.0655 | 1.32e-03 |
| ASPECT | ASPECT | r=5 | 0.254 | 1.65e-04 |
| ASPECT | ASPECT | r=6 | 1.21 | 2.07e-05 |
| ASPECT | ASPECT | r=7 | 6.03 | 2.58e-06 |
| ASPECT | ASPECT | r=8 | 28.7 | 3.23e-07 |
| CitcomCU | CitcomCU | L=4 | 0.373 | 5.04e-02 |
| CitcomCU | CitcomCU | L=5 | 3.38 | 1.28e-02 |
| CitcomCU | CitcomCU | L=6 | 25.3 | 3.20e-03 |
| CitcomCU | CitcomCU | L=7 | 200 | 9.89e-04 |

Time to reach a given error (SolCx (1e6 jump), 1 core):

| variant | 1e-02 | 1e-03 | 1e-04 | 1e-05 | 1e-06 | 1e-07 |
|---|---:|---:|---:|---:|---:|---:|
| deepearth P2 | 0.00779 | 0.0423 | 0.254 | 0.919 | 3.79 | - |
| deepearth Q2 | 0.0074 | 0.0355 | 0.244 | 0.74 | 3.17 | - |
| ASPECT | 0.0134 | 0.0786 | 0.37 | 2.12 | 12.3 | - |
| CitcomCU | 4.82 | 197 | - | - | - | - |
| CitcomCU per y-layer | 0.267 | 3.09 | - | - | - | - |
