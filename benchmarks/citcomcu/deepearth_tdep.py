import sys, time, petsc4py; petsc4py.init(sys.argv)
import os
import numpy as np
from deepearth.benchmarks.freeslip_box import structured_mesh
from deepearth.stokes import StokesProblem
E=np.log(1e4); A=0.1; Ra=1e4
def solve(n):
    m=structured_mesh(n); x,z=m.x[:,0],m.x[:,1]; tol=1e-12
    st=StokesProblem(m)
    st.set_velocity_component_bc(np.nonzero((x<tol)|(x>1-tol))[0],0,0.0)
    st.set_velocity_component_bc(np.nonzero((z<tol)|(z>1-tol))[0],1,0.0)
    st.set_pressure_bc(0,0.0)
    X,Z=m.xq[...,0],m.xq[...,1]
    T=np.maximum(0, 1-Z+A*np.sin(np.pi*Z)*np.cos(np.pi*X))
    f=np.stack([np.zeros_like(X), Ra*T],-1)   # full T: linear part only changes pressure
    t=time.perf_counter(); u,p=st.solve(np.exp(E*(1-T)), f); ts=time.perf_counter()-t
    return m,u,ts,st.ndof
mode=sys.argv[1]
if mode=='ref':
    m,u,ts,nd=solve(int(sys.argv[2])); np.savez('' + os.environ.get('DEEPEARTH_REF', 'ref_tdep.npz') + '', x=m.x, cells=m.cells, nv=m.nv, u=u)
    print('ref', nd, ts)
else:
    d=np.load('' + os.environ.get('DEEPEARTH_REF', 'ref_tdep.npz') + '')
    from deepearth.fem import P2Mesh
    solve(4)  # warm up MUMPS
    for n in [int(a) for a in sys.argv[2].split(',')]:
        m,u,ts,nd=solve(n)
        # error at our own nodes vs reference
        ref=P2Mesh(d['x'][:int(d['nv'])], d['cells'][:,:3])
        ur=ref.evaluate(d['u'], m.x)
        err=np.sqrt(np.sum((u-ur)**2)/np.sum(ur**2))
        print(f'deepearth n={n} ndof={nd} solve={ts:.4f}s err={err:.3e}', flush=True)
