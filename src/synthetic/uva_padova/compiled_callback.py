"""Compile the installed simglucose derivative without changing its adaptive solver."""
import ast
import inspect
import textwrap
import hashlib
from functools import lru_cache
import numpy as np


def install():
    from numba import njit
    from simglucose.patient.t1dpatient import T1DPatient
    if getattr(T1DPatient,'_compiled_intermediate',False):return
    original=T1DPatient.model
    source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source);fn=tree.body[0]
    names=sorted({n.attr for n in ast.walk(fn) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='params'})
    class Convert(ast.NodeTransformer):
        def visit_Attribute(self,node):
            if isinstance(node.value,ast.Name) and node.value.id=='params':return ast.Subscript(ast.Name('p',ast.Load()),ast.Constant(names.index(node.attr)),ast.Load())
            if isinstance(node.value,ast.Name) and node.value.id=='action':return ast.Name('cho' if node.attr=='CHO' else 'ins',ast.Load())
            return self.generic_visit(node)
    fn.decorator_list=[];fn.name='compiled'
    fn.args.args=[ast.arg(arg=x) for x in ('t','x','cho','ins','p','last_Qsto','last_foodtaken')]
    # The final logging-only branch does not contribute to the derivative.
    fn.body=[n for n in fn.body if not (isinstance(n,ast.If) and any(isinstance(v,ast.Name) and v.id=='logger' for v in ast.walk(n)))]
    tree=ast.fix_missing_locations(Convert().visit(tree));namespace={'np':np};exec(compile(tree,'<installed-simglucose-derivative>','exec'),namespace)
    compiled=njit(namespace['compiled']);indices={}
    def adapter(t,x,action,params,last_Qsto,last_foodtaken):
        key=tuple(params.index)
        if key not in indices:indices[key]=np.array([params.index.get_loc(n) for n in names])
        values=np.asarray(params.to_numpy(copy=False)[indices[key]],dtype=float)
        return compiled(t,x,action.CHO,action.insulin,values,last_Qsto,last_foodtaken)
    T1DPatient.model=staticmethod(adapter);T1DPatient._compiled_intermediate=True
    T1DPatient._original_intermediate_model=original
    T1DPatient._intermediate_source_sha256=hashlib.sha256(source.encode()).hexdigest()
    T1DPatient._intermediate_kernel=compiled
    T1DPatient._intermediate_names=names


@lru_cache(None)
def install_fixed_step(dt=.25):
    """Optional RK4 adapter; only use after adaptive/half-step trajectory checks."""
    install()
    from numba import njit
    from simglucose.patient.t1dpatient import T1DPatient
    kernel=T1DPatient._intermediate_kernel
    @njit
    def advance(y,t,target,cho,ins,p,q,food):
        x=y.copy();count=int(round((target-t)/dt))
        for i in range(count):
            a=kernel(t,x,cho,ins,p,q,food);b=kernel(t+dt/2,x+dt/2*a,cho,ins,p,q,food)
            c=kernel(t+dt/2,x+dt/2*b,cho,ins,p,q,food);d=kernel(t+dt,x+dt*c,cho,ins,p,q,food)
            x+=dt*(a+2*b+2*c+d)/6;t+=dt
        return x
    class Stepper:
        def __init__(self,solver):self.y=solver.y.copy();self.t=solver.t;self.args=None;self.indices=None
        def set_f_params(self,*args):self.args=args;return self
        def successful(self):return bool(np.all(np.isfinite(self.y)))
        def integrate(self,target):
            action,p,q,food=self.args
            if self.indices is None:self.indices=np.array([p.index.get_loc(n) for n in T1DPatient._intermediate_names])
            self.y=advance(self.y,self.t,target,action.CHO,action.insulin,np.asarray(p.to_numpy(copy=False)[self.indices],dtype=float),q,food);self.t=target;return self.y
    return Stepper
