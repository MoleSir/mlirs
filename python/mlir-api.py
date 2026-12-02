from mlir.ir import Context, Location, Module, InsertionPoint, F32Type
from mlir.dialects import func, arith

Module.create
Module.body

with Context(), Location.unknown():
    module = Module.create()
    f32 = F32Type.get()

    with InsertionPoint(module.body):
        @func.FuncOp.from_py_func(f32, f32)
        def add(a, b):
            return arith.addf(a, b)
        
        arith.addf()
        arith.AddFOp()

    print(module)

arith.constant()