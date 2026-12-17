from mlir.ir import AffineMap, AffineAddExpr, Block, Context, Module, Location, InsertionPoint, F32Type, RankedTensorType
from mlir.dialects import func, arith, tensor, linalg
from mlir.rewrite import RewritePatternSet, PatternRewriter, ConversionPatternRewriter, apply_partial_conversion
from mlir.passmanager import PassManager
d = AffineAddExpr.get_dim

with Context(), Location.unknown():
    m = Module.create()
    f32 = F32Type.get()
    T = RankedTensorType.get([4, 3], f32)
    V = RankedTensorType.get([3], f32)

    with InsertionPoint(m.body):
        @func.FuncOp.from_py_func(T)
        def elementwise_add(A):
            ident = AffineMap.get_identity(2)
            selcol = AffineMap.get(2, 0, [d(1)])

            zero = arith.constant(f32, 0.0)
            C = linalg.fill(zero, outs=[tensor.empty([3], f32)])
                
            g = linalg.GenericOp(
                [V],
                inputs=[A],
                outputs=[C],
                indexing_maps=[ident, selcol],
                iterator_types=['reduction', 'parallel'],
            )
        
            blk = Block.create_at_start(g.regions[0], [f32, f32])
            with InsertionPoint(blk):
                out_old, x = blk.arguments[1], blk.arguments[0]
                linalg.yield_([arith.addf(out_old, x)])
            return g.result_tensors

    print(m)