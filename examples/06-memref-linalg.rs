//! Buffer-semantics `linalg.generic`: `out[i, j] = a[i, j] + b[i, j]`.
//!
//! This is the shape the luma MLIR backend needs: memref arguments and a
//! memref destination, with no tensor result.

use mlirs::Ref;
use mlirs::dialects::linalg::IteratorType;
use mlirs::dialects::{arith, func, linalg, memref};
use mlirs::insertion_point;
use mlirs::ir::{AffineMap, Context, FunctionType, Module, Type, Value};

fn main() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    ctx.register_dialect(arith::ArithDialect);
    ctx.register_dialect(func::FuncDialect);
    ctx.register_dialect(linalg::LinalgDialect);
    ctx.register_dialect(memref::MemRefDialect);

    let module = Module::create(&mut ctx);
    let f32_ty = ctx.type_f32();
    let shape = [2usize, 3];
    let memref_ty = ctx.type_memref(f32_ty.clone(), shape);
    let ftype = FunctionType::get(&mut ctx, [memref_ty.clone(), memref_ty.clone()], Vec::<Ref<Type>>::new());

    let function = {
        insertion_point!(ctx, module.body.clone());
        func::func_op(&mut ctx, "luma_run_impl", ftype)?
    };

    {
        insertion_point!(ctx, function.body.clone());
        let a = function.argument(0)?;
        let b = function.argument(1)?;
        let out = memref::alloc(&mut ctx, shape, f32_ty.clone())?;

        let identity = AffineMap::identity(2);
        let generic = linalg::generic_buffer(
            &mut ctx,
            [a, b],
            [out.clone()],
            [identity.clone(), identity.clone(), identity],
            [IteratorType::Parallel, IteratorType::Parallel],
        )?;
        {
            insertion_point!(ctx, generic.body.clone());
            let arguments = generic.body.read().arguments.clone();
            let sum = arith::addf(&mut ctx, arguments[0].clone(), arguments[1].clone())?;
            linalg::yield_(&mut ctx, [sum])?;
        }

        memref::dealloc(&mut ctx, out)?;
        func::return_(&mut ctx, Vec::<Ref<Value>>::new())?;
    }

    // View materialization: out[i, j] = in[j, i].
    let in_ty = ctx.type_memref(f32_ty.clone(), [3usize, 2]);
    let out_ty = ctx.type_memref(f32_ty, [2usize, 3]);
    let transpose_ftype = FunctionType::get(&mut ctx, [in_ty, out_ty], Vec::<Ref<Type>>::new());
    let transpose = {
        insertion_point!(ctx, module.body.clone());
        func::func_op(&mut ctx, "transpose_copy", transpose_ftype)?
    };
    {
        insertion_point!(ctx, transpose.body.clone());
        let input = transpose.argument(0)?;
        let output = transpose.argument(1)?;
        let generic = linalg::generic_buffer(
            &mut ctx,
            [input],
            [output],
            [AffineMap::permutation(&[1, 0]), AffineMap::identity(2)],
            [IteratorType::Parallel, IteratorType::Parallel],
        )?;
        {
            insertion_point!(ctx, generic.body.clone());
            let arguments = generic.body.read().arguments.clone();
            linalg::yield_(&mut ctx, [arguments[0].clone()])?;
        }
        func::return_(&mut ctx, Vec::<Ref<Value>>::new())?;
    }

    println!("{}", module);
    Ok(())
}
