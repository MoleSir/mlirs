use mlirs::dialects::linalg::IteratorType;
use mlirs::dialects::{arith, func, tensor, linalg};
use mlirs::insertion_point;
use mlirs::ir::{AffineMap, Context, F32Type, Module, TensorType};

fn main() -> anyhow::Result<()> {
    module1()?;
    Ok(())
}

fn module1() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    let module = Module::create(&mut ctx);
    let f32 = F32Type::get(&mut ctx);
    let t4x3 = TensorType::get(&mut ctx, f32.clone(), [4, 3]);
    let t3x5 = TensorType::get(&mut ctx, f32.clone(), [3, 5]);

    {
        insertion_point!(ctx, module.body.clone());
        mlirs::func_op!(
            ctx,
            fn matmul_t(a: t4x3, b: t3x5) -> MlirResult<()> {
                let c = tensor::empty(&mut ctx, [4, 5], f32.clone())?;
                let d = linalg::matmul(&mut ctx, a, b, c)?;
                func::return_(&mut ctx, [&d])?;
                Ok(())
            }
        )?;
    }

    {
        insertion_point!(ctx, module.body.clone());
        mlirs::func_op!(
            ctx,
            fn elementwise_add(a: t4x3, b: t4x3) -> MlirResult<()> {
                let ident = AffineMap::identity(2);
                let c = tensor::empty(&mut ctx, [4, 3], f32.clone())?;
                let gop = linalg::generic(
                    &mut ctx, 
                    [t4x3.clone()], 
                    [a, b], 
                    [c], 
                    [ident.clone(), ident.clone(), ident.clone()], 
                    [IteratorType::Parallel, IteratorType::Parallel,]
                )?;
                {
                    insertion_point!(ctx, gop.body.clone());
                    let a = gop.body.read().arguments[0].clone();
                    let b = gop.body.read().arguments[1].clone();
                    let res = arith::addf(&mut ctx, a, b)?;
                    linalg::yield_(&mut ctx, [res])?;
                }
                let res = gop.result(0).unwrap();
                func::return_(&mut ctx, [&res])?;
                Ok(())
            }
        )?;
    }

    println!("{}", module);

    Ok(())
}

