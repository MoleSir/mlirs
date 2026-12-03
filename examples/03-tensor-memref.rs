use mlirs::ir::{Context, F32Type, IndexType, Module, TensorType};
use mlirs::insertion_point;
use mlirs::dialects::{arith, func, memref, tensor};

fn main() -> anyhow::Result<()> {
    module1()?;
    module2()?;
    Ok(())
}

fn module1() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    let module = Module::create(&mut ctx);
    let f32 = F32Type::get(&mut ctx);
    let idx = IndexType::get(&mut ctx);
    let tt = TensorType::get(&mut ctx, f32.clone(), [4,]);

    {
        insertion_point!(ctx, module.body.clone());
        mlirs::func_op!(ctx,
            fn tensor_demo(t: tt) -> MlirResult<f32> {
                let i0 = arith::constant(&mut ctx, idx.clone(), 0)?;
                let i1 = arith::constant(&mut ctx, idx.clone(), 1)?;
                let a = tensor::extract(&mut ctx, t.clone(), [i0])?;
                let b = tensor::extract(&mut ctx, t.clone(), [i1])?;
                let y = arith::addf(&mut ctx, a, b)?;
                func::return_(&mut ctx, [y.clone()])?;
                Ok(y)
            }
        )?;

        mlirs::func_op!(ctx,
            fn alloc_demo() -> MlirResult<f32> {
                let buf = memref::alloc(&mut ctx, [4], f32.clone())?;
                let i = arith::constant(&mut ctx, idx.clone(), 0)?;
                let v = arith::constant(&mut ctx, f32.clone(), 1.5)?;
                memref::store(&mut ctx, v, buf.clone(), [i.clone()])?;
                let v = memref::load(&mut ctx, buf.clone(), [i.clone()])?;
                memref::dealloc(&mut ctx, buf.clone())?;
                func::return_(&mut ctx, [v.clone()])?;
                Ok(v)
            }
        )?;
    }

    println!("{}", module);

    Ok(())
}

fn module2() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    let module = Module::create(&mut ctx);
    let f32 = F32Type::get(&mut ctx);
    let idx = IndexType::get(&mut ctx);
    let t4 = TensorType::get(&mut ctx, f32.clone(), [4,]);

    {
        insertion_point!(ctx, module.body.clone());
        
        mlirs::func_op!(ctx,
            fn sum4(t: t4) -> MlirResult<f32> {
                let mut acc = arith::constant(&mut ctx, f32.clone(), 0.0)?;
                for k in 0..4 {
                    let i = arith::constant(&mut ctx, idx.clone(), k)?;
                    let v = tensor::extract(&mut ctx, t.clone(), [i])?;
                    acc = arith::addf(&mut ctx, acc.clone(), v)?;
                }
                func::return_(&mut ctx, [acc.clone()])?;
                Ok(acc)
            }
        )?;
    }
    
    println!("{}", module);

    Ok(())
}