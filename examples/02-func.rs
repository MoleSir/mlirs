use mlirs::dialects::arith::CmpFPredicate;
use mlirs::dialects::{arith, func, scf};
use mlirs::insertion_point;
use mlirs::ir::{Context, Module};

fn main() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    ctx.register_dialect(arith::ArithDialect);
    ctx.register_dialect(func::FuncDialect);
    ctx.register_dialect(scf::ScfDialect);

    let module = Module::create(&mut ctx);
    insertion_point!(ctx, module.body.clone());

    let f32_ty = ctx.type_f32();

    mlirs::func_op!(
        ctx,
        fn max(a: f32_ty, b: f32_ty) -> MlirResult<f32_ty> {
            let cond = arith::cmpf(&mut ctx, CmpFPredicate::OGT, a.clone(), b.clone())?;
            let if_op = scf::if_op(&mut ctx, cond, [f32_ty.clone()], true)?;

            {
                insertion_point!(ctx, if_op.then_block.clone());
                scf::yield_(&mut ctx, [a.clone()])?;
            }

            {
                insertion_point!(ctx, if_op.else_block.clone().expect("else block"));
                scf::yield_(&mut ctx, [b.clone()])?;
            }

            func::return_(&mut ctx, if_op.results())?;
            Ok(if_op.result(0).expect("if result"))
        }
    )?;

    println!("{}", module);
    Ok(())
}
