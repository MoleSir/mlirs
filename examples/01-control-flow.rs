use mlirs::dialects::arith::CmpFPredicate;
use mlirs::ir::{Context, F32Type, IntegerType, FunctionType, Module, Op};
use mlirs::insertion_point;
use mlirs::dialects::{arith, scf, func};

fn main() -> anyhow::Result<()> {
    module1()?;
    module2()?;

    Ok(())
}

fn module1() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    let module = Module::create(&mut ctx);
    let f32 = F32Type::create(&mut ctx);
    let ftype = FunctionType::create(&mut ctx, [f32.clone(), f32.clone()], [f32.clone()]);

    {
        insertion_point!(ctx, module.body.clone());

        let func = func::FuncOp::create(&mut ctx, ("max".to_string(), ftype), ())?;
        
        {
            insertion_point!(ctx, func.body.clone());
            let a = func.argument(0)?;
            let b = func.argument(1)?;
            let cond = arith::cmpf(&mut ctx, CmpFPredicate::OGT, a.clone(), b.clone())?;
            let ifop = scf::IfOp::create(&mut ctx, (cond.clone(), vec![f32.clone()], true), ())?;
            {
                insertion_point!(ctx, ifop.then_block.clone());
                let c = arith::addf(&mut ctx, a.clone(), b.clone())?;
                scf::YieldOp::create(&mut ctx, vec![c], ())?;
            }
    
            {
                insertion_point!(ctx, ifop.else_block.clone().unwrap());
                scf::YieldOp::create(&mut ctx, vec![a], ())?;
            }
            
            func::ReturnOp::create(&mut ctx, ifop.results(), ())?;
        }
    }

    println!("{}", module);
    
    Ok(())
}

fn module2() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    let module = Module::create(&mut ctx);
    let i32 = IntegerType::create(&mut ctx, IntegerType::I32);
    let ftype = FunctionType::create(&mut ctx, [i32.clone()], [i32.clone()]);

    {
        insertion_point!(ctx, module.body.clone());

        let func = func::FuncOp::create(&mut ctx, ("sum_n".to_string(), ftype), ())?;
        
        {
            insertion_point!(ctx, func.body.clone());
            let upper = func.argument(0)?;
            let lower = arith::constant(&mut ctx, i32.clone(), 0)?;
            let step = arith::constant(&mut ctx, i32.clone(), 1)?;
            let init = arith::constant(&mut ctx, i32.clone(), 0)?;
            
            let forop = scf::ForOp::create(&mut ctx, (lower, upper, step, vec![init]), ())?;

            {
                insertion_point!(ctx, forop.body.clone());
                let iv = forop.induction_variable.clone();
                let cur_sum = forop.inner_iter_args[0].clone();
                let next_sum = arith::addi(&mut ctx, cur_sum, iv)?;
                scf::YieldOp::create(&mut ctx, vec![next_sum], ())?;
            }
            
            func::ReturnOp::create(&mut ctx, forop.results(), ())?;
        }
    }

    println!("{}", module);
    
    Ok(())
}