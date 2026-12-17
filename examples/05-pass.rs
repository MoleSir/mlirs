use mlirs::dialects::arith::{AddFOp, MulFOp};
use mlirs::dialects::{arith, func};
use mlirs::ir::{Context, F32Type, Module, Op, Operation, ValueOwner};
use mlirs::pass::PassManager;
use mlirs::rewrite::{PatternResult, ReplacePatternRewriter};
use mlirs::{MlirResult, Ref, insertion_point};

fn main() -> anyhow::Result<()> {
    module1()?;
    Ok(())
}

fn module1() -> anyhow::Result<()> {
    let mut context = Context::new();
    let f32 = F32Type::get(&mut context);
    let module = Module::create(&mut context);

    {
        insertion_point!(context, module.body.clone());
        mlirs::func_op!(
            context,
            fn calculate(a: f32, b: f32) -> MlirResult<()> {
                let zero = arith::constant(&mut context, &f32, 0.0)?;
                let one = arith::constant(&mut context, &f32, 1.0)?;
                let x = arith::addf(&mut context, &a, &b)?;
                let y = arith::addf(&mut context, &x, &zero)?;
                let z = arith::mulf(&mut context, &y, &one)?;

                func::return_(&mut context, [&z])?;
                Ok(())
            }
        )?;
    }

    println!("Before: \n{}", module);

    let mut pm = PassManager::new();

    fn fold_add_zero(operation: Ref<Operation>, rewriter: &mut ReplacePatternRewriter<'_>) -> MlirResult<PatternResult> {
        let add_op = match AddFOp::from_operation(operation.clone()) {
            Ok(op) => op,
            Err(_) => return Ok(PatternResult::NoMatch),
        };

        let (lhs, rhs) = (add_op.lhs(), add_op.rhs());
        let rhs_op = match rhs.read().owner.clone() {
            ValueOwner::BlockArgument(_) => return Ok(PatternResult::NoMatch),
            ValueOwner::OperationResult(rhs_op) => rhs_op,
        };

        if let Ok(v) = rhs_op.read().get_attr_float("value")
            && v == 0.0
        {
            rewriter.replace_op(operation, vec![lhs])?;
            Ok(PatternResult::NoMatch)
        } else {
            Ok(PatternResult::Changed)
        }
    }

    fn fold_mul_one(operation: Ref<Operation>, rewriter: &mut ReplacePatternRewriter<'_>) -> MlirResult<PatternResult> {
        let add_op = match MulFOp::from_operation(operation.clone()) {
            Ok(op) => op,
            Err(_) => return Ok(PatternResult::NoMatch),
        };

        let (lhs, rhs) = (add_op.lhs(), add_op.rhs());
        let rhs_op = match rhs.read().owner.clone() {
            ValueOwner::BlockArgument(_) => return Ok(PatternResult::NoMatch),
            ValueOwner::OperationResult(rhs_op) => rhs_op,
        };

        if let Ok(v) = rhs_op.read().get_attr_float("value")
            && v == 1.0
        {
            rewriter.replace_op(operation, vec![lhs])?;
            Ok(PatternResult::NoMatch)
        } else {
            Ok(PatternResult::Changed)
        }
    }

    pm.add_replace_fn(fold_add_zero, 12);
    pm.add_replace_fn(fold_mul_one, 12);
    pm.run(&mut context, module.operation.clone())?;

    println!("After: \n{}", module);

    Ok(())
}
