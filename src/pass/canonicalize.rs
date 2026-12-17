use crate::{
    MlirResult, Ref,
    dialects::arith::{AddFOp, AddIOp, ConstantOp, MulFOp, MulIOp, SubFOp, SubIOp},
    ir::{Context, FloatAttr, IntegerAttr, Op, Operation, Value, ValueOwner},
    pass::{Pass, ReplacePass},
    rewrite::{PatternResult, ReplacePattern, ReplacePatternRewriter},
};

// ============================================================================ //
//             Identity patterns
// ============================================================================ //

fn constant_op(value: &Ref<Value>) -> Option<ConstantOp> {
    match value.read().owner.clone() {
        ValueOwner::OperationResult(operation) => ConstantOp::from_operation(operation).ok(),
        ValueOwner::BlockArgument(_) => None,
    }
}

fn is_float_constant(value: &Ref<Value>, expected: f64) -> bool {
    let Some(constant) = constant_op(value) else {
        return false;
    };
    let Ok(attr) = constant.operation.read().get_attr("value") else {
        return false;
    };
    attr.read().data_ref::<FloatAttr>().is_some_and(|value| value.value == expected)
}

fn is_integer_constant(value: &Ref<Value>, expected: i64) -> bool {
    let Some(constant) = constant_op(value) else {
        return false;
    };
    let Ok(attr) = constant.operation.read().get_attr("value") else {
        return false;
    };
    attr.read().data_ref::<IntegerAttr>().is_some_and(|value| value.value == expected)
}

struct AddFZero;

impl ReplacePattern for AddFZero {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let add = match AddFOp::from_operation(operation.clone()) {
            Ok(add) => add,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        let lhs = add.lhs();
        let rhs = add.rhs();

        if is_float_constant(&rhs, 0.0) {
            rewriter.replace_op(operation.clone(), vec![lhs])?;
            return Ok(PatternResult::Changed);
        }
        if is_float_constant(&lhs, 0.0) {
            rewriter.replace_op(operation.clone(), vec![rhs])?;
            return Ok(PatternResult::Changed);
        }

        Ok(PatternResult::NoMatch)
    }
}

struct AddIZero;

impl ReplacePattern for AddIZero {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let add = match AddIOp::from_operation(operation.clone()) {
            Ok(add) => add,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        let lhs = add.lhs();
        let rhs = add.rhs();

        if is_integer_constant(&rhs, 0) {
            rewriter.replace_op(operation.clone(), vec![lhs])?;
            return Ok(PatternResult::Changed);
        }
        if is_integer_constant(&lhs, 0) {
            rewriter.replace_op(operation.clone(), vec![rhs])?;
            return Ok(PatternResult::Changed);
        }

        Ok(PatternResult::NoMatch)
    }
}

struct SubFZero;

impl ReplacePattern for SubFZero {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let sub = match SubFOp::from_operation(operation.clone()) {
            Ok(sub) => sub,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        let lhs = sub.lhs();
        if is_float_constant(&sub.rhs(), 0.0) {
            rewriter.replace_op(operation.clone(), vec![lhs])?;
            return Ok(PatternResult::Changed);
        }
        Ok(PatternResult::NoMatch)
    }
}

struct SubIZero;

impl ReplacePattern for SubIZero {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let sub = match SubIOp::from_operation(operation.clone()) {
            Ok(sub) => sub,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        let lhs = sub.lhs();
        if is_integer_constant(&sub.rhs(), 0) {
            rewriter.replace_op(operation.clone(), vec![lhs])?;
            return Ok(PatternResult::Changed);
        }
        Ok(PatternResult::NoMatch)
    }
}

struct MulFOne;

impl ReplacePattern for MulFOne {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let mul = match MulFOp::from_operation(operation.clone()) {
            Ok(mul) => mul,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        let lhs = mul.lhs();
        let rhs = mul.rhs();

        if is_float_constant(&rhs, 1.0) {
            rewriter.replace_op(operation.clone(), vec![lhs])?;
            return Ok(PatternResult::Changed);
        }
        if is_float_constant(&lhs, 1.0) {
            rewriter.replace_op(operation.clone(), vec![rhs])?;
            return Ok(PatternResult::Changed);
        }

        Ok(PatternResult::NoMatch)
    }
}

struct MulIOne;

impl ReplacePattern for MulIOne {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let mul = match MulIOp::from_operation(operation.clone()) {
            Ok(mul) => mul,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        let lhs = mul.lhs();
        let rhs = mul.rhs();

        if is_integer_constant(&rhs, 1) {
            rewriter.replace_op(operation.clone(), vec![lhs])?;
            return Ok(PatternResult::Changed);
        }
        if is_integer_constant(&lhs, 1) {
            rewriter.replace_op(operation.clone(), vec![rhs])?;
            return Ok(PatternResult::Changed);
        }

        Ok(PatternResult::NoMatch)
    }
}

fn default_patterns() -> Vec<Box<dyn ReplacePattern>> {
    vec![
        Box::new(AddFZero),
        Box::new(AddIZero),
        Box::new(SubFZero),
        Box::new(SubIZero),
        Box::new(MulFOne),
        Box::new(MulIOne),
    ]
}

// ============================================================================ //
//             Canonicalizer
// ============================================================================ //

pub struct Canonicalizer {
    replace_pass: ReplacePass,
}

impl Canonicalizer {
    pub fn new(patterns: Vec<Box<dyn ReplacePattern>>) -> Self {
        Self { replace_pass: ReplacePass { patterns, max_rewrites: 1024 } }
    }

    pub fn with_default_patterns() -> Self {
        Self::new(default_patterns())
    }

    pub fn add_pattern(&mut self, pattern: impl ReplacePattern + 'static) -> &mut Self {
        self.replace_pass.patterns.push(Box::new(pattern));
        self
    }
}

impl Default for Canonicalizer {
    fn default() -> Self {
        Self::with_default_patterns()
    }
}

impl Pass for Canonicalizer {
    fn run(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()> {
        self.replace_pass.run(context, operation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirResult,
        dialects::arith,
        insertion_point,
        ir::{Context, F32Type, Module},
        pass::PassManager,
    };

    #[test]
    fn canonicalizes_arith_identities() -> MlirResult<()> {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = F32Type::get(&mut context);
        let i32_ty = context.type_i32();

        {
            insertion_point!(context, module.body.clone());

            let f_zero = arith::constant(&mut context, &f32_ty, 0.0)?;
            let f_one = arith::constant(&mut context, &f32_ty, 1.0)?;
            let f_a = arith::constant(&mut context, &f32_ty, 2.5)?;
            arith::addf(&mut context, &f_a, &f_zero)?;
            arith::addf(&mut context, &f_zero, &f_a)?;
            arith::subf(&mut context, &f_a, &f_zero)?;
            arith::mulf(&mut context, &f_a, &f_one)?;
            arith::mulf(&mut context, &f_one, &f_a)?;

            let i_zero = arith::constant(&mut context, &i32_ty, 0i64)?;
            let i_one = arith::constant(&mut context, &i32_ty, 1i64)?;
            let i_a = arith::constant(&mut context, &i32_ty, 7i64)?;
            arith::addi(&mut context, &i_a, &i_zero)?;
            arith::addi(&mut context, &i_zero, &i_a)?;
            arith::subi(&mut context, &i_a, &i_zero)?;
            arith::muli(&mut context, &i_a, &i_one)?;
            arith::muli(&mut context, &i_one, &i_a)?;
        }

        let mut manager = PassManager::new();
        manager.add_pass(Canonicalizer::with_default_patterns());
        manager.run(&mut context, module.operation.clone())?;

        let operations = module.body.read().operations.clone();
        for operation in &operations {
            let name = operation.read().name.clone();
            assert_ne!(name, "arith.addf");
            assert_ne!(name, "arith.addi");
            assert_ne!(name, "arith.subf");
            assert_ne!(name, "arith.subi");
            assert_ne!(name, "arith.mulf");
            assert_ne!(name, "arith.muli");
        }

        Ok(())
    }
}
