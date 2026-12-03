use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    ir::{Block, Context, Dialect, DialectDefine, Op, Operation, OperationBuilderOptions, RegionKind, Type, Value},
};

// ====================================================================================== //
//               ScfDialect
// ====================================================================================== //

pub struct ScfDialect;

impl DialectDefine for ScfDialect {
    fn namespace(&self) -> &'static str {
        "scf"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

// ====================================================================================== //
//               IfOp
// ====================================================================================== //

pub struct IfOp {
    pub operation: Ref<Operation>,
    pub condition: Ref<Value>,
    pub then_block: Ref<Block>,
    pub else_block: Option<Ref<Block>>,
}

impl IfOp {
    pub const NAME: &'static str = "scf.if";

    pub fn results(&self) -> Vec<Ref<Value>> {
        self.operation.read().results.clone()
    }

    pub fn result(&self, index: usize) -> Option<Ref<Value>> {
        self.operation.read().results.get(index).cloned()
    }

    pub fn has_else(&self) -> bool {
        self.else_block.is_some()
    }
}

impl Op for IfOp {
    type Args = (Ref<Value>, Vec<Ref<Type>>, bool);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(ScfDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err());
        }

        let (condition, then_block, else_block) = {
            let op = operation.read();
            let condition =
                op.operands.first().cloned().ok_or_else(|| ScfDialectError::NoConditionInIfOp.to_mlir_err())?;
            let then_region =
                op.regions.first().cloned().ok_or_else(|| ScfDialectError::NoThenRegionInIfOp.to_mlir_err())?;
            let then_block = then_region
                .read()
                .blocks
                .first()
                .cloned()
                .ok_or_else(|| ScfDialectError::NoThenBlockInIfOp.to_mlir_err())?;
            let else_block = op.regions.get(1).and_then(|region| region.read().blocks.first().cloned());
            (condition, then_block, else_block)
        };

        Ok(Self { operation, condition, then_block, else_block })
    }

    fn create_impl(
        context: &mut Context,
        (condition, result_types, has_else): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        if !has_else && !result_types.is_empty() {
            return Err(ScfDialectError::IfResultsRequireElse.to_mlir_err());
        }

        let mut builder = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([condition.clone()])
            .result_types(result_types);

        let then_region = builder.add_region(RegionKind::SSAConfig);
        let then_block = builder.add_block(then_region);

        let else_block = if has_else {
            let else_region = builder.add_region(RegionKind::SSAConfig);
            Some(builder.add_block(else_region))
        } else {
            None
        };

        let operation = builder.build();

        Ok(Self { operation, condition, then_block, else_block })
    }
}

// ====================================================================================== //
//               ForOp
// ====================================================================================== //

pub struct ForOp {
    pub operation: Ref<Operation>,
    pub lower: Ref<Value>,
    pub upper: Ref<Value>,
    pub step: Ref<Value>,
    pub init_args: Vec<Ref<Value>>,
    pub body: Ref<Block>,
    pub induction_variable: Ref<Value>,
    pub inner_iter_args: Vec<Ref<Value>>,
}

impl ForOp {
    pub const NAME: &'static str = "scf.for";

    pub fn results(&self) -> Vec<Ref<Value>> {
        self.operation.read().results.clone()
    }

    pub fn result(&self, index: usize) -> Option<Ref<Value>> {
        self.operation.read().results.get(index).cloned()
    }
}

impl Op for ForOp {
    type Args = (Ref<Value>, Ref<Value>, Ref<Value>, Vec<Ref<Value>>);

    fn create_impl(
        context: &mut Context,
        (lower, upper, step, init_args): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let lower_ty = lower.read().ty.clone();
        let upper_ty = upper.read().ty.clone();
        let step_ty = step.read().ty.clone();

        if lower_ty != upper_ty || lower_ty != step_ty {
            return Err(ScfDialectError::ForBoundsTypeMismatch.to_mlir_err());
        }

        let result_types: Vec<Ref<Type>> = init_args.iter().map(|value| value.read().ty.clone()).collect();

        let mut builder = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([lower.clone(), upper.clone(), step.clone()])
            .operands(init_args.clone())
            .result_types(result_types);

        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);

        let induction_variable = builder.add_block_argument(body.clone(), lower_ty);

        let mut iter_args = Vec::new();
        for init_arg in &init_args {
            let ty = init_arg.read().ty.clone();
            iter_args.push(builder.add_block_argument(body.clone(), ty));
        }

        let operation = builder.build();

        Ok(Self { operation, lower, upper, step, init_args, body, induction_variable, inner_iter_args: iter_args })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(ScfDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err());
        }

        let (lower, upper, step, init_args, body, args) = {
            let op = operation.read();
            if op.operands.len() < 3 {
                return Err(ScfDialectError::MissingForBounds.to_mlir_err());
            }

            let lower = op.operands[0].clone();
            let upper = op.operands[1].clone();
            let step = op.operands[2].clone();
            let init_args = op.operands[3..].to_vec();

            let region = op.regions.first().cloned().ok_or_else(|| ScfDialectError::NoRegionInForOp.to_mlir_err())?;
            let body =
                region.read().blocks.first().cloned().ok_or_else(|| ScfDialectError::NoBodyInForOp.to_mlir_err())?;
            let args = body.read().arguments.clone();

            (lower, upper, step, init_args, body, args)
        };

        if args.is_empty() {
            return Err(ScfDialectError::NoInductionVariableInForOp.to_mlir_err());
        }

        if args.len() - 1 != init_args.len() {
            return Err(ScfDialectError::ForIterArgsMismatch.to_mlir_err());
        }

        let induction_variable = args[0].clone();
        let iter_args = args[1..].to_vec();

        Ok(Self { operation, lower, upper, step, init_args, body, induction_variable, inner_iter_args: iter_args })
    }
}

// ====================================================================================== //
//               YieldOp
// ====================================================================================== //

pub struct YieldOp {
    pub operation: Ref<Operation>,
}

impl YieldOp {
    pub const NAME: &'static str = "scf.yield";

    pub fn values(&self) -> Vec<Ref<Value>> {
        self.operation.read().operands.clone()
    }
}

impl Op for YieldOp {
    type Args = Vec<Ref<Value>>;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(ScfDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err());
        }
        Ok(Self { operation })
    }

    fn create_impl(context: &mut Context, values: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(values)
            .build();

        Ok(Self { operation })
    }
}

pub fn if_op<T>(
    context: &mut Context,
    condition: impl IntoRef<Value>,
    result_types: T,
    has_else: bool,
) -> MlirResult<IfOp>
where
    T: IntoIterator,
    T::Item: IntoRef<Type>,
{
    let result_types = result_types.into_iter().map(|ty| ty.into_ref()).collect();
    <IfOp as Op>::create(context, (condition.into_ref(), result_types, has_else), ())
}

pub fn for_op<I>(
    context: &mut Context,
    lower: impl IntoRef<Value>,
    upper: impl IntoRef<Value>,
    step: impl IntoRef<Value>,
    init_args: I,
) -> MlirResult<ForOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let init_args = init_args.into_iter().map(|value| value.into_ref()).collect();
    <ForOp as Op>::create(context, (lower.into_ref(), upper.into_ref(), step.into_ref(), init_args), ())
}

pub fn yield_<I>(context: &mut Context, values: I) -> MlirResult<YieldOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let values = values.into_iter().map(|value| value.into_ref()).collect();
    <YieldOp as Op>::create(context, values, ())
}

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum ScfDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("no condition operand in scf.if")]
    NoConditionInIfOp,

    #[error("no then region in scf.if")]
    NoThenRegionInIfOp,

    #[error("no then block in scf.if")]
    NoThenBlockInIfOp,

    #[error("scf.if with results requires an else region")]
    IfResultsRequireElse,

    #[error("scf.for lower/upper/step must have the same type")]
    ForBoundsTypeMismatch,

    #[error("scf.for must have lower/upper/step operands")]
    MissingForBounds,

    #[error("no region in scf.for")]
    NoRegionInForOp,

    #[error("no body block in scf.for")]
    NoBodyInForOp,

    #[error("scf.for body must have an induction variable")]
    NoInductionVariableInForOp,

    #[error("scf.for body arguments do not match init args")]
    ForIterArgsMismatch,
}

impl ScfDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("scf", self.to_string())
    }
}

impl Into<MlirError> for ScfDialectError {
    fn into(self) -> MlirError {
        self.to_mlir_err()
    }
}

// ====================================================================================== //
//               test
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super as scf;
    use super::*;
    use crate::dialects::arith::{self, ArithDialect, CmpFPredicate};
    use crate::insertion_point;
    use crate::ir::{Context, F32Type, IntegerType, Module};

    #[test]
    fn builds_if_with_then_else_yields() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(ScfDialect);

        let module = Module::create(&mut context);
        let f32_ty = F32Type::get(&mut context);

        {
            insertion_point!(context, module.body.clone());

            let a = arith::constant(&mut context, f32_ty.clone(), 1.0).expect("constant");
            let b = arith::constant(&mut context, f32_ty.clone(), 31.0).expect("constant");
            let cond = arith::cmpf(&mut context, CmpFPredicate::OGT, a.clone(), b.clone()).expect("cmpf");
            let if_op = scf::if_op(&mut context, cond.clone(), [f32_ty.clone()], true).expect("if");

            {
                insertion_point!(context, if_op.then_block.clone());
                let c = arith::addf(&mut context, a.clone(), b.clone()).expect("addf");
                scf::yield_(&mut context, [c]).expect("then yield");
            }

            {
                insertion_point!(context, if_op.else_block.clone().expect("else block"));
                let c = arith::subf(&mut context, a.clone(), b.clone()).expect("subf");
                scf::yield_(&mut context, [c]).expect("else yield");
            }

            assert!(if_op.condition == cond);
            assert!(if_op.operation.read().operands[0] == cond);
            assert_eq!(if_op.operation.read().name, "scf.if");
            assert_eq!(if_op.operation.read().regions.len(), 2);

            let result = if_op.result(0).expect("if result");
            assert_eq!(result.read().ty.read().display(), "f32");

            let then_ops = if_op.then_block.read().operations.clone();
            assert_eq!(then_ops.len(), 2);
            assert_eq!(then_ops[0].read().name, "arith.addf");
            assert_eq!(then_ops[1].read().name, "scf.yield");
            assert_eq!(then_ops[1].read().operands.len(), 1);

            let else_block = if_op.else_block.clone().expect("else block");
            let else_ops = else_block.read().operations.clone();
            assert_eq!(else_ops.len(), 2);
            assert_eq!(else_ops[0].read().name, "arith.subf");
            assert_eq!(else_ops[1].read().name, "scf.yield");
            assert_eq!(else_ops[1].read().operands.len(), 1);

            let view = IfOp::from_operation(if_op.operation.clone()).expect("if view");
            assert!(view.then_block == if_op.then_block);
            assert!(view.else_block == if_op.else_block);
            assert!(view.condition == cond);
        }
    }

    #[test]
    fn builds_for_with_iter_args() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(ScfDialect);

        let module = Module::create(&mut context);
        let builtin = context.builtin();
        let i32_ty = context.intern_type(builtin, IntegerType::I32);

        insertion_point!(context, module.body.clone());

        let lower = arith::constant(&mut context, i32_ty.clone(), 0i64).expect("constant");
        let upper = arith::constant(&mut context, i32_ty.clone(), 10i64).expect("constant");
        let step = arith::constant(&mut context, i32_ty.clone(), 1i64).expect("constant");
        let init = arith::constant(&mut context, i32_ty.clone(), 0i64).expect("constant");

        let loop_op =
            scf::for_op(&mut context, lower.clone(), upper.clone(), step.clone(), [init.clone()]).expect("for");

        {
            insertion_point!(context, loop_op.body.clone());
            let next =
                arith::addi(&mut context, loop_op.induction_variable.clone(), loop_op.inner_iter_args[0].clone())
                    .expect("addi");
            scf::yield_(&mut context, [next]).expect("for yield");
        }

        assert_eq!(loop_op.operation.read().name, "scf.for");
        assert_eq!(loop_op.operation.read().operands.len(), 4);
        assert_eq!(loop_op.operation.read().results.len(), 1);
        assert!(loop_op.lower == lower);
        assert!(loop_op.upper == upper);
        assert!(loop_op.step == step);
        assert!(loop_op.init_args[0] == init);

        let result = loop_op.result(0).expect("for result");
        assert_eq!(result.read().ty.read().display(), "i32");

        let body = loop_op.body.read();
        assert_eq!(body.arguments.len(), 2);
        assert!(body.arguments[0] == loop_op.induction_variable);
        assert!(body.arguments[1] == loop_op.inner_iter_args[0]);
        let body_ops = body.operations.clone();
        drop(body);

        assert_eq!(body_ops.len(), 2);
        assert_eq!(body_ops[0].read().name, "arith.addi");
        assert_eq!(body_ops[1].read().name, "scf.yield");
        assert_eq!(body_ops[1].read().operands.len(), 1);

        let view = ForOp::from_operation(loop_op.operation.clone()).expect("for view");
        assert!(view.lower == loop_op.lower);
        assert!(view.upper == loop_op.upper);
        assert!(view.step == loop_op.step);
        assert!(view.init_args == loop_op.init_args);
        assert!(view.inner_iter_args == loop_op.inner_iter_args);
        assert!(view.induction_variable == loop_op.induction_variable);
    }
}
