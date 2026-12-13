use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    ir::{Context, Dialect, DialectDefine, Op, Operation, OperationBuilderOptions, Value},
};

// ====================================================================================== //
//               MathDialect
// ====================================================================================== //

pub struct MathDialect;

impl DialectDefine for MathDialect {
    fn namespace(&self) -> &'static str {
        "math"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

// ====================================================================================== //
//               Unary ops
// ====================================================================================== //

macro_rules! define_math_unary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("math.", $mnemonic);

            pub fn operand(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        impl Op for $view {
            type Args = Ref<Value>;

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                let actual = operation.read().name.clone();
                if actual != $view::NAME {
                    return Err(MathDialectError::UnexpectedOperation { expected: $view::NAME.to_string(), actual }
                        .into_mlir_err());
                }
                Ok(Self { operation })
            }

            fn create_impl(
                context: &mut Context,
                operand: Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = operand.read().ty.clone();
                let operation = context
                    .operation_builder($view::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operand(operand)
                    .result_type(result_ty)
                    .build();
                Ok(Self { operation })
            }
        }

        pub fn $fn(context: &mut Context, operand: impl IntoRef<Value>) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, operand.into_ref(), ())?.result())
        }
    };
}

define_math_unary_op!(AbsFOp, "absf", absf);
define_math_unary_op!(AbsIOp, "absi", absi);
define_math_unary_op!(ExpOp, "exp", exp);
define_math_unary_op!(LogOp, "log", log);
define_math_unary_op!(SinOp, "sin", sin);
define_math_unary_op!(CosOp, "cos", cos);
define_math_unary_op!(TanhOp, "tanh", tanh);
define_math_unary_op!(SqrtOp, "sqrt", sqrt);
define_math_unary_op!(ErfOp, "erf", erf);
define_math_unary_op!(FloorOp, "floor", floor);
define_math_unary_op!(CeilOp, "ceil", ceil);
define_math_unary_op!(RoundOp, "round", round);

// ====================================================================================== //
//               Binary ops
// ====================================================================================== //

macro_rules! define_math_binary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("math.", $mnemonic);

            pub fn lhs(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn rhs(&self) -> Ref<Value> {
                self.operation.read().operands[1].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Value>);

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                let actual = operation.read().name.clone();
                if actual != $view::NAME {
                    return Err(MathDialectError::UnexpectedOperation { expected: $view::NAME.to_string(), actual }
                        .into_mlir_err());
                }
                Ok(Self { operation })
            }

            fn create_impl(
                context: &mut Context,
                (lhs, rhs): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = lhs.read().ty.clone();
                let operation = context
                    .operation_builder($view::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operands([lhs, rhs])
                    .result_type(result_ty)
                    .build();
                Ok(Self { operation })
            }
        }

        pub fn $fn(
            context: &mut Context,
            lhs: impl IntoRef<Value>,
            rhs: impl IntoRef<Value>,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (lhs.into_ref(), rhs.into_ref()), ())?.result())
        }
    };
}

define_math_binary_op!(CopySignOp, "copysign", copysign);
define_math_binary_op!(PowFOp, "powf", powf);
define_math_binary_op!(IPowIOp, "ipowi", ipowi);

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum MathDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },
}

impl MathDialectError {
    fn into_mlir_err(self) -> MlirError {
        MlirError::Dialect("math", self.to_string())
    }
}

impl From<MathDialectError> for MlirError {
    fn from(value: MathDialectError) -> Self {
        value.into_mlir_err()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialects::arith::{self, ArithDialect};
    use crate::insertion_point;
    use crate::ir::{Context, F32Type, Module};

    #[test]
    fn builds_unary_and_binary_math_ops() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(MathDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = F32Type::get(&mut context);
        let x = arith::constant(&mut context, f32_ty.clone(), 0.5).expect("x");
        let y = arith::constant(&mut context, f32_ty, 2.0).expect("y");

        let exp = exp(&mut context, x.clone()).expect("exp");
        let abs = absf(&mut context, x.clone()).expect("absf");
        let pow = powf(&mut context, x, y).expect("powf");

        assert_eq!(exp.read().ty.read().display(), "f32");
        assert_eq!(abs.read().ty.read().display(), "f32");
        assert_eq!(pow.read().ty.read().display(), "f32");

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops.iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(names, vec!["arith.constant", "arith.constant", "math.exp", "math.absf", "math.powf"]);
    }

    #[test]
    fn f64_type_is_available() {
        let mut context = Context::new();
        context.register_dialect(MathDialect);
        assert_eq!(context.type_f64().read().display(), "f64");
    }
}
