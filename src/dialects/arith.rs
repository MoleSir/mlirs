use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    ir::{
        Attribute, Context, Dialect, DialectDefine, IntegerAttr, IntegerType, Op, Operation, OperationBuilderOptions,
        Type, Value,
    },
};

macro_rules! define_binary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("arith.", $mnemonic);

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
                    return Err(ArithDialectError::UnexpectedOperation { expected: $view::NAME.to_string(), actual }
                        .to_mlir_err());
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

macro_rules! define_unary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("arith.", $mnemonic);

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
                    return Err(ArithDialectError::UnexpectedOperation { expected: $view::NAME.to_string(), actual }
                        .to_mlir_err());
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

define_binary_op!(AddFOp, "addf", addf);
define_binary_op!(SubFOp, "subf", subf);
define_binary_op!(MulFOp, "mulf", mulf);
define_binary_op!(DivFOp, "divf", divf);
define_binary_op!(RemFOp, "remf", remf);
define_binary_op!(MaxNumFOp, "maxnumf", maxnumf);
define_binary_op!(MinNumFOp, "minnumf", minnumf);

define_binary_op!(AddIOp, "addi", addi);
define_binary_op!(SubIOp, "subi", subi);
define_binary_op!(MulIOp, "muli", muli);
define_binary_op!(DivSIOp, "divsi", divsi);
define_binary_op!(DivUIOp, "divui", divui);
define_binary_op!(RemSIOp, "remsi", remsi);
define_binary_op!(RemUIOp, "remui", remui);
define_binary_op!(MaxSIOp, "maxsi", maxsi);
define_binary_op!(MaxUIOp, "maxui", maxui);
define_binary_op!(MinSIOp, "minsi", minsi);
define_binary_op!(MinUIOp, "minui", minui);
define_binary_op!(AndIOp, "andi", andi);
define_binary_op!(OrIOp, "ori", ori);
define_binary_op!(XOrIOp, "xori", xori);
define_binary_op!(ShLIOp, "shli", shli);
define_binary_op!(ShRSIOp, "shrsi", shrsi);
define_binary_op!(ShRUIOp, "shrui", shrui);

define_unary_op!(NegFOp, "negf", negf);

macro_rules! define_cast_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("arith.", $mnemonic);

            pub fn operand(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Type>);

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                let actual = operation.read().name.clone();
                if actual != $view::NAME {
                    return Err(ArithDialectError::UnexpectedOperation { expected: $view::NAME.to_string(), actual }
                        .to_mlir_err());
                }
                Ok(Self { operation })
            }

            fn create_impl(
                context: &mut Context,
                (operand, result_ty): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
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

        pub fn $fn(
            context: &mut Context,
            operand: impl IntoRef<Value>,
            result_ty: impl IntoRef<Type>,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (operand.into_ref(), result_ty.into_ref()), ())?.result())
        }
    };
}

define_cast_op!(ExtFOp, "extf", extf);
define_cast_op!(TruncFOp, "truncf", truncf);
define_cast_op!(ExtSIOp, "extsi", extsi);
define_cast_op!(ExtUIOp, "extui", extui);
define_cast_op!(TruncIOp, "trunci", trunci);
define_cast_op!(SIToFPOp, "sitofp", sitofp);
define_cast_op!(UIToFPOp, "uitofp", uitofp);
define_cast_op!(FPToSIOp, "fptosi", fptosi);
define_cast_op!(FPToUIOp, "fptoui", fptoui);

pub struct ConstantOp {
    pub operation: Ref<Operation>,
}

impl ConstantOp {
    pub const NAME: &'static str = "arith.constant";

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for ConstantOp {
    type Args = Ref<Attribute>;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                ArithDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }
        Ok(Self { operation })
    }

    fn create_impl(context: &mut Context, value: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        let ty = value.read().ty().ok_or_else(|| ArithDialectError::ConstantValueRequiresType.to_mlir_err())?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .attribute("value", value)
            .result_type(ty)
            .build();

        Ok(Self { operation })
    }
}

pub struct SelectOp {
    pub operation: Ref<Operation>,
}

impl SelectOp {
    pub const NAME: &'static str = "arith.select";

    pub fn condition(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn true_value(&self) -> Ref<Value> {
        self.operation.read().operands[1].clone()
    }

    pub fn false_value(&self) -> Ref<Value> {
        self.operation.read().operands[2].clone()
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for SelectOp {
    type Args = (Ref<Value>, Ref<Value>, Ref<Value>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                ArithDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }
        Ok(Self { operation })
    }

    fn create_impl(
        context: &mut Context,
        (condition, true_value, false_value): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let result_ty = true_value.read().ty.clone();

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([condition, true_value, false_value])
            .result_type(result_ty)
            .build();

        Ok(Self { operation })
    }
}

#[allow(non_camel_case_types)]
#[repr(i64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpFPredicate {
    False,
    OEQ,
    OGT,
    OGE,
    OLT,
    OLE,
    ONE,
    ORD,
    UEQ,
    UGT,
    UGE,
    ULT,
    ULE,
    UNE,
    UNO,
    True,
}

impl CmpFPredicate {
    pub fn as_i64(self) -> i64 {
        self as i64
    }

    pub fn from_i64(value: i64) -> Option<Self> {
        Some(match value {
            0 => Self::False,
            1 => Self::OEQ,
            2 => Self::OGT,
            3 => Self::OGE,
            4 => Self::OLT,
            5 => Self::OLE,
            6 => Self::ONE,
            7 => Self::ORD,
            8 => Self::UEQ,
            9 => Self::UGT,
            10 => Self::UGE,
            11 => Self::ULT,
            12 => Self::ULE,
            13 => Self::UNE,
            14 => Self::UNO,
            15 => Self::True,
            _ => return None,
        })
    }
}

pub struct CmpFOp {
    pub operation: Ref<Operation>,
}

impl CmpFOp {
    pub const NAME: &'static str = "arith.cmpf";

    pub fn predicate(&self) -> Option<CmpFPredicate> {
        let operation = self.operation.read();
        let attr = operation.attributes.get("predicate")?.clone();
        drop(operation);
        let value = attr.read().data_ref::<IntegerAttr>()?.value;
        CmpFPredicate::from_i64(value)
    }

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

impl Op for CmpFOp {
    type Args = (CmpFPredicate, Ref<Value>, Ref<Value>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                ArithDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }
        Ok(Self { operation })
    }

    fn create_impl(
        context: &mut Context,
        (predicate, lhs, rhs): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let builtin = context.builtin();
        let i1_ty = context.intern_type(builtin.clone(), IntegerType::I1);
        let i64_ty = context.intern_type(builtin, IntegerType::I64);
        let predicate_attr = context.attr_integer(predicate.as_i64(), i64_ty);

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([lhs, rhs])
            .attribute("predicate", predicate_attr)
            .result_type(i1_ty)
            .build();

        Ok(Self { operation })
    }
}

#[allow(non_camel_case_types)]
#[repr(i64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpIPredicate {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl CmpIPredicate {
    pub fn as_i64(self) -> i64 {
        self as i64
    }

    pub fn from_i64(value: i64) -> Option<Self> {
        Some(match value {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::Slt,
            3 => Self::Sle,
            4 => Self::Sgt,
            5 => Self::Sge,
            6 => Self::Ult,
            7 => Self::Ule,
            8 => Self::Ugt,
            9 => Self::Uge,
            _ => return None,
        })
    }
}

pub struct CmpIOp {
    pub operation: Ref<Operation>,
}

impl CmpIOp {
    pub const NAME: &'static str = "arith.cmpi";

    pub fn predicate(&self) -> Option<CmpIPredicate> {
        let operation = self.operation.read();
        let attr = operation.attributes.get("predicate")?.clone();
        drop(operation);
        let value = attr.read().data_ref::<IntegerAttr>()?.value;
        CmpIPredicate::from_i64(value)
    }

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

impl Op for CmpIOp {
    type Args = (CmpIPredicate, Ref<Value>, Ref<Value>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                ArithDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }
        Ok(Self { operation })
    }

    fn create_impl(
        context: &mut Context,
        (predicate, lhs, rhs): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let builtin = context.builtin();
        let i1_ty = context.intern_type(builtin.clone(), IntegerType::I1);
        let i64_ty = context.intern_type(builtin, IntegerType::I64);
        let predicate_attr = context.attr_integer(predicate.as_i64(), i64_ty);

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([lhs, rhs])
            .attribute("predicate", predicate_attr)
            .result_type(i1_ty)
            .build();

        Ok(Self { operation })
    }
}

pub struct ArithDialect;

impl DialectDefine for ArithDialect {
    fn namespace(&self) -> &'static str {
        "arith"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

pub trait ConstantValue {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute>;
}

impl ConstantValue for f64 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.attr_float(self, ty)
    }
}

impl ConstantValue for f32 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.attr_float(self as f64, ty)
    }
}

impl ConstantValue for i64 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.attr_integer(self, ty)
    }
}

impl ConstantValue for i32 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.attr_integer(self as i64, ty)
    }
}

impl ConstantValue for bool {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.attr_integer(if self { 1 } else { 0 }, ty)
    }
}

pub fn constant_attr(context: &mut Context, value: impl IntoRef<Attribute>) -> MlirResult<Ref<Value>> {
    Ok(<ConstantOp as Op>::create(context, value.into_ref(), ())?.result())
}

pub fn constant<T: ConstantValue>(context: &mut Context, ty: impl IntoRef<Type>, value: T) -> MlirResult<Ref<Value>> {
    let attr = value.into_attr(context, ty.into_ref());
    constant_attr(context, attr)
}

pub fn select(
    context: &mut Context,
    condition: Ref<Value>,
    true_value: Ref<Value>,
    false_value: Ref<Value>,
) -> MlirResult<Ref<Value>> {
    Ok(<SelectOp as Op>::create(context, (condition, true_value, false_value), ())?.result())
}

pub fn cmpf(
    context: &mut Context,
    predicate: CmpFPredicate,
    lhs: Ref<Value>,
    rhs: Ref<Value>,
) -> MlirResult<Ref<Value>> {
    Ok(<CmpFOp as Op>::create(context, (predicate, lhs, rhs), ())?.result())
}

pub fn cmpi(
    context: &mut Context,
    predicate: CmpIPredicate,
    lhs: Ref<Value>,
    rhs: Ref<Value>,
) -> MlirResult<Ref<Value>> {
    Ok(<CmpIOp as Op>::create(context, (predicate, lhs, rhs), ())?.result())
}

#[derive(Debug, thiserror::Error)]
pub enum ArithDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("arith.constant value must be a typed attribute")]
    ConstantValueRequiresType,
}

impl ArithDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("arith", self.to_string())
    }
}

impl Into<MlirError> for ArithDialectError {
    fn into(self) -> MlirError {
        self.to_mlir_err()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::insertion_point;
    use crate::ir::{Context, F32Type, IntegerType, Module};

    #[test]
    fn builds_arith_add_manually() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = F32Type::get(&mut context);
        let a = constant(&mut context, f32_ty.clone(), 1.0).expect("constant");
        let b = constant(&mut context, f32_ty, 2.0).expect("constant");
        let sum = addf(&mut context, &a, &b).expect("addf");

        let module_op = module.operation();
        let regions = module_op.read().regions.clone();
        assert_eq!(regions.len(), 1);
        let blocks = regions[0].read().blocks.clone();
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0] == module.body);

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 3);

        let add = ops[2].read();
        assert_eq!(add.name, "arith.addf");
        assert!(add.operands[0] == a);
        assert!(add.operands[1] == b);
        assert_eq!(add.results.len(), 1);
        assert!(add.results[0] == sum);
        assert!(add.parent.as_ref().unwrap() == &module.body);
        assert_eq!(sum.read().ty.read().display(), "f32");

        let constant = ops[0].read();
        assert_eq!(constant.name, "arith.constant");
        assert_eq!(constant.attributes["value"].read().display(), "1.0 : f32");
    }

    #[test]
    fn builds_integer_constants() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.intern_type(builtin, IntegerType::I32);

        let a = constant(&mut context, i32_ty.clone(), 42i64).expect("constant");
        let b = constant(&mut context, i32_ty, -7i32).expect("constant");

        assert_eq!(a.read().ty.read().display(), "i32");
        assert_eq!(b.read().ty.read().display(), "i32");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].read().attributes["value"].read().display(), "42 : i32");
        assert_eq!(ops[1].read().attributes["value"].read().display(), "-7 : i32");
    }

    #[test]
    fn builds_constant_from_typed_attribute() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.intern_type(builtin, IntegerType::I32);
        let attr = context.attr_integer(7, i32_ty.clone());

        let value = constant_attr(&mut context, attr).expect("constant_attr");

        assert_eq!(value.read().ty.read().display(), "i32");
        let ops = module.body.read().operations.clone();
        assert_eq!(ops[0].read().attributes["value"].read().display(), "7 : i32");
    }

    #[test]
    fn builds_float_and_unary_ops() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = F32Type::get(&mut context);
        let a = constant(&mut context, f32_ty.clone(), 6.0).expect("constant");
        let b = constant(&mut context, f32_ty, 3.0).expect("constant");

        let values = [
            subf(&mut context, a.clone(), b.clone()).expect("subf"),
            mulf(&mut context, a.clone(), b.clone()).expect("mulf"),
            divf(&mut context, a.clone(), b.clone()).expect("divf"),
            remf(&mut context, a.clone(), b.clone()).expect("remf"),
            negf(&mut context, a).expect("negf"),
        ];

        for value in &values {
            assert_eq!(value.read().ty.read().display(), "f32");
        }

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops[2..].iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(names, vec!["arith.subf", "arith.mulf", "arith.divf", "arith.remf", "arith.negf"]);
    }

    #[test]
    fn builds_integer_binary_ops() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.intern_type(builtin, IntegerType::I32);
        let a = constant(&mut context, i32_ty.clone(), 24i64).expect("constant");
        let b = constant(&mut context, i32_ty, 3i64).expect("constant");

        let values = [
            addi(&mut context, a.clone(), b.clone()).expect("addi"),
            subi(&mut context, a.clone(), b.clone()).expect("subi"),
            muli(&mut context, a.clone(), b.clone()).expect("muli"),
            divsi(&mut context, a.clone(), b.clone()).expect("divsi"),
            divui(&mut context, a.clone(), b.clone()).expect("divui"),
            remsi(&mut context, a.clone(), b.clone()).expect("remsi"),
            remui(&mut context, a.clone(), b.clone()).expect("remui"),
            andi(&mut context, a.clone(), b.clone()).expect("andi"),
            ori(&mut context, a.clone(), b.clone()).expect("ori"),
            xori(&mut context, a.clone(), b.clone()).expect("xori"),
            shli(&mut context, a.clone(), b.clone()).expect("shli"),
            shrsi(&mut context, a.clone(), b.clone()).expect("shrsi"),
            shrui(&mut context, a.clone(), b).expect("shrui"),
        ];

        for value in &values {
            assert_eq!(value.read().ty.read().display(), "i32");
        }

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 2 + values.len());
        let names: Vec<String> = ops[2..].iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(
            names,
            vec![
                "arith.addi",
                "arith.subi",
                "arith.muli",
                "arith.divsi",
                "arith.divui",
                "arith.remsi",
                "arith.remui",
                "arith.andi",
                "arith.ori",
                "arith.xori",
                "arith.shli",
                "arith.shrsi",
                "arith.shrui",
            ]
        );
    }

    #[test]
    fn builds_select() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i1_ty = context.intern_type(builtin, IntegerType::new_signless(1));
        let f32_ty = F32Type::get(&mut context);

        let condition = constant(&mut context, i1_ty, 1i64).expect("constant");
        let true_value = constant(&mut context, f32_ty.clone(), 1.0).expect("constant");
        let false_value = constant(&mut context, f32_ty, 0.0).expect("constant");
        let value = select(&mut context, condition.clone(), true_value.clone(), false_value.clone()).expect("select");

        assert_eq!(value.read().ty.read().display(), "f32");

        let ops = module.body.read().operations.clone();
        let op = ops[3].read();
        assert_eq!(op.name, "arith.select");
        assert!(op.operands[0] == condition);
        assert!(op.operands[1] == true_value);
        assert!(op.operands[2] == false_value);
        assert!(op.results[0] == value);
    }

    #[test]
    fn builds_cmpf_with_i1_result() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = F32Type::get(&mut context);
        let a = constant(&mut context, f32_ty.clone(), 1.0).expect("constant");
        let b = constant(&mut context, f32_ty, 2.0).expect("constant");
        let cond = cmpf(&mut context, CmpFPredicate::OGT, a.clone(), b.clone()).expect("cmpf");

        assert_eq!(cond.read().ty.read().display(), "i1");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 3);
        let op = ops[2].read();
        assert_eq!(op.name, "arith.cmpf");
        assert!(op.operands[0] == a);
        assert!(op.operands[1] == b);
        assert_eq!(op.attributes["predicate"].read().display(), "2 : i64");
        drop(op);

        let view = CmpFOp::from_operation(ops[2].clone()).expect("cmpf view");
        assert_eq!(view.predicate(), Some(CmpFPredicate::OGT));
    }

    #[test]
    fn builds_cmpi_minmax_and_casts() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let f32_ty = context.type_f32();
        let f64_ty = context.type_f64();

        let a = constant(&mut context, i32_ty.clone(), 3i64).expect("a");
        let b = constant(&mut context, i32_ty, 7i64).expect("b");
        let cond = cmpi(&mut context, CmpIPredicate::Slt, a.clone(), b.clone()).expect("cmpi");
        let max = maxsi(&mut context, a.clone(), b.clone()).expect("maxsi");
        let min = minui(&mut context, a.clone(), b.clone()).expect("minui");
        let cast_int = extsi(&mut context, a.clone(), i64_ty).expect("extsi");
        let cast_float = sitofp(&mut context, a, f64_ty).expect("sitofp");

        let x = constant(&mut context, f32_ty.clone(), 1.0).expect("x");
        let y = constant(&mut context, f32_ty, 2.0).expect("y");
        let fmax = maxnumf(&mut context, x.clone(), y.clone()).expect("maxnumf");
        let fmin = minnumf(&mut context, x, y).expect("minnumf");

        assert_eq!(cond.read().ty.read().display(), "i1");
        assert_eq!(max.read().ty.read().display(), "i32");
        assert_eq!(min.read().ty.read().display(), "i32");
        assert_eq!(cast_int.read().ty.read().display(), "i64");
        assert_eq!(cast_float.read().ty.read().display(), "f64");
        assert_eq!(fmax.read().ty.read().display(), "f32");
        assert_eq!(fmin.read().ty.read().display(), "f32");

        let names: Vec<String> = module.body.read().operations.iter().map(|op| op.read().name.clone()).collect();
        assert!(names.contains(&"arith.cmpi".to_string()));
        assert!(names.contains(&"arith.maxsi".to_string()));
        assert!(names.contains(&"arith.minui".to_string()));
        assert!(names.contains(&"arith.extsi".to_string()));
        assert!(names.contains(&"arith.sitofp".to_string()));
        assert!(names.contains(&"arith.maxnumf".to_string()));
        assert!(names.contains(&"arith.minnumf".to_string()));
    }
}
