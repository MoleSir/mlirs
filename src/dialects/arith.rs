use crate::{
    MlirError, MlirResult, Ref,
    ir::{Attribute, Context, Dialect, DialectDefine, IntegerAttr, IntegerType, Op, Operation, OperationBuilderOptions, Type, Value},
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
                    return Err(MlirError::Dialect(
                        "arith",
                        format!("expected `{}`, got `{}`", $view::NAME, actual),
                    ));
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

        pub fn $fn(context: &mut Context, lhs: Ref<Value>, rhs: Ref<Value>) -> Ref<Value> {
            <$view as Op>::create(context, (lhs, rhs), ())
                .expect("failed to create arith binary op")
                .result()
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
                    return Err(MlirError::Dialect(
                        "arith",
                        format!("expected `{}`, got `{}`", $view::NAME, actual),
                    ));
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

        pub fn $fn(context: &mut Context, operand: Ref<Value>) -> Ref<Value> {
            <$view as Op>::create(context, operand, ())
                .expect("failed to create arith unary op")
                .result()
        }
    };
}

define_binary_op!(AddFOp, "addf", addf);
define_binary_op!(SubFOp, "subf", subf);
define_binary_op!(MulFOp, "mulf", mulf);
define_binary_op!(DivFOp, "divf", divf);
define_binary_op!(RemFOp, "remf", remf);

define_binary_op!(AddIOp, "addi", addi);
define_binary_op!(SubIOp, "subi", subi);
define_binary_op!(MulIOp, "muli", muli);
define_binary_op!(DivSIOp, "divsi", divsi);
define_binary_op!(DivUIOp, "divui", divui);
define_binary_op!(RemSIOp, "remsi", remsi);
define_binary_op!(RemUIOp, "remui", remui);
define_binary_op!(AndIOp, "andi", andi);
define_binary_op!(OrIOp, "ori", ori);
define_binary_op!(XOrIOp, "xori", xori);
define_binary_op!(ShLIOp, "shli", shli);
define_binary_op!(ShRSIOp, "shrsi", shrsi);
define_binary_op!(ShRUIOp, "shrui", shrui);

define_unary_op!(NegFOp, "negf", negf);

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
            return Err(MlirError::Dialect(
                "arith",
                format!("expected `{}`, got `{}`", Self::NAME, actual),
            ));
        }
        Ok(Self { operation })
    }

    fn create_impl(
        context: &mut Context,
        value: Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let ty = value.read().ty().ok_or_else(|| {
            MlirError::Dialect(
                "arith",
                "arith.constant value must be a typed attribute".to_string(),
            )
        })?;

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
            return Err(MlirError::Dialect(
                "arith",
                format!("expected `{}`, got `{}`", Self::NAME, actual),
            ));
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
            return Err(MlirError::Dialect(
                "arith",
                format!("expected `{}`, got `{}`", Self::NAME, actual),
            ));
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
        let predicate_attr = context.integer_attr(predicate.as_i64(), i64_ty);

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
        context.float_attr(self, ty)
    }
}

impl ConstantValue for f32 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.float_attr(self as f64, ty)
    }
}

impl ConstantValue for i64 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.integer_attr(self, ty)
    }
}

impl ConstantValue for i32 {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.integer_attr(self as i64, ty)
    }
}

impl ConstantValue for bool {
    fn into_attr(self, context: &mut Context, ty: Ref<Type>) -> Ref<Attribute> {
        context.integer_attr(if self { 1 } else { 0 }, ty)
    }
}

pub fn constant_attr(context: &mut Context, value: Ref<Attribute>) -> Ref<Value> {
    <ConstantOp as Op>::create(context, value, ())
        .expect("failed to create arith.constant")
        .result()
}

pub fn constant<T: ConstantValue>(context: &mut Context, ty: Ref<Type>, value: T) -> Ref<Value> {
    let attr = value.into_attr(context, ty);
    constant_attr(context, attr)
}

pub fn select(
    context: &mut Context,
    condition: Ref<Value>,
    true_value: Ref<Value>,
    false_value: Ref<Value>,
) -> Ref<Value> {
    <SelectOp as Op>::create(context, (condition, true_value, false_value), ())
        .expect("failed to create arith.select")
        .result()
}


pub fn cmpf(
    context: &mut Context,
    predicate: CmpFPredicate,
    lhs: Ref<Value>,
    rhs: Ref<Value>,
) -> Ref<Value> {
    <CmpFOp as Op>::create(context, (predicate, lhs, rhs), ())
        .expect("failed to create arith.cmpf")
        .result()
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

        let f32_ty = F32Type::create(&mut context);
        let a = constant(&mut context, f32_ty.clone(), 1.0);
        let b = constant(&mut context, f32_ty, 2.0);
        let sum = addf(&mut context, a.clone(), b.clone());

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
        assert_eq!(constant.attributes["value"].read().display(), "1 : f32");
    }

    #[test]
    fn builds_integer_constants() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.intern_type(builtin, IntegerType::I32);

        let a = constant(&mut context, i32_ty.clone(), 42i64);
        let b = constant(&mut context, i32_ty, -7i32);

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
        let attr = context.integer_attr(7, i32_ty.clone());

        let value = constant_attr(&mut context, attr);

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

        let f32_ty = F32Type::create(&mut context);
        let a = constant(&mut context, f32_ty.clone(), 6.0);
        let b = constant(&mut context, f32_ty, 3.0);

        let values = [
            subf(&mut context, a.clone(), b.clone()),
            mulf(&mut context, a.clone(), b.clone()),
            divf(&mut context, a.clone(), b.clone()),
            remf(&mut context, a.clone(), b.clone()),
            negf(&mut context, a),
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
        let a = constant(&mut context, i32_ty.clone(), 24i64);
        let b = constant(&mut context, i32_ty, 3i64);

        let values = [
            addi(&mut context, a.clone(), b.clone()),
            subi(&mut context, a.clone(), b.clone()),
            muli(&mut context, a.clone(), b.clone()),
            divsi(&mut context, a.clone(), b.clone()),
            divui(&mut context, a.clone(), b.clone()),
            remsi(&mut context, a.clone(), b.clone()),
            remui(&mut context, a.clone(), b.clone()),
            andi(&mut context, a.clone(), b.clone()),
            ori(&mut context, a.clone(), b.clone()),
            xori(&mut context, a.clone(), b.clone()),
            shli(&mut context, a.clone(), b.clone()),
            shrsi(&mut context, a.clone(), b.clone()),
            shrui(&mut context, a.clone(), b),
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
        let f32_ty = F32Type::create(&mut context);

        let condition = constant(&mut context, i1_ty, 1i64);
        let true_value = constant(&mut context, f32_ty.clone(), 1.0);
        let false_value = constant(&mut context, f32_ty, 0.0);
        let value = select(&mut context, condition.clone(), true_value.clone(), false_value.clone());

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

        let f32_ty = F32Type::create(&mut context);
        let a = constant(&mut context, f32_ty.clone(), 1.0);
        let b = constant(&mut context, f32_ty, 2.0);
        let cond = cmpf(&mut context, CmpFPredicate::OGT, a.clone(), b.clone());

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

}
