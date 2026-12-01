use crate::{
    Ref, define_opview,
    ir::{Attribute, Block, Context, Dialect, DialectDefine, Location, Op, Type, Value},
};

macro_rules! define_binary_op {
    ($def:ident, $view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $def;

        impl Op for $def {
            fn name(&self) -> &'static str {
                $mnemonic
            }
        }

        $crate::define_opview!($view);

        impl $view {
            pub const NAME: &'static str = concat!("arith.", $mnemonic);

            pub fn create(
                context: &mut Context,
                block: Ref<Block>,
                lhs: Ref<Value>,
                rhs: Ref<Value>,
                location: Ref<Location>,
            ) -> Self {
                let result_ty = lhs.read().ty.clone();

                let operation = context
                    .build_operation(Self::NAME, block, location)
                    .operands([lhs, rhs])
                    .result_type(result_ty)
                    .build();

                Self { operation }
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

        pub fn $fn(context: &mut Context, lhs: Ref<Value>, rhs: Ref<Value>) -> Ref<Value> {
            let block = context
                .insertion_point()
                .expect("no insertion point; create an InsertionPoint first");
            let location = context.unknown_loc();
            $view::create(context, block, lhs, rhs, location).result()
        }
    };
}

macro_rules! define_unary_op {
    ($def:ident, $view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $def;

        impl Op for $def {
            fn name(&self) -> &'static str {
                $mnemonic
            }
        }

        $crate::define_opview!($view);

        impl $view {
            pub const NAME: &'static str = concat!("arith.", $mnemonic);

            pub fn create(
                context: &mut Context,
                block: Ref<Block>,
                operand: Ref<Value>,
                location: Ref<Location>,
            ) -> Self {
                let result_ty = operand.read().ty.clone();

                let operation = context
                    .build_operation(Self::NAME, block, location)
                    .operand(operand)
                    .result_type(result_ty)
                    .build();

                Self { operation }
            }

            pub fn operand(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        pub fn $fn(context: &mut Context, operand: Ref<Value>) -> Ref<Value> {
            let block = context
                .insertion_point()
                .expect("no insertion point; create an InsertionPoint first");
            let location = context.unknown_loc();
            $view::create(context, block, operand, location).result()
        }
    };
}

define_binary_op!(AddFOpDef, AddFOp, "addf", addf);
define_binary_op!(SubFOpDef, SubFOp, "subf", subf);
define_binary_op!(MulFOpDef, MulFOp, "mulf", mulf);
define_binary_op!(DivFOpDef, DivFOp, "divf", divf);
define_binary_op!(RemFOpDef, RemFOp, "remf", remf);

define_binary_op!(AddIOpDef, AddIOp, "addi", addi);
define_binary_op!(SubIOpDef, SubIOp, "subi", subi);
define_binary_op!(MulIOpDef, MulIOp, "muli", muli);
define_binary_op!(DivSIOpDef, DivSIOp, "divsi", divsi);
define_binary_op!(DivUIOpDef, DivUIOp, "divui", divui);
define_binary_op!(RemSIOpDef, RemSIOp, "remsi", remsi);
define_binary_op!(RemUIOpDef, RemUIOp, "remui", remui);
define_binary_op!(AndIOpDef, AndIOp, "andi", andi);
define_binary_op!(OrIOpDef, OrIOp, "ori", ori);
define_binary_op!(XOrIOpDef, XOrIOp, "xori", xori);
define_binary_op!(ShLIOpDef, ShLIOp, "shli", shli);
define_binary_op!(ShRSIOpDef, ShRSIOp, "shrsi", shrsi);
define_binary_op!(ShRUIOpDef, ShRUIOp, "shrui", shrui);

define_unary_op!(NegFOpDef, NegFOp, "negf", negf);

pub struct ConstantOpDef;

impl Op for ConstantOpDef {
    fn name(&self) -> &'static str {
        "constant"
    }
}

define_opview!(ConstantOp);

impl ConstantOp {
    pub const NAME: &'static str = "arith.constant";

    pub fn create(
        context: &mut Context,
        block: Ref<Block>,
        value: Ref<Attribute>,
        location: Ref<Location>,
    ) -> Self {
        let ty = value
            .read()
            .ty()
            .expect("arith.constant value must be a typed attribute");

        let operation = context
            .build_operation(Self::NAME, block, location)
            .attribute("value", value)
            .result_type(ty)
            .build();

        Self { operation }
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

pub struct SelectOpDef;

impl Op for SelectOpDef {
    fn name(&self) -> &'static str {
        "select"
    }
}

define_opview!(SelectOp);

impl SelectOp {
    pub const NAME: &'static str = "arith.select";

    pub fn create(
        context: &mut Context,
        block: Ref<Block>,
        condition: Ref<Value>,
        true_value: Ref<Value>,
        false_value: Ref<Value>,
        location: Ref<Location>,
    ) -> Self {
        let result_ty = true_value.read().ty.clone();

        let operation = context
            .build_operation(Self::NAME, block, location)
            .operands([condition, true_value, false_value])
            .result_type(result_ty)
            .build();

        Self { operation }
    }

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

pub struct ArithDialect;

impl DialectDefine for ArithDialect {
    fn namespace(&self) -> &'static str {
        "arith"
    }

    fn register_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}

    fn register_opdefines(&self, dialect: Ref<Dialect>, context: &mut Context) {
        context.register_opdefines(dialect.clone(), AddFOpDef);
        context.register_opdefines(dialect.clone(), SubFOpDef);
        context.register_opdefines(dialect.clone(), MulFOpDef);
        context.register_opdefines(dialect.clone(), DivFOpDef);
        context.register_opdefines(dialect.clone(), RemFOpDef);

        context.register_opdefines(dialect.clone(), AddIOpDef);
        context.register_opdefines(dialect.clone(), SubIOpDef);
        context.register_opdefines(dialect.clone(), MulIOpDef);
        context.register_opdefines(dialect.clone(), DivSIOpDef);
        context.register_opdefines(dialect.clone(), DivUIOpDef);
        context.register_opdefines(dialect.clone(), RemSIOpDef);
        context.register_opdefines(dialect.clone(), RemUIOpDef);
        context.register_opdefines(dialect.clone(), AndIOpDef);
        context.register_opdefines(dialect.clone(), OrIOpDef);
        context.register_opdefines(dialect.clone(), XOrIOpDef);
        context.register_opdefines(dialect.clone(), ShLIOpDef);
        context.register_opdefines(dialect.clone(), ShRSIOpDef);
        context.register_opdefines(dialect.clone(), ShRUIOpDef);

        context.register_opdefines(dialect.clone(), NegFOpDef);
        context.register_opdefines(dialect.clone(), SelectOpDef);
        context.register_opdefines(dialect, ConstantOpDef);
    }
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
    let block = context
        .insertion_point()
        .expect("no insertion point; create an InsertionPoint first");
    let location = context.unknown_loc();
    ConstantOp::create(context, block, value, location).result()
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
    let block = context
        .insertion_point()
        .expect("no insertion point; create an InsertionPoint first");
    let location = context.unknown_loc();
    SelectOp::create(context, block, condition, true_value, false_value, location).result()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inerstion_point;
    use crate::ir::{Context, F32Type, IntegerType, Module};

    #[test]
    fn builds_arith_add_manually() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        inerstion_point!(context, module.body.clone());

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
        inerstion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.register_type(builtin, IntegerType::I32);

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
        inerstion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.register_type(builtin, IntegerType::I32);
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
        inerstion_point!(context, module.body.clone());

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
        assert_eq!(
            names,
            vec!["arith.subf", "arith.mulf", "arith.divf", "arith.remf", "arith.negf"]
        );
    }

    #[test]
    fn builds_integer_binary_ops() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        inerstion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i32_ty = context.register_type(builtin, IntegerType::I32);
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
        inerstion_point!(context, module.body.clone());

        let builtin = context.builtin();
        let i1_ty = context.register_type(builtin.clone(), IntegerType::new_signless(1));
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
    fn registers_arith_opdefines() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let arith = context.dialect("arith").expect("arith dialect");
        let defines = context.opdefines.get(&arith).expect("arith opdefines");
        let names: Vec<&'static str> = defines.iter().map(|define| define.read().name()).collect();

        for expected in [
            "constant", "select", "addf", "subf", "mulf", "divf", "remf", "negf", "addi",
            "subi", "muli", "divsi", "divui", "remsi", "remui", "andi", "ori", "xori", "shli",
            "shrsi", "shrui",
        ] {
            assert!(names.contains(&expected), "missing {expected}: {names:?}");
        }
    }
}
