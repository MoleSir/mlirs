use crate::{
    MlirError, MlirResult, Ref,
    ir::{Block, Context, Dialect, DialectDefine, FunctionType, Location, Op, Operation, RegionKind, Type, Value},
};

pub struct FuncDialect;

impl DialectDefine for FuncDialect {
    fn namespace(&self) -> &'static str {
        "func"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}

    fn initialize_op_defines(&self, dialect: Ref<Dialect>, context: &mut Context) {
        context.register_op_define(dialect.clone(), FuncOpDef);
        context.register_op_define(dialect, ReturnOpDef);
    }
}

pub struct FuncOpDef;

impl Op for FuncOpDef {
    fn name(&self) -> &'static str {
        "func"
    }
}

pub struct ReturnOpDef;

impl Op for ReturnOpDef {
    fn name(&self) -> &'static str {
        "return"
    }
}

pub struct FuncOp {
    pub name: String,
    pub ftype: Ref<Type>,
    pub block: Ref<Block>,
}

impl FuncOp {
    pub const NAME: &'static str = "func.func";

    pub fn create(
        context: &mut Context,
        block: Ref<Block>,
        name: impl Into<String>,
        ftype: Ref<Type>,
        location: Ref<Location>,
    ) -> MlirResult<Self> {
        let (inputs, _outputs) = {
            let ftype_guard = ftype.read();
            let f = ftype_guard
                .data_ref::<FunctionType>()
                .ok_or_else(|| FuncDialectError::ExpectFunctionType(ftype_guard.display()))
                .map_err(|e| e.to_mlir_err())?;
            (f.inputs.clone(), f.outputs.clone())
        };

        let name = name.into();
        let sym_name = context.string_attr(name.clone());

        let mut builder = context
            .operation_builder(Self::NAME)
            .insert_into(block)
            .location(location)
            .attribute("sym_name", sym_name);

        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);

        for input_ty in inputs {
            builder.add_block_argument(body.clone(), input_ty);
        }

        let _operation = builder.build();

        Ok(Self { name, ftype: ftype.clone(), block: body })
    }
}

pub fn func(context: &mut Context, name: impl Into<String>, ftype: Ref<Type>) -> MlirResult<FuncOp> {
    let block = context.insertion_point().expect("no insertion point; create an InsertionPoint first");
    let location = context.unknown_loc();
    FuncOp::create(context, block, name, ftype, location)
}

pub struct ReturnOp {
    pub results: Vec<Ref<Value>>,
    pub ret_op: Ref<Operation>,
}

impl ReturnOp {
    pub const NAME: &'static str = "func.return";

    pub fn create(
        context: &mut Context,
        block: Ref<Block>,
        results: impl Into<Vec<Ref<Value>>>,
        location: Ref<Location>,
    ) -> MlirResult<Self> {
        let results = results.into();
        let ret_op = context
            .operation_builder(Self::NAME)
            .insert_into(block)
            .location(location)
            .operands(results.clone())
            .build();
        Ok(Self { ret_op, results })
    }
}

pub fn ret(context: &mut Context, results: impl Into<Vec<Ref<Value>>>) -> MlirResult<()> {
    let block = context.insertion_point().expect("no insertion point; create an InsertionPoint first");
    let location = context.unknown_loc();
    ReturnOp::create(context, block, results, location)?;
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum FuncDialectError {
    #[error("expect function type, but got {0}")]
    ExpectFunctionType(String),
}

impl FuncDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("func", self.to_string())
    }
}

impl Into<MlirError> for FuncDialectError {
    fn into(self) -> MlirError {
        MlirError::Dialect("func", self.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialects::arith::{self, ArithDialect};
    use crate::inerstion_point;
    use crate::ir::{F32Type, Module};

    #[test]
    fn builds_function_and_return() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(FuncDialect);

        let module = Module::create(&mut context);
        let f32_ty = F32Type::create(&mut context);
        let ftype = FunctionType::create(&mut context, [f32_ty.clone(), f32_ty.clone()], [f32_ty]);

        let func_op;
        {
            inerstion_point!(context, module.body.clone());
            func_op = func(&mut context, "f", ftype).expect("func");

            let body = func_op.block.clone();
            let args = body.read().arguments.clone();

            {
                inerstion_point!(context, body.clone());
                let x = arith::addf(&mut context, args[0].clone(), args[1].clone());
                let y = arith::subf(&mut context, args[0].clone(), args[1].clone());
                let z = arith::mulf(&mut context, x, y);
                ret(&mut context, [z.clone()]).expect("ret");

                let ops = body.read().operations.clone();
                assert_eq!(ops.len(), 4);
                let ret_op = ops[3].read();
                assert_eq!(ret_op.name, "func.return");
                assert_eq!(ret_op.operands.len(), 1);
                assert!(ret_op.operands[0] == z);
            }
        }

        assert_eq!(func_op.name, "f");

        let body = func_op.block.clone();
        let body_guard = body.read();
        assert_eq!(body_guard.arguments.len(), 2);
        assert_eq!(body_guard.arguments[0].read().ty.read().display(), "f32");
        assert_eq!(body_guard.arguments[1].read().ty.read().display(), "f32");
        drop(body_guard);

        let module_ops = module.body.read().operations.clone();
        assert_eq!(module_ops.len(), 1);
        let fop = module_ops[0].read();
        assert_eq!(fop.name, "func.func");
        assert_eq!(fop.regions.len(), 1);
        let region = fop.regions[0].clone();
        drop(fop);

        let region_guard = region.read();
        assert_eq!(region_guard.blocks.len(), 1);
        assert!(region_guard.blocks[0] == body);
        assert!(region_guard.owner == module_ops[0]);
    }

    #[test]
    fn registers_func_opdefines() {
        let mut context = Context::new();
        context.register_dialect(FuncDialect);

        let func_dialect = context.dialect("func").expect("func dialect");
        let defines = context.opdefines.get(&func_dialect).expect("func opdefines");
        let names: Vec<&'static str> = defines.iter().map(|define| define.read().name()).collect();

        assert!(names.contains(&"func"));
        assert!(names.contains(&"return"));
    }
}
