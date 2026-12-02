use crate::{
    MlirError, MlirResult, Ref,
    ir::{
        Block, Context, Dialect, DialectDefine, FunctionType, Op, Operation, OperationBuilderOptions, RegionKind,
        StringAttr, Type, TypeAttr, Value,
    },
};

// ====================================================================================== //
//               FuncDialect
// ====================================================================================== //

pub struct FuncDialect;

impl DialectDefine for FuncDialect {
    fn namespace(&self) -> &'static str {
        "func"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

// ====================================================================================== //
//               FuncOp
// ====================================================================================== //

pub struct FuncOp {
    pub name: String,
    pub ftype: Ref<Type>,
    pub body: Ref<Block>,
    pub operation: Ref<Operation>,
}

impl Op for FuncOp {
    type Args = (String, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let name = operation
            .read()
            .attributes
            .get("sym_name")
            .ok_or_else(|| FuncDialectError::NoSymNameInFuncOp.to_mlir_err())?
            .read()
            .data_ref::<StringAttr>()
            .ok_or_else(|| FuncDialectError::NoSymNameInFuncOp.to_mlir_err())?
            .value
            .clone();
        let ftype = operation
            .read()
            .attributes
            .get("function_type")
            .ok_or_else(|| FuncDialectError::NoFunctionTypeInFuncOp.to_mlir_err())?
            .read()
            .data_ref::<TypeAttr>()
            .ok_or_else(|| FuncDialectError::NoFunctionTypeInFuncOp.to_mlir_err())?
            .ty
            .clone();
        let body = operation
            .read()
            .regions
            .get(0)
            .ok_or_else(|| FuncDialectError::NoRegionInFuncOp.to_mlir_err())?
            .read()
            .blocks
            .get(0)
            .ok_or_else(|| FuncDialectError::NoBlockInFuncOp.to_mlir_err())
            .cloned()?;
        Ok(Self { name, ftype, body, operation })
    }

    fn create_impl(
        context: &mut Context,
        (name, ftype): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let (inputs, _outputs) = {
            let ftype_guard = ftype.read();
            let f = ftype_guard
                .data_ref::<FunctionType>()
                .ok_or_else(|| FuncDialectError::ExpectFunctionType(ftype_guard.display()))
                .map_err(|e| e.to_mlir_err())?;
            (f.inputs.clone(), f.outputs.clone())
        };

        let sym_name = context.string_attr(name.clone());
        let function_type = context.type_attr(ftype.clone());
        let mut builder = context
            .operation_builder("func.func")
            .insert_into(options.block)
            .location(options.location)
            .attribute("sym_name", sym_name)
            .attribute("function_type", function_type);

        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);

        for input_ty in inputs {
            builder.add_block_argument(body.clone(), input_ty);
        }

        Ok(Self { operation: builder.build(), name, ftype, body })
    }
}

impl FuncOp {
    pub fn argument(&self, index: usize) -> MlirResult<Ref<Value>> {
        let total_len = self.body.read().arguments.len();
        self.body.read().arguments
            .get(index)
            .cloned()
            .ok_or_else(|| FuncDialectError::ArgumentIndexOutOfRange(index, total_len))
            .map_err(|e| e.to_mlir_err())
    } 
}

// ====================================================================================== //
//               ReturnOp
// ====================================================================================== //

pub struct ReturnOp {
    pub results: Vec<Ref<Value>>,
    pub operation: Ref<Operation>,
}

impl Op for ReturnOp {
    type Args = Vec<Ref<Value>>;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let results = operation.read().results.clone();
        Ok(Self { results, operation })
    }

    fn create_impl(context: &mut Context, results: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        let ret_op = context
            .operation_builder("func.return")
            .insert_into(options.block)
            .location(options.location)
            .operands(results.clone())
            .build();
        Ok(Self { operation: ret_op, results })
    }
}

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum FuncDialectError {
    #[error("expect function type, but got {0}")]
    ExpectFunctionType(String),

    #[error("no 'sym_name' in FuncOp")]
    NoSymNameInFuncOp,

    #[error("no 'function_type' in FuncOp")]
    NoFunctionTypeInFuncOp,

    #[error("no region in FuncOp")]
    NoRegionInFuncOp,

    #[error("no block in FuncOp")]
    NoBlockInFuncOp,

    #[error("func arguments out of range {0} >= {1}")]
    ArgumentIndexOutOfRange(usize, usize),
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
    use crate::insertion_point;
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
            insertion_point!(context, module.body.clone());
            func_op = FuncOp::create(&mut context, ("f".to_string(), ftype), ()).expect("func");

            let body = func_op.body.clone();
            let args = body.read().arguments.clone();

            {
                insertion_point!(context, body.clone());
                let x = arith::addf(&mut context, args[0].clone(), args[1].clone()).expect("addf");
                let y = arith::subf(&mut context, args[0].clone(), args[1].clone()).expect("subf");
                let z = arith::mulf(&mut context, x, y).expect("mulf");
                ReturnOp::create(&mut context, vec![z.clone()], ()).expect("ret");

                let ops = body.read().operations.clone();
                assert_eq!(ops.len(), 4);
                let ret_op = ops[3].read();
                assert_eq!(ret_op.name, "func.return");
                assert_eq!(ret_op.operands.len(), 1);
                assert!(ret_op.operands[0] == z);
            }
        }

        assert_eq!(func_op.name, "f");

        let body = func_op.body.clone();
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
}
