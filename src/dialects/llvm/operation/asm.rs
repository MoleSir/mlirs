use crate::{
    IntoRef, MlirResult, Ref,
    dialects::llvm::LlvmDialectError,
    ir::{Attribute, Context, Op, Operation, OperationBuilderOptions, Type, UnitAttr, Value},
};

/// llvm.inline_asm
///
/// ```mlir
/// %tid = call i32 asm "mov.u32 $0, %tid.x;", "=r"()
/// %sum = call i32 asm "add.u32 $0, $1, $2;", "=r,r,r"(i32 %a, i32 %b)
/// ```
pub struct InlineAsmOp {
    pub operation: Ref<Operation>,
    pub asm: String,
    pub constraints: String,
    pub has_side_effects: bool,
    pub operands: Vec<Ref<Value>>,
    pub results: Vec<Ref<Value>>,
}

impl InlineAsmOp {
    pub const NAME: &'static str = "llvm.inline_asm";

    pub fn asm(&self) -> &str {
        &self.asm
    }

    pub fn constraints(&self) -> &str {
        &self.constraints
    }

    pub fn has_side_effects(&self) -> bool {
        self.has_side_effects
    }

    pub fn operands(&self) -> &[Ref<Value>] {
        &self.operands
    }

    pub fn results(&self) -> &[Ref<Value>] {
        &self.results
    }
}

impl Op for InlineAsmOp {
    type Args = (
        String,          // asm_string
        String,          // constraints
        bool,            // has_side_effects
        Vec<Ref<Value>>, // operands
        Vec<Ref<Type>>,  // result_types
    );

    fn create_impl(
        context: &mut Context,
        (asm, constraints, has_side_effects, operands, result_types): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let asm_attr = context.attr_string(asm.clone());
        let constraints_attr = context.attr_string(constraints.clone());
        let side_effect_attr: Option<Ref<Attribute>> = if has_side_effects { Some(context.attr_unit()) } else { None };

        let mut builder = context
            .operation_builder_with(Self::NAME, options)
            .attribute("asm_string", asm_attr)
            .attribute("constraints", constraints_attr);
        if let Some(side_effect_attr) = side_effect_attr {
            builder = builder.attribute("has_side_effects", side_effect_attr);
        }

        let operation = builder.operands(operands.clone()).result_types(result_types.clone()).build();

        let results = operation.read().results.clone();

        Ok(Self { operation, asm, constraints, has_side_effects, operands, results })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (asm, constraints, has_side_effects, operands, results) = {
            let op = operation.read();
            let asm = op.get_attr_str("asm_string")?;
            let constraints = op.get_attr_str("constraints")?;
            let has_side_effects = match op.attributes.get("has_side_effects") {
                None => false,
                Some(attr) => {
                    if attr.read().data_ref::<UnitAttr>().is_none() {
                        return Err(LlvmDialectError::InvalidAttribute {
                            op: Self::NAME,
                            attribute: "has_side_effects",
                        }
                        .into());
                    }
                    true
                }
            };
            (asm, constraints, has_side_effects, op.operands.clone(), op.results.clone())
        };

        Ok(Self { operation, asm, constraints, has_side_effects, operands, results })
    }
}

pub fn inline_asm<O, R>(
    context: &mut Context,
    asm: impl Into<String>,
    constraints: impl Into<String>,
    has_side_effects: bool,
    operands: O,
    result_types: R,
) -> MlirResult<InlineAsmOp>
where
    O: IntoIterator,
    O::Item: IntoRef<Value>,
    R: IntoIterator,
    R::Item: IntoRef<Type>,
{
    let asm = asm.into();
    let constraints = constraints.into();
    let operands = operands.into_iter().map(|o| o.into_ref()).collect();
    let result_types = result_types.into_iter().map(|o| o.into_ref()).collect();
    Ok(InlineAsmOp::create(context, (asm, constraints, has_side_effects, operands, result_types), ())?)
}

// ====================================================================================== //
//               Tests
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        ir::{Context, Module},
    };

    fn dummy_value(context: &mut Context, ty: &Ref<Type>) -> Ref<Value> {
        let operation = context.operation_builder("test.value").result_type(ty.clone()).build();
        operation.read().results[0].clone()
    }

    #[test]
    fn builds_inline_asm() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        insertion_point!(context, module.body.clone());

        let op = inline_asm(&mut context, "mov.u32 $0, %tid.x;", "=r", true, Vec::<Ref<Value>>::new(), [i32_ty])
            .expect("inline asm");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let op_ref = ops[0].read();
            assert_eq!(op_ref.name, "llvm.inline_asm");
            assert_eq!(op_ref.attributes["asm_string"].read().display(), "\"mov.u32 $0, %tid.x;\"");
            assert_eq!(op_ref.attributes["constraints"].read().display(), "\"=r\"");
            assert_eq!(op_ref.attributes["has_side_effects"].read().display(), "unit");
            assert!(op_ref.operands.is_empty());
            assert_eq!(op_ref.results.len(), 1);
        }

        assert_eq!(op.asm(), "mov.u32 $0, %tid.x;");
        assert_eq!(op.constraints(), "=r");
        assert!(op.has_side_effects());
        assert!(op.operands().is_empty());
        assert_eq!(op.results().len(), 1);
        assert_eq!(op.results()[0].read().ty.read().display(), "i32");

        let view = InlineAsmOp::from_operation(ops[0].clone()).expect("view");
        assert_eq!(view.asm(), op.asm());
        assert_eq!(view.constraints(), op.constraints());
        assert!(view.has_side_effects());
        assert_eq!(view.results().len(), 1);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.inline_asm\""));
        assert!(rendered.contains("asm_string"));
    }

    #[test]
    fn builds_inline_asm_with_operands_and_multiple_results() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let a = dummy_value(&mut context, &i32_ty);
        let b = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let op = inline_asm(&mut context, "add.u32 $0, $1, $2;", "=r,r,r", false, [&a, &b], [i32_ty.clone(), i32_ty])
            .expect("inline asm");

        assert_eq!(op.operands().len(), 2);
        assert_eq!(op.results().len(), 2);
        assert!(!op.has_side_effects());

        let ops = module.body.read().operations.clone();
        {
            let op_ref = ops[0].read();
            assert!(!op_ref.attributes.contains_key("has_side_effects"));
            assert_eq!(op_ref.operands.len(), 2);
            assert_eq!(op_ref.results.len(), 2);
        }

        let view = InlineAsmOp::from_operation(ops[0].clone()).expect("view");
        assert_eq!(view.asm(), "add.u32 $0, $1, $2;");
        assert_eq!(view.constraints(), "=r,r,r");
        assert!(!view.has_side_effects());
        assert_eq!(view.operands().len(), 2);
        assert_eq!(view.results().len(), 2);
    }

    #[test]
    fn inline_asm_from_operation_validates_attributes() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let asm = context.attr_string("nop;");
        let constraints = context.attr_string("=r");
        let bad_side_effects = context.attr_bool(true);

        let missing_asm = context
            .operation_builder("llvm.inline_asm")
            .attribute("constraints", constraints.clone())
            .result_type(i32_ty.clone())
            .build();
        let err = InlineAsmOp::from_operation(missing_asm).err().expect("should reject");
        assert!(matches!(err, MlirError::AttrNotFound(name) if name == "asm_string"));

        let missing_constraints = context
            .operation_builder("llvm.inline_asm")
            .attribute("asm_string", asm)
            .result_type(i32_ty.clone())
            .build();
        let err = InlineAsmOp::from_operation(missing_constraints).err().expect("should reject");
        assert!(matches!(err, MlirError::AttrNotFound(name) if name == "constraints"));

        let asm = context.attr_string("mov.u32 $0, %tid.x;");
        let operation = context
            .operation_builder("llvm.inline_asm")
            .attribute("asm_string", asm)
            .attribute("constraints", constraints)
            .attribute("has_side_effects", bad_side_effects)
            .result_type(i32_ty)
            .build();
        let err = InlineAsmOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("has_side_effects")));

        let other = context.operation_builder("test.op").build();
        assert!(InlineAsmOp::from_operation(other).is_err());
    }
}
