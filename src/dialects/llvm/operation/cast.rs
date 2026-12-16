use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    dialects::llvm::{LlvmDialectError, PointerType},
    ir::{Context, F32Type, F64Type, IntegerType, Op, Operation, OperationBuilderOptions, Type, Value},
};

/// 取出整数类型的位宽
fn integer_bits(ty: &Ref<Type>) -> Option<u32> {
    ty.read().data_ref::<IntegerType>().map(|ty| ty.bits)
}

/// 取出浮点类型的位宽
fn float_bits(ty: &Ref<Type>) -> Option<u32> {
    let guard = ty.read();
    if guard.data_ref::<F32Type>().is_some() {
        Some(32)
    } else if guard.data_ref::<F64Type>().is_some() {
        Some(64)
    } else {
        None
    }
}

/// 取出指针类型的地址空间
fn pointer_address_space(ty: &Ref<Type>) -> Option<u32> {
    ty.read().data_ref::<PointerType>().map(|ty| ty.address_space)
}

/// 取出整数或浮点标量类型的位宽
fn scalar_bits(ty: &Ref<Type>) -> Option<u32> {
    integer_bits(ty).or_else(|| float_bits(ty))
}

/// 构造 InvalidCast 错误
fn invalid_cast(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>, reason: &'static str) -> MlirError {
    LlvmDialectError::InvalidCast { op: op_name, from: from.read().display(), to: to.read().display(), reason }.into()
}

fn validate_zext(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_bits), Some(to_bits)) = (integer_bits(from), integer_bits(to)) else {
        return Err(invalid_cast(op_name, from, to, "zext requires integer types"));
    };
    if to_bits <= from_bits {
        return Err(invalid_cast(op_name, from, to, "zext requires destination wider than source"));
    }
    Ok(())
}

fn validate_sext(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_bits), Some(to_bits)) = (integer_bits(from), integer_bits(to)) else {
        return Err(invalid_cast(op_name, from, to, "sext requires integer types"));
    };
    if to_bits <= from_bits {
        return Err(invalid_cast(op_name, from, to, "sext requires destination wider than source"));
    }
    Ok(())
}

fn validate_trunc(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_bits), Some(to_bits)) = (integer_bits(from), integer_bits(to)) else {
        return Err(invalid_cast(op_name, from, to, "trunc requires integer types"));
    };
    if to_bits >= from_bits {
        return Err(invalid_cast(op_name, from, to, "trunc requires destination narrower than source"));
    }
    Ok(())
}

fn validate_fptrunc(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_bits), Some(to_bits)) = (float_bits(from), float_bits(to)) else {
        return Err(invalid_cast(op_name, from, to, "fptrunc requires float types"));
    };
    if to_bits >= from_bits {
        return Err(invalid_cast(op_name, from, to, "fptrunc requires destination narrower than source"));
    }
    Ok(())
}

fn validate_fpext(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_bits), Some(to_bits)) = (float_bits(from), float_bits(to)) else {
        return Err(invalid_cast(op_name, from, to, "fpext requires float types"));
    };
    if to_bits <= from_bits {
        return Err(invalid_cast(op_name, from, to, "fpext requires destination wider than source"));
    }
    Ok(())
}

fn validate_fptosi(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    if float_bits(from).is_none() || integer_bits(to).is_none() {
        return Err(invalid_cast(op_name, from, to, "fptosi requires float source and integer result"));
    }
    Ok(())
}

fn validate_fptoui(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    if float_bits(from).is_none() || integer_bits(to).is_none() {
        return Err(invalid_cast(op_name, from, to, "fptoui requires float source and integer result"));
    }
    Ok(())
}

fn validate_sitofp(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    if integer_bits(from).is_none() || float_bits(to).is_none() {
        return Err(invalid_cast(op_name, from, to, "sitofp requires integer source and float result"));
    }
    Ok(())
}

fn validate_uitofp(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    if integer_bits(from).is_none() || float_bits(to).is_none() {
        return Err(invalid_cast(op_name, from, to, "uitofp requires integer source and float result"));
    }
    Ok(())
}

fn validate_ptrtoint(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    if pointer_address_space(from).is_none() || integer_bits(to).is_none() {
        return Err(invalid_cast(op_name, from, to, "ptrtoint requires pointer source and integer result"));
    }
    Ok(())
}

fn validate_inttoptr(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    if integer_bits(from).is_none() || pointer_address_space(to).is_none() {
        return Err(invalid_cast(op_name, from, to, "inttoptr requires integer source and pointer result"));
    }
    Ok(())
}

fn validate_addrspacecast(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_space), Some(to_space)) = (pointer_address_space(from), pointer_address_space(to)) else {
        return Err(invalid_cast(op_name, from, to, "addrspacecast requires pointer types"));
    };
    if from_space == to_space {
        return Err(invalid_cast(op_name, from, to, "addrspacecast requires different address spaces"));
    }
    Ok(())
}

fn validate_bitcast(op_name: &'static str, from: &Ref<Type>, to: &Ref<Type>) -> MlirResult<()> {
    let (Some(from_bits), Some(to_bits)) = (scalar_bits(from), scalar_bits(to)) else {
        return Err(invalid_cast(op_name, from, to, "bitcast requires integer or float scalar types"));
    };
    if from_bits != to_bits {
        return Err(invalid_cast(op_name, from, to, "bitcast requires same bit width"));
    }
    Ok(())
}

macro_rules! define_cast_op {
    ($view:ident, $mnemonic:literal, $fn:ident, $validate:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("llvm.", $mnemonic);

            pub fn operand(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Type>);

            fn create_impl(
                context: &mut Context,
                (operand, result_ty): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let operand_ty = operand.read().ty.clone();
                $validate(Self::NAME, &operand_ty, &result_ty)?;

                let operation =
                    context.operation_builder_with(Self::NAME, options).operand(operand).result_type(result_ty).build();

                Ok(Self { operation })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                let actual = operation.read().name.clone();
                if actual != Self::NAME {
                    return Err(
                        LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into()
                    );
                }

                let (operand_count, result_count, operand, result_ty) = {
                    let op = operation.read();
                    (
                        op.operands.len(),
                        op.results.len(),
                        op.operands.first().cloned(),
                        op.results.first().map(|value| value.read().ty.clone()),
                    )
                };

                if operand_count != 1 {
                    return Err(
                        LlvmDialectError::OperandCount { op: Self::NAME, expected: 1, actual: operand_count }.into()
                    );
                }
                if result_count != 1 {
                    return Err(
                        LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into()
                    );
                }

                let operand = operand.expect("operand count checked");
                let operand_ty = operand.read().ty.clone();
                let result_ty = result_ty.expect("result count checked");
                $validate(Self::NAME, &operand_ty, &result_ty)?;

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

define_cast_op!(ZExtOp, "zext", zext, validate_zext);
define_cast_op!(SExtOp, "sext", sext, validate_sext);
define_cast_op!(TruncOp, "trunc", trunc, validate_trunc);
define_cast_op!(FPTruncOp, "fptrunc", fptrunc, validate_fptrunc);
define_cast_op!(FPExtOp, "fpext", fpext, validate_fpext);
define_cast_op!(FPToSIOp, "fptosi", fptosi, validate_fptosi);
define_cast_op!(FPToUIOp, "fptoui", fptoui, validate_fptoui);
define_cast_op!(SIToFPOp, "sitofp", sitofp, validate_sitofp);
define_cast_op!(UIToFPOp, "uitofp", uitofp, validate_uitofp);
define_cast_op!(PtrToIntOp, "ptrtoint", ptrtoint, validate_ptrtoint);
define_cast_op!(IntToPtrOp, "inttoptr", inttoptr, validate_inttoptr);
define_cast_op!(AddrSpaceCastOp, "addrspacecast", addrspacecast, validate_addrspacecast);
define_cast_op!(BitcastOp, "bitcast", bitcast, validate_bitcast);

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
    fn builds_integer_width_casts() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let i32_value = dummy_value(&mut context, &i32_ty);
        let i64_value = dummy_value(&mut context, &i64_ty);
        insertion_point!(context, module.body.clone());

        zext(&mut context, &i32_value, i64_ty.clone()).expect("zext");
        sext(&mut context, &i32_value, i64_ty).expect("sext");
        trunc(&mut context, &i64_value, i32_ty).expect("trunc");

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops.iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(names, ["llvm.zext", "llvm.sext", "llvm.trunc"]);

        let zext_view = ZExtOp::from_operation(ops[0].clone()).expect("zext view");
        assert!(zext_view.operand() == i32_value);
        assert_eq!(zext_view.result().read().ty.read().display(), "i64");
        assert_eq!(
            SExtOp::from_operation(ops[1].clone()).expect("sext view").result().read().ty.read().display(),
            "i64"
        );
        assert_eq!(
            TruncOp::from_operation(ops[2].clone()).expect("trunc view").result().read().ty.read().display(),
            "i32"
        );
    }

    #[test]
    fn builds_float_and_int_float_casts() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let f64_ty = context.type_f64();
        let i32_value = dummy_value(&mut context, &i32_ty);
        let f32_value = dummy_value(&mut context, &f32_ty);
        let f64_value = dummy_value(&mut context, &f64_ty);
        insertion_point!(context, module.body.clone());

        fptrunc(&mut context, &f64_value, f32_ty.clone()).expect("fptrunc");
        fpext(&mut context, &f32_value, f64_ty.clone()).expect("fpext");
        fptosi(&mut context, &f32_value, i32_ty.clone()).expect("fptosi");
        fptoui(&mut context, &f64_value, i32_ty.clone()).expect("fptoui");
        sitofp(&mut context, &i32_value, f32_ty.clone()).expect("sitofp");
        uitofp(&mut context, &i32_value, f64_ty).expect("uitofp");

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops.iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(names, ["llvm.fptrunc", "llvm.fpext", "llvm.fptosi", "llvm.fptoui", "llvm.sitofp", "llvm.uitofp"]);
        assert_eq!(
            FPToSIOp::from_operation(ops[2].clone()).expect("fptosi view").result().read().ty.read().display(),
            "i32"
        );
        assert_eq!(
            SIToFPOp::from_operation(ops[4].clone()).expect("sitofp view").result().read().ty.read().display(),
            "f32"
        );
    }

    #[test]
    fn builds_pointer_casts_and_bitcast() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let f32_ty = context.type_f32();
        let ptr1_ty = PointerType::get(&mut context, 1);
        let ptr3_ty = PointerType::get(&mut context, 3);
        let ptr1_value = dummy_value(&mut context, &ptr1_ty);
        let ptr3_value = dummy_value(&mut context, &ptr3_ty);
        let i32_value = dummy_value(&mut context, &i32_ty);
        let i64_value = dummy_value(&mut context, &i64_ty);
        insertion_point!(context, module.body.clone());

        ptrtoint(&mut context, &ptr3_value, i64_ty.clone()).expect("ptrtoint");
        inttoptr(&mut context, &i64_value, ptr3_ty.clone()).expect("inttoptr");
        addrspacecast(&mut context, &ptr1_value, ptr3_ty).expect("addrspacecast");
        bitcast(&mut context, &i32_value, f32_ty.clone()).expect("bitcast");

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops.iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(names, ["llvm.ptrtoint", "llvm.inttoptr", "llvm.addrspacecast", "llvm.bitcast"]);

        let inttoptr_view = IntToPtrOp::from_operation(ops[1].clone()).expect("inttoptr view");
        assert_eq!(inttoptr_view.result().read().ty.read().display(), "!llvm.ptr<3>");
        let addrspace_view = AddrSpaceCastOp::from_operation(ops[2].clone()).expect("addrspacecast view");
        assert_eq!(addrspace_view.result().read().ty.read().display(), "!llvm.ptr<3>");
        assert_eq!(
            BitcastOp::from_operation(ops[3].clone()).expect("bitcast view").result().read().ty.read().display(),
            "f32"
        );

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.ptrtoint\""));
        assert!(rendered.contains("\"llvm.addrspacecast\""));
    }

    #[test]
    fn rejects_invalid_cast_types() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let f32_ty = context.type_f32();
        let f64_ty = context.type_f64();
        let ptr0_ty = PointerType::get(&mut context, 0);
        let ptr1_ty = PointerType::get(&mut context, 1);
        let i32_value = dummy_value(&mut context, &i32_ty);
        let i64_value = dummy_value(&mut context, &i64_ty);
        let f32_value = dummy_value(&mut context, &f32_ty);
        let f64_value = dummy_value(&mut context, &f64_ty);
        let ptr_value = dummy_value(&mut context, &ptr0_ty);
        insertion_point!(context, module.body.clone());

        let err = zext(&mut context, &i64_value, i32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("wider")));

        let err = trunc(&mut context, &i32_value, i64_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("narrower")));

        let err = fptrunc(&mut context, &f32_value, f64_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("narrower")));

        let err = fpext(&mut context, &f64_value, f32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("wider")));

        let err = fptosi(&mut context, &i32_value, i32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("float")));

        let err = sitofp(&mut context, &f32_value, f32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));

        let err = ptrtoint(&mut context, &i32_value, i64_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));

        let err = inttoptr(&mut context, &ptr_value, ptr0_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));

        let err = addrspacecast(&mut context, &ptr_value, &ptr0_ty).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("different address spaces")));

        let err = bitcast(&mut context, &i32_value, i64_ty).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("same bit width")));

        let err = bitcast(&mut context, &ptr_value, &ptr1_ty).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("scalar")));
    }

    #[test]
    fn cast_from_operation_validates_shape_and_name() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();

        let missing_operand = context.operation_builder("llvm.zext").result_type(i64_ty.clone()).build();
        let err = ZExtOp::from_operation(missing_operand).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 1 operands")));

        let value = dummy_value(&mut context, &i32_ty);
        let operation = context.operation_builder("llvm.zext").operand(value).result_type(i32_ty.clone()).build();
        let err = ZExtOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("wider")));

        let other = context.operation_builder("test.op").build();
        assert!(TruncOp::from_operation(other).is_err());
    }
}
