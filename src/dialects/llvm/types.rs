use std::any::Any;
use crate::{IntoRef, Ref, ir::{Context, Type, TypeData}};

// ====================================================================================== //
//               PointerType
// ====================================================================================== //

pub struct PointerType {
    pub address_space: u32,
}

impl PointerType {
    pub fn new(address_space: u32) -> Self {
        Self { address_space }
    }

    pub fn get(context: &mut Context, address_space: u32) -> Ref<Type> {
        let dialect = super::LlvmDialect::dialect(context);
        context.intern_type(dialect, Self::new(address_space))
    }
}

impl TypeData for PointerType {
    fn display(&self) -> String {
        if self.address_space == 0 {
            "!llvm.ptr".to_string()
        } else {
            format!("!llvm.ptr<{}>", self.address_space)
        }
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.address_space == other.address_space)
    }
}

// ====================================================================================== //
//               Array Type
// ====================================================================================== //

pub struct ArrayType {
    pub element: Ref<Type>,
    pub size: u64,
}

impl ArrayType {
    pub fn new(element: Ref<Type>, size: u64) -> Self {
        Self { element, size }
    }

    pub fn get(context: &mut Context, element: Ref<Type>, size: u64) -> Ref<Type> {
        let dialect = super::LlvmDialect::dialect(context);
        context.intern_type(dialect, Self::new(element, size))
    }
}

impl TypeData for ArrayType {
    fn display(&self) -> String {
        format!("!llvm.array<{} x {}>", self.size, self.element.read().display())
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self.element.read().eq(&other.element.read()) && self.size == other.size)
    }
}

// ====================================================================================== //
//               Struct Type
// ====================================================================================== //

pub struct StructType {
    pub fields: Vec<Ref<Type>>,
    pub packed: bool,
}

impl StructType {
    pub fn new<I>(fields: I, packed: bool) -> Self 
    where   
        I: IntoIterator,
        I::Item: IntoRef<Type>,
    {
        let fields = fields.into_iter().map(|i| i.into_ref()).collect();
        Self { fields, packed }
    }

    pub fn get<I>(context: &mut Context, fields: I, packed: bool) -> Ref<Type> 
    where   
        I: IntoIterator,
        I::Item: IntoRef<Type>,
    {
        let dialect = super::LlvmDialect::dialect(context);
        context.intern_type(dialect, Self::new(fields, packed))
    }
}

impl TypeData for StructType {
    fn display(&self) -> String {
        let fields_str: Vec<String> = self.fields.iter().map(|t| t.read().display()).collect();
        let fields_str = fields_str.join(", ");
        let packed_str = if self.packed { "packed " } else { "" };
        format!("!llvm.struct<{}({})>", packed_str, fields_str) 
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
        .downcast_ref::<Self>()
        .is_some_and(|other| {
            if self.fields.len() != other.fields.len() {
                return false;
            }
            let fields_eq = self.fields.iter().zip(other.fields.iter())
                .all(|(t1, t2)| t1.read().eq(&t2.read()));
            fields_eq && (self.packed == other.packed)
        })
    }
}

// ====================================================================================== //
//               Void Type
// ====================================================================================== //

pub struct VoidType;

impl VoidType {
    pub fn get(context: &mut Context) -> Ref<Type> {
        let dialect = super::LlvmDialect::dialect(context);
        context.intern_type(dialect, Self)
    }
}

impl TypeData for VoidType {
    fn display(&self) -> String {
        format!("!llvm.void")
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some()
    }
}

// ====================================================================================== //
//               Function Type
// ====================================================================================== //

pub struct FunctionType {
    pub result: Ref<Type>,
    pub params: Vec<Ref<Type>>,
    pub variadic: bool,
}

impl FunctionType {
    pub fn new<I>(result: impl IntoRef<Type>, params: I, variadic: bool) -> Self 
    where   
        I: IntoIterator,
        I::Item: IntoRef<Type> 
    {
        let params = params.into_iter().map(|p| p.into_ref()).collect();
        Self { result: result.into_ref(), params, variadic }
    }

    pub fn get<I>(context: &mut Context, result: impl IntoRef<Type>, params: I, variadic: bool) -> Ref<Type>
    where   
        I: IntoIterator,
        I::Item: IntoRef<Type> 
    {
        let dialect = super::LlvmDialect::dialect(context);
        context.intern_type(dialect, Self::new(result, params, variadic))
    }
}

impl TypeData for FunctionType {
    fn display(&self) -> String {
        let mut params: Vec<String> = self.params.iter().map(|t| t.read().display()).collect();
        if self.variadic {
            params.push("...".to_string());
        }
        let params_str = params.join(", ");
        let result_str = self.result.read().display();
        format!("!llvm.func<({}) -> {}>", params_str, result_str)
    }

    fn eq(&self, other: &dyn TypeData) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| {
                if self.params.len() != other.params.len() {
                    return false;
                }
                let params_eq = self.params.iter().zip(other.params.iter())
                    .all(|(t1, t2)| t1.read().eq(&t2.read()));
                params_eq && (self.result.read().eq(&other.result.read())) && (self.variadic == other.variadic)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Context;

    #[test]
    fn pointer_type_interns_and_displays() {
        let mut context = Context::new();

        let generic = PointerType::get(&mut context, 0);
        let generic_again = PointerType::get(&mut context, 0);
        let global = PointerType::get(&mut context, 1);

        assert!(generic == generic_again);
        assert!(generic != global);
        assert_eq!(generic.read().display(), "!llvm.ptr");
        assert_eq!(global.read().display(), "!llvm.ptr<1>");
        assert_eq!(generic.read().dialect().read().namespace(), "llvm");
    }

    #[test]
    fn array_and_struct_types_intern_and_display() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let global_ptr = PointerType::get(&mut context, 1);

        let array = ArrayType::get(&mut context, i32_ty.clone(), 4);
        let array_again = ArrayType::get(&mut context, i32_ty.clone(), 4);
        let nested = ArrayType::get(&mut context, global_ptr, 2);

        assert!(array == array_again);
        assert_eq!(array.read().display(), "!llvm.array<4 x i32>");
        assert_eq!(nested.read().display(), "!llvm.array<2 x !llvm.ptr<1>>");

        let plain = StructType::get(&mut context, [&i32_ty, &f32_ty], false);
        let plain_again = StructType::get(&mut context, [&i32_ty, &f32_ty], false);
        let packed = StructType::get(&mut context, [&i32_ty, &f32_ty], true);
        let empty = StructType::get(&mut context, Vec::<Ref<Type>>::new(), false);

        assert!(plain == plain_again);
        assert!(plain != packed);
        assert_eq!(plain.read().display(), "!llvm.struct<(i32, f32)>");
        assert_eq!(packed.read().display(), "!llvm.struct<packed (i32, f32)>");
        assert_eq!(empty.read().display(), "!llvm.struct<()>");
    }

    #[test]
    fn void_and_function_types_intern_and_display() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let void_a = VoidType::get(&mut context);
        let void_b = VoidType::get(&mut context);

        assert!(void_a == void_b);
        assert_eq!(void_a.read().display(), "!llvm.void");

        let fixed = FunctionType::get(&mut context, &void_a, [&i32_ty], false);
        let fixed_again = FunctionType::get(&mut context, &void_a, [&i32_ty], false);
        let variadic = FunctionType::get(&mut context, &void_a, [&i32_ty], true);
        let result = FunctionType::get(&mut context, &i32_ty, [&i32_ty], false);

        assert!(fixed == fixed_again);
        assert!(fixed != variadic);
        assert_eq!(fixed.read().display(), "!llvm.func<(i32) -> !llvm.void>");
        assert_eq!(variadic.read().display(), "!llvm.func<(i32, ...) -> !llvm.void>");
        assert_eq!(result.read().display(), "!llvm.func<(i32) -> i32>");
    }

    #[test]
    fn compound_type_equality_checks_lengths_and_flags() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let void_ty = VoidType::get(&mut context);

        let one_field = StructType::get(&mut context, [&i32_ty], false);
        let two_fields = StructType::get(&mut context, [&i32_ty, &f32_ty], false);
        assert!(!one_field.read().eq(&two_fields.read()));

        let fixed = FunctionType::get(&mut context, &void_ty, [&i32_ty], false);
        let variadic = FunctionType::get(&mut context, &void_ty, [&i32_ty], true);
        let two_params = FunctionType::get(&mut context, &void_ty, [&i32_ty, &f32_ty], false);

        assert!(!fixed.read().eq(&variadic.read()));
        assert!(!fixed.read().eq(&two_params.read()));
    }

    #[test]
    fn structural_equality_does_not_depend_on_ref_identity() {
        let mut context_a = Context::new();
        let mut context_b = Context::new();

        let ptr_a = PointerType::get(&mut context_a, 1);
        let ptr_b = PointerType::get(&mut context_b, 1);
        let array_a = ArrayType::get(&mut context_a, ptr_a.clone(), 4);
        let array_b = ArrayType::get(&mut context_b, ptr_b.clone(), 4);

        assert!(ptr_a != ptr_b);
        assert!(ptr_a.read().eq(&ptr_b.read()));
        assert!(array_a != array_b);
        assert!(array_a.read().eq(&array_b.read()));
    }

    #[test]
    fn different_type_kinds_are_not_equal() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let ptr = PointerType::get(&mut context, 0);
        let array = ArrayType::get(&mut context, i32_ty, 1);
        let void = VoidType::get(&mut context);

        assert!(!ptr.read().eq(&array.read()));
        assert!(!ptr.read().eq(&void.read()));
        assert!(!array.read().eq(&void.read()));
    }
}