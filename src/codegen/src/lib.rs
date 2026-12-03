use proc_macro::TokenStream;
use proc_macro2::{Literal, TokenStream as TokenStream2};
use quote::quote;
use syn::{
    parse::{Parse, ParseStream},
    parse_macro_input,
    FnArg, Ident, ItemFn, Pat, Token,
};

fn inline_type_expr(ty: &syn::Type) -> syn::Result<TokenStream2> {
    match ty {
        syn::Type::Path(path) if path.qself.is_none() && path.path.get_ident().is_some() => {
            Ok(quote!(#ty.clone()))
        }
        _ => Err(syn::Error::new_spanned(ty, "func_op type must be a simple identifier")),
    }
}

fn inline_output_types(output: &syn::ReturnType) -> syn::Result<Vec<&syn::Type>> {
    match output {
        syn::ReturnType::Default => Ok(Vec::new()),
        syn::ReturnType::Type(_, ty) => match &**ty {
            syn::Type::Tuple(tuple) if tuple.elems.is_empty() => Ok(Vec::new()),
            syn::Type::Path(path) => {
                let segment = path
                    .path
                    .segments
                    .last()
                    .ok_or_else(|| syn::Error::new_spanned(ty, "expected MlirResult<...> return type"))?;
                if segment.ident != "MlirResult" {
                    return Err(syn::Error::new_spanned(ty, "expected MlirResult<...> return type"));
                }

                let args = match &segment.arguments {
                    syn::PathArguments::AngleBracketed(args) => args,
                    _ => return Err(syn::Error::new_spanned(ty, "expected MlirResult<...> return type")),
                };
                let inner = args
                    .args
                    .iter()
                    .find_map(|arg| match arg {
                        syn::GenericArgument::Type(ty) => Some(ty),
                        _ => None,
                    })
                    .ok_or_else(|| syn::Error::new_spanned(ty, "expected MlirResult<...> return type"))?;

                match inner {
                    syn::Type::Tuple(tuple) if tuple.elems.is_empty() => Ok(Vec::new()),
                    syn::Type::Tuple(tuple) => Ok(tuple.elems.iter().collect()),
                    other => Ok(vec![other]),
                }
            }
            _ => Err(syn::Error::new_spanned(ty, "expected MlirResult<...> return type")),
        },
    }
}

struct FuncInlineInput {
    ctx: Ident,
    item: ItemFn,
}

impl Parse for FuncInlineInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ctx = input.parse()?;
        input.parse::<Token![,]>()?;
        let item = input.parse()?;
        Ok(Self { ctx, item })
    }
}

fn expand_inline(input: FuncInlineInput) -> syn::Result<TokenStream2> {
    let FuncInlineInput { ctx, item } = input;

    if item.sig.constness.is_some()
        || item.sig.asyncness.is_some()
        || matches!(item.sig.safety, syn::Safety::Unsafe(_))
        || item.sig.abi.is_some()
    {
        return Err(syn::Error::new_spanned(&item.sig, "func_op only supports plain functions"));
    }

    if !item.sig.generics.params.is_empty() || item.sig.generics.where_clause.is_some() {
        return Err(syn::Error::new_spanned(&item.sig.generics, "func_op does not support generics"));
    }

    let mut params = Vec::new();
    for input in &item.sig.inputs {
        match input {
            FnArg::Typed(pat_type) => match &*pat_type.pat {
                Pat::Ident(pat) if pat.by_ref.is_none() && pat.subpat.is_none() => {
                    params.push((pat.ident.clone(), &*pat_type.ty));
                }
                _ => {
                    return Err(syn::Error::new_spanned(pat_type, "func_op parameters must be identifiers"));
                }
            },
            FnArg::Receiver(_) => {
                return Err(syn::Error::new_spanned(input, "func_op cannot be used on a method"));
            }
        }
    }

    let input_types = params
        .iter()
        .map(|(_, ty)| inline_type_expr(ty))
        .collect::<syn::Result<Vec<_>>>()?;
    let output_types = inline_output_types(&item.sig.output)?
        .into_iter()
        .map(inline_type_expr)
        .collect::<syn::Result<Vec<_>>>()?;

    let param_names = params.iter().map(|(ident, _)| ident);
    let indices = (0..params.len()).map(Literal::usize_unsuffixed);
    let name = &item.sig.ident;
    let body = &item.block;

    Ok(quote! {
        {
            let __mlirs_inputs: ::std::vec::Vec<::mlirs::Ref<::mlirs::ir::Type>> =
                ::std::vec![#(#input_types),*];
            let __mlirs_outputs: ::std::vec::Vec<::mlirs::Ref<::mlirs::ir::Type>> =
                ::std::vec![#(#output_types),*];
            let __mlirs_function_type = ::mlirs::ir::FunctionType::get(
                &mut #ctx,
                __mlirs_inputs,
                __mlirs_outputs,
            );
            let __mlirs_function = ::mlirs::dialects::func::func_op(
                &mut #ctx,
                stringify!(#name),
                __mlirs_function_type,
            )?;
            let __mlirs_body: ::mlirs::MlirResult<_> = {
                ::mlirs::insertion_point!(#ctx, __mlirs_function.body.clone());
                #(let #param_names = __mlirs_function.argument(#indices)?;)*
                #body
            };
            __mlirs_body.map(|_| __mlirs_function)
        }
    })
}

#[proc_macro]
pub fn func_op(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as FuncInlineInput);

    expand_inline(input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
