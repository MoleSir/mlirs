use proc_macro::TokenStream;
use proc_macro2::{Literal, TokenStream as TokenStream2};
use quote::quote;
use syn::{
    bracketed,
    parse::{Parse, ParseStream},
    parse_macro_input,
    punctuated::Punctuated,
    FnArg, Ident, ItemFn, Pat, Token,
};

struct TypeList(Punctuated<Ident, Token![,]>);

impl Parse for TypeList {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let content;
        bracketed!(content in input);
        let items = content.parse_terminated(Ident::parse, Token![,])?;
        Ok(Self(items))
    }
}

struct FuncOpArgs {
    ctx: Ident,
    inputs: TypeList,
    outputs: TypeList,
}

impl Parse for FuncOpArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ctx = input.parse()?;
        input.parse::<Token![,]>()?;
        let inputs = input.parse()?;
        input.parse::<Token![,]>()?;
        let outputs = input.parse()?;
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
        }
        Ok(Self { ctx, inputs, outputs })
    }
}

fn split_integer_type(name: &str) -> Option<(&'static str, u32)> {
    let (signedness, digits) = if let Some(digits) = name.strip_prefix("si") {
        ("Signed", digits)
    } else if let Some(digits) = name.strip_prefix("ui") {
        ("Unsigned", digits)
    } else if let Some(digits) = name.strip_prefix('i') {
        ("Signless", digits)
    } else {
        return None;
    };

    let bits = digits.parse().ok()?;
    if bits == 0 { None } else { Some((signedness, bits)) }
}

fn type_expr(ident: &Ident, ctx: &Ident) -> syn::Result<TokenStream2> {
    let name = ident.to_string();

    match name.as_str() {
        "f32" => return Ok(quote!(#ctx.type_f32())),
        "index" => return Ok(quote!(#ctx.type_index())),
        _ => {}
    }

    let (signedness, bits) = split_integer_type(&name)
        .ok_or_else(|| syn::Error::new_spanned(ident, format!("unsupported func_op type `{name}`")))?;
    let signedness = match signedness {
        "Signless" => quote!(::mlirs::ir::Signedness::Signless),
        "Signed" => quote!(::mlirs::ir::Signedness::Signed),
        "Unsigned" => quote!(::mlirs::ir::Signedness::Unsigned),
        _ => unreachable!(),
    };

    Ok(quote!(#ctx.type_integer(#signedness, #bits)))
}

fn expand(args: FuncOpArgs, item: ItemFn) -> syn::Result<TokenStream2> {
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
                    params.push(pat.ident.clone());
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

    if params.len() != args.inputs.0.len() {
        return Err(syn::Error::new_spanned(
            &item.sig,
            format!("func_op expects {} arguments, found {}", args.inputs.0.len(), params.len()),
        ));
    }

    let input_types = args
        .inputs
        .0
        .iter()
        .map(|ident| type_expr(ident, &args.ctx))
        .collect::<syn::Result<Vec<_>>>()?;
    let output_types = args
        .outputs
        .0
        .iter()
        .map(|ident| type_expr(ident, &args.ctx))
        .collect::<syn::Result<Vec<_>>>()?;

    let ctx = &args.ctx;
    let name = &item.sig.ident;
    let vis = &item.vis;
    let output = &item.sig.output;
    let attrs = &item.attrs;
    let body = &item.block;

    let bindings = params.iter().enumerate().map(|(index, ident)| {
        let index = Literal::usize_unsuffixed(index);
        quote! {
            let #ident = __mlirs_function.argument(#index)?;
        }
    });

    Ok(quote! {
        #(#attrs)*
        #vis fn #name(mut #ctx: &mut ::mlirs::ir::Context) #output {
            let __mlirs_inputs = [#(#input_types),*];
            let __mlirs_outputs = [#(#output_types),*];
            let __mlirs_function_type = ::mlirs::ir::FunctionType::get(
                &mut *#ctx,
                __mlirs_inputs,
                __mlirs_outputs,
            );
            let __mlirs_function = ::mlirs::dialects::func::func_op(
                &mut *#ctx,
                stringify!(#name),
                __mlirs_function_type,
            )?;
            ::mlirs::insertion_point!(#ctx, __mlirs_function.body.clone());
            #(#bindings)*
            #body
        }
    })
}

#[proc_macro_attribute]
pub fn func_op(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as FuncOpArgs);
    let item = parse_macro_input!(item as ItemFn);

    expand(args, item)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
