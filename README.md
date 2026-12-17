# mlirs

A small, educational MLIR-like IR framework in Rust.

`mlirs` implements the core pieces of MLIR — contexts, types, attributes, operations, regions, blocks, values, use-lists, dialects, affine maps, rewrite patterns, and a pass manager — without trying to be a complete MLIR replacement.

This crate is intended for learning and experimentation. It is not production-ready, and its API may change.

## Features

- `Own<T>` / `Ref<T>` shared ownership based on `Arc<RwLock<T>>`, with no lifetimes in IR APIs.
- Context-owned and uniqued types, attributes, and locations.
- `Operation`, `Region`, `Block`, and `Value` with use-list maintenance.
- Built-in dialects: `arith`, `func`, `scf`, `tensor`, `memref`, `linalg`, and `math`.
- Ranked tensor and memref types, function types, integer/index/f32/f64 types, and affine maps.
- `linalg.generic` with tensor results or memref destinations (including `operandSegmentSizes`).
- Generic textual parser and printer for the supported subset.
- Rewrite framework with `ReplacePattern`, `ReplacePatternRewriter`, `LoweringPattern`, `LoweringPatternRewriter`, and a `Canonicalizer`.
- `func_op!` procedural macro for building functions with a Rust-like body.

## Installation

```toml
[dependencies]
mlirs = "0.1"
```

## Quick start

```rust
use mlirs::dialects::{arith, func};
use mlirs::insertion_point;
use mlirs::ir::{Context, Module};

fn main() -> anyhow::Result<()> {
    let mut ctx = Context::new();
    ctx.register_dialect(arith::ArithDialect);
    ctx.register_dialect(func::FuncDialect);

    let module = Module::create(&mut ctx);
    let f32_ty = ctx.type_f32();

    insertion_point!(ctx, module.body.clone());
    mlirs::func_op!(
        ctx,
        fn add(a: f32_ty, b: f32_ty) -> MlirResult<f32_ty> {
            let sum = arith::addf(&mut ctx, &a, &b)?;
            func::return_(&mut ctx, [&sum])?;
            Ok(sum)
        }
    )?;

    println!("{}", module);
    Ok(())
}
```

The generated module contains a `func.func @add` with an `arith.addf` and a `func.return`.

## Examples

```bash
cargo run --example 01-control-flow
cargo run --example 02-func
cargo run --example 03-tensor-memref
cargo run --example 04-linalg
cargo run --example 05-pass
cargo run --example 06-memref-linalg
```

- `01-control-flow` — `scf.if`, `scf.for`, and function construction.
- `02-func` — building functions with `func_op!`.
- `03-tensor-memref` — tensor and memref operations.
- `04-linalg` — `linalg.matmul` and `linalg.generic`.
- `05-pass` — custom rewrite patterns and the pass manager.
- `06-memref-linalg` — buffer-semantics `linalg.generic` with a memref destination.

## Project layout

```text
src/ir/         core IR: context, types, attributes, operations, blocks, values
src/dialects/   arith, func, scf, tensor, memref, linalg, math
src/rewrite/    replace patterns and lowering patterns
src/pass/       pass manager and canonicalizer
src/codegen/    func_op! procedural macro
examples/       runnable examples
```

## Status

Implemented:

- IR construction, generic parsing/printing, and use-lists
- A subset of MLIR types and attributes
- Selected operations from several dialects
- Rewrite patterns and a sequential pass manager
- A basic canonicalizer

Not implemented:

- A complete verifier or type-checking framework
- The full MLIR parser, printer, and operation set
- Conversion/type-conversion infrastructure
- Dynamic pass pipelines, nested pass managers, and pass registration
- JIT execution

## License

MIT
