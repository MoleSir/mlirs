use crate::MlirError;
use crate::dialects::arith::{self, ArithDialect};
use crate::insertion_point;
use crate::ir::io::read::{parse_module, parse_operation};
use crate::ir::io::write::write_module;
use crate::ir::{Context, F32Type, Module};

#[test]
fn parses_documented_sample() {
    let src = r#"%t_tensor = "toy.transpose"(%tensor) {inplace = true} : (tensor<2x3xf64>) -> tensor<3x2xf64> loc("example/file/path":12:1)"#;
    let op = parse_operation(src).expect("parse operation");

    assert_eq!(op.name, "toy.transpose");
    assert_eq!(op.results.len(), 1);
    assert_eq!(op.results[0].name, "%t_tensor");
    assert_eq!(op.results[0].count, 1);
    assert_eq!(op.operands, vec!["%tensor"]);
    assert_eq!(op.attributes.len(), 1);
    assert_eq!(op.attributes[0].name, "inplace");
    assert_eq!(op.attributes[0].value, "true");
    assert_eq!(op.input_types, vec!["tensor<2x3xf64>"]);
    assert_eq!(op.result_types, vec!["tensor<3x2xf64>"]);
    assert_eq!(op.location, Some(r#"loc("example/file/path":12:1)"#));
}

#[test]
fn parses_module_with_region_and_block() {
    let src = r#"
// leading comment
"builtin.module"() ({
  ^bb0:
    %0 = "arith.addi"(%arg0, %arg1) : (i32, i32) -> i32
    "func.return"(%0) : (i32) -> ()
}) : () -> ()
"#;
    let module = parse_module(src).expect("parse module");

    assert_eq!(module.operations.len(), 1);
    let module_op = &module.operations[0];
    assert_eq!(module_op.name, "builtin.module");
    assert_eq!(module_op.regions.len(), 1);

    let region = &module_op.regions[0];
    assert_eq!(region.blocks.len(), 1);
    let block = &region.blocks[0];
    assert_eq!(block.label, Some("^bb0"));
    assert_eq!(block.operations.len(), 2);

    let addi = &block.operations[0];
    assert_eq!(addi.name, "arith.addi");
    assert_eq!(addi.results[0].name, "%0");
    assert_eq!(addi.operands, vec!["%arg0", "%arg1"]);
    assert_eq!(addi.input_types, vec!["i32", "i32"]);
    assert_eq!(addi.result_types, vec!["i32"]);
}

#[test]
fn parses_multiple_and_zero_results() {
    let src = r#"
%0:2 = "test.multi"() : () -> (i32, i64)
"test.none"() : () -> ()
"#;
    let module = parse_module(src).expect("parse module");
    assert_eq!(module.operations.len(), 2);

    let multi = &module.operations[0];
    assert_eq!(multi.results.len(), 1);
    assert_eq!(multi.results[0].name, "%0");
    assert_eq!(multi.results[0].count, 2);
    assert_eq!(multi.result_types, vec!["i32", "i64"]);

    let none = &module.operations[1];
    assert!(none.results.is_empty());
    assert!(none.result_types.is_empty());
}

#[test]
fn parses_properties_and_attributes() {
    let src = r#"%0 = "arith.addi"(%a, %b) <{overflowFlags = #arith.overflow<none>}> {tag = "x", values = [unit, true]} : (i32, i32) -> i32"#;
    let op = parse_operation(src).expect("parse operation");

    assert_eq!(op.properties, Some("<{overflowFlags = #arith.overflow<none>}>"));
    assert_eq!(op.attributes.len(), 2);
    assert_eq!(op.attributes[0].name, "tag");
    assert_eq!(op.attributes[0].value, "\"x\"");
    assert_eq!(op.attributes[1].name, "values");
    assert_eq!(op.attributes[1].value, "[unit, true]");
}

#[test]
fn parses_block_arguments() {
    let src = r#""func.func"() ({
      ^bb0(%arg0: i32, %arg1: tensor<2xf64>):
        "func.return"() : () -> ()
    }) : () -> ()"#;
    let op = parse_operation(src).expect("parse operation");
    let block = &op.regions[0].blocks[0];

    assert_eq!(block.arguments.len(), 2);
    assert_eq!(block.arguments[0].name, "%arg0");
    assert_eq!(block.arguments[0].ty, "i32");
    assert_eq!(block.arguments[1].name, "%arg1");
    assert_eq!(block.arguments[1].ty, "tensor<2xf64>");
}

#[test]
fn parses_multi_result_uses() {
    let op = parse_operation(r#""test.op"(%0#1) : (i32) -> ()"#).expect("parse operation");
    assert_eq!(op.operands, vec!["%0#1"]);
}

#[test]
fn skips_comments_and_blank_lines() {
    let src = "// a\n\n// b\n\"test.op\"() : () -> () // trailing\n";
    let module = parse_module(src).expect("parse module");
    assert_eq!(module.operations.len(), 1);
}

#[test]
fn reports_error_position() {
    let src = "\n\n\"bad.op\"( : () -> ()";
    let err = parse_module(src).unwrap_err();

    match err {
        MlirError::Parse { line, column, .. } => {
            assert!(line >= 2, "expected line >= 2, got {line}");
            assert!(column >= 1, "expected column >= 1, got {column}");
        }
        _ => panic!(""),
    }
}

#[test]
fn parses_mlir_opt_generic_output() {
    // Output of: mlir-opt --mlir-print-op-generic
    let src = r#""builtin.module"() ({
  "func.func"() <{function_type = (i32, i32) -> i32, sym_name = "f"}> ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "arith.addi"(%arg0, %arg1) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
    "func.return"(%0) : (i32) -> ()
  }) : () -> ()
}) : () -> ()
"#;
    let module = parse_module(src).expect("parse mlir-opt generic output");
    let module_op = &module.operations[0];
    let func = &module_op.regions[0].blocks[0].operations[0];

    assert_eq!(func.name, "func.func");
    assert_eq!(func.properties, Some(r#"<{function_type = (i32, i32) -> i32, sym_name = "f"}>"#));
    assert_eq!(func.regions[0].blocks[0].arguments.len(), 2);
    assert_eq!(func.regions[0].blocks[0].operations.len(), 2);
}

#[test]
fn parses_successors_and_multiple_blocks() {
    let src = r#""builtin.module"() ({
  ^bb0:
    "test.branch"(%cond)[^bb1, ^bb2] : (i1) -> ()
  ^bb1:
    "test.return"() : () -> ()
  ^bb2:
    "test.return"() : () -> ()
}) : () -> ()"#;
    let module = parse_module(src).expect("parse module");
    let region = &module.operations[0].regions[0];

    assert_eq!(region.blocks.len(), 3);
    assert_eq!(region.blocks[0].label, Some("^bb0"));
    assert_eq!(region.blocks[0].operations[0].successors, vec!["^bb1", "^bb2"]);
    assert_eq!(region.blocks[1].label, Some("^bb1"));
    assert_eq!(region.blocks[2].label, Some("^bb2"));
}

#[test]
fn parses_dialect_types_and_unknown_location() {
    let op = parse_operation(r#""test.op"() : () -> !foo.bar<i32> loc(unknown)"#).expect("parse operation");
    assert_eq!(op.result_types, vec!["!foo.bar<i32>"]);
    assert_eq!(op.location, Some("loc(unknown)"));
}

#[test]
fn parses_arrow_inside_attribute_value() {
    let op =
        parse_operation(r#""test.op"() {map = affine_map<(d0) -> (d0 + 1)>} : () -> ()"#).expect("parse operation");
    assert_eq!(op.attributes[0].name, "map");
    assert_eq!(op.attributes[0].value, "affine_map<(d0) -> (d0 + 1)>");
}

#[test]
fn parses_multiple_result_bindings() {
    let op = parse_operation(r#"%0, %1:2 = "test.op"() : () -> (i32, i64, f32)"#).expect("parse operation");

    assert_eq!(op.results.len(), 2);
    assert_eq!(op.results[0].name, "%0");
    assert_eq!(op.results[0].count, 1);
    assert_eq!(op.results[1].name, "%1");
    assert_eq!(op.results[1].count, 2);
    assert_eq!(op.result_types, vec!["i32", "i64", "f32"]);
}

#[test]
fn dumps_manually_built_module() {
    let mut context = Context::new();
    context.register_dialect(ArithDialect);

    let module = Module::create(&mut context);
    insertion_point!(context, module.body.clone());

    let f32_ty = F32Type::create(&mut context);
    let a = arith::constant(&mut context, f32_ty.clone(), 1.5).expect("constant");
    let b = arith::constant(&mut context, f32_ty, 2.5).expect("constant");
    arith::addf(&mut context, a, b).expect("addf");

    let text = module.dump();
    assert_eq!(
        text,
        r#""builtin.module"() ({
  ^bb0:
    %0 = "arith.constant"() {value = 1.5 : f32} : () -> f32
    %1 = "arith.constant"() {value = 2.5 : f32} : () -> f32
    %2 = "arith.addf"(%0, %1) : (f32, f32) -> f32
}) : () -> ()
"#
    );
    assert_eq!(write_module(&module), text);
    assert_eq!(module.to_string(), text);
    assert_eq!(module.operation.to_string(), text);

    let mut roundtrip_context = Context::new();
    let roundtrip = Module::parse(&mut roundtrip_context, &text).expect("parse dump");
    let ops = roundtrip.body.read().operations.clone();
    assert_eq!(ops.len(), 3);
    assert_eq!(ops[0].read().name, "arith.constant");
    assert_eq!(ops[1].read().name, "arith.constant");
    assert_eq!(ops[2].read().name, "arith.addf");
    assert!(ops[2].read().operands[0] == ops[0].read().results[0]);
    assert!(ops[2].read().operands[1] == ops[1].read().results[0]);
    assert_eq!(ops[2].read().results[0].read().ty.read().display(), "f32");
    assert_eq!(format!("{}", *ops[2].read()), "%0 = \"arith.addf\"(%1, %2) : (f32, f32) -> f32\n");
}

#[test]
fn dumps_multi_results_blocks_and_successors() {
    let src = r#""builtin.module"() ({
  ^bb0(%arg0: i1):
    "test.br"(%arg0)[^bb1] : (i1) -> ()
  ^bb1:
    %0:2 = "test.multi"() : () -> (i32, i64)
    "test.use"(%0#1) : (i64) -> ()
}) : () -> ()
"#;

    let mut context = Context::new();
    let module = Module::parse(&mut context, src).expect("parse module");
    let text = module.dump();
    assert_eq!(text, src);

    let mut roundtrip_context = Context::new();
    let roundtrip = Module::parse(&mut roundtrip_context, &text).expect("parse dump");
    let blocks = roundtrip.body.read().parent.read().blocks.clone();
    assert_eq!(blocks.len(), 2);

    let first = blocks[0].read().operations.clone();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].read().name, "test.br");
    assert!(first[0].read().successors[0] == blocks[1]);

    let second = blocks[1].read().operations.clone();
    assert_eq!(second.len(), 2);
    assert_eq!(second[0].read().results.len(), 2);
    assert!(second[1].read().operands[0] == second[0].read().results[1]);
}
