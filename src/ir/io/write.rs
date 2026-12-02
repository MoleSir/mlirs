use crate::{
    Ref,
    ir::{Attribute, Block, Module, Operation, Region, Type, UnknownLoc, Value},
};
use std::collections::{BTreeMap, HashMap};

pub fn write_module(module: &Module) -> String {
    write_operation(&module.operation)
}

pub fn write_operation(operation: &Ref<Operation>) -> String {
    let mut printer = Printer::default();
    let mut output = String::new();
    printer.write_operation(operation, &mut output, 0);
    output
}

pub fn operation_to_string(operation: &Operation) -> String {
    let mut printer = Printer::default();
    let mut output = String::new();
    printer.write_operation_data(operation, &mut output, 0);
    output
}

impl std::fmt::Display for Operation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&operation_to_string(self))
    }
}

impl std::fmt::Display for Ref<Operation> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&write_operation(self))
    }
}

#[derive(Default)]
struct Printer {
    values: HashMap<Ref<Value>, String>,
    blocks: HashMap<Ref<Block>, String>,
    next_value: usize,
    next_argument: usize,
    next_block: usize,
}

impl Printer {
    fn write_operation(&mut self, operation: &Ref<Operation>, output: &mut String, indent: usize) {
        let operation = operation.read();
        self.write_operation_data(&operation, output, indent);
    }

    fn write_operation_data(&mut self, operation: &Operation, output: &mut String, indent: usize) {
        let input_types: Vec<Ref<Type>> =
            operation.operands.iter().map(|value| value.read().ty.clone()).collect();
        let result_types: Vec<Ref<Type>> =
            operation.results.iter().map(|value| value.read().ty.clone()).collect();

        push_indent(output, indent);
        output.push_str(&self.result_binding(&operation.results));
        output.push('"');
        output.push_str(&operation.name);
        output.push('"');
        output.push('(');
        output.push_str(&self.operand_list(&operation.operands));
        output.push(')');

        if !operation.successors.is_empty() {
            output.push_str("[");
            for (index, block) in operation.successors.iter().enumerate() {
                if index != 0 {
                    output.push_str(", ");
                }
                output.push_str(&self.block_name(block));
            }
            output.push(']');
        }

        if !operation.regions.is_empty() {
            output.push_str(" (");
            for (index, region) in operation.regions.iter().enumerate() {
                if index != 0 {
                    output.push_str(", ");
                }
                self.write_region(region, output, indent);
            }
            output.push(')');
        }

        if !operation.attributes.is_empty() {
            output.push_str(" {");
            output.push_str(&format_attributes(&operation.attributes));
            output.push('}');
        }

        output.push_str(" : (");
        output.push_str(&format_types(&input_types));
        output.push_str(") -> ");
        output.push_str(&format_result_types(&result_types));

        if let Some(location) = &operation.location {
            let location = location.read();
            if location.data_ref::<UnknownLoc>().is_none() {
                output.push(' ');
                output.push_str(&location.display());
            }
        }

        output.push('\n');
    }

    fn write_region(&mut self, region: &Ref<Region>, output: &mut String, indent: usize) {
        let blocks = region.read().blocks.clone();
        for block in &blocks {
            self.block_name(block);
        }

        output.push('{');
        if !blocks.is_empty() {
            output.push('\n');
            for block in &blocks {
                self.write_block(block, output, indent + 2);
            }
            push_indent(output, indent);
        }
        output.push('}');
    }

    fn write_block(&mut self, block: &Ref<Block>, output: &mut String, indent: usize) {
        let (arguments, operations) = {
            let block = block.read();
            (block.arguments.clone(), block.operations.clone())
        };

        push_indent(output, indent);
        output.push_str(&self.block_name(block));
        if !arguments.is_empty() {
            output.push('(');
            for (index, argument) in arguments.iter().enumerate() {
                if index != 0 {
                    output.push_str(", ");
                }
                output.push_str(&self.argument_name(argument));
                output.push_str(": ");
                output.push_str(&argument.read().ty.read().display());
            }
            output.push(')');
        }
        output.push(':');
        output.push('\n');

        for operation in &operations {
            self.write_operation(operation, output, indent + 2);
        }
    }

    fn result_binding(&mut self, results: &[Ref<Value>]) -> String {
        match results.len() {
            0 => String::new(),
            1 => format!("{} = ", self.value_name(&results[0])),
            count => {
                if results.iter().any(|value| self.values.contains_key(value)) {
                    let names: Vec<String> = results.iter().map(|value| self.value_name(value)).collect();
                    format!("{} = ", names.join(", "))
                } else {
                    let base = self.next_value;
                    for (index, value) in results.iter().enumerate() {
                        self.values.insert(value.clone(), format!("%{base}#{index}"));
                    }
                    self.next_value += count;
                    format!("%{base}:{count} = ")
                }
            }
        }
    }

    fn operand_list(&mut self, operands: &[Ref<Value>]) -> String {
        operands.iter().map(|value| self.value_name(value)).collect::<Vec<_>>().join(", ")
    }

    fn value_name(&mut self, value: &Ref<Value>) -> String {
        if let Some(name) = self.values.get(value) {
            return name.clone();
        }
        let name = format!("%{}", self.next_value);
        self.next_value += 1;
        self.values.insert(value.clone(), name.clone());
        name
    }

    fn argument_name(&mut self, value: &Ref<Value>) -> String {
        if let Some(name) = self.values.get(value) {
            return name.clone();
        }
        let name = format!("%arg{}", self.next_argument);
        self.next_argument += 1;
        self.values.insert(value.clone(), name.clone());
        name
    }

    fn block_name(&mut self, block: &Ref<Block>) -> String {
        if let Some(name) = self.blocks.get(block) {
            return name.clone();
        }
        let name = format!("^bb{}", self.next_block);
        self.next_block += 1;
        self.blocks.insert(block.clone(), name.clone());
        name
    }
}

fn push_indent(output: &mut String, indent: usize) {
    for _ in 0..indent {
        output.push(' ');
    }
}

fn format_types(types: &[Ref<Type>]) -> String {
    types.iter().map(|ty| ty.read().display()).collect::<Vec<_>>().join(", ")
}

fn format_result_types(types: &[Ref<Type>]) -> String {
    if types.len() == 1 { types[0].read().display() } else { format!("({})", format_types(types)) }
}

fn format_attributes(attributes: &BTreeMap<String, Ref<Attribute>>) -> String {
    attributes
        .iter()
        .map(|(name, value)| format!("{} = {}", format_attribute_name(name), value.read().display()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_attribute_name(name: &str) -> String {
    let mut chars = name.chars();
    let valid = match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {
            chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$')
        }
        _ => false,
    };

    if valid { name.to_string() } else { format!("\"{name}\"") }
}
