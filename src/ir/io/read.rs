//! Parser for the **generic** MLIR assembly form.
//!
//! Supported shape (quoted op names only):
//!
//! ```text
//! %0 = "dialect.op"(%a, %b) [^bb0] <{...}> ({ ... }) {attrs} : (i32, i32) -> i32 loc(...)
//! ```
//!
//! The parser produces the borrowed syntax AST in [`model`]. It does not
//! resolve types/attributes or build IR objects; that is the lowering step.
//!
//! Custom assembly syntax (`module { ... }`, `arith.addi %a, %b : i32`) is not
//! handled here; it needs the registered op definition's custom parser.

use nom::branch::alt;
use nom::bytes::complete::{tag, take_while, take_while1};
use nom::character::complete::{char, digit1, multispace0, not_line_ending};
use nom::combinator::{map, map_res, opt, recognize};
use nom::error::{VerboseError, VerboseErrorKind, context};
use nom::multi::{separated_list0, separated_list1};
use nom::sequence::{delimited, pair, preceded, terminated, tuple};
use nom::{Err, IResult};

use crate::error::{MlirError, MlirResult};
use crate::ir::io;

pub type NomResult<'a, O> = IResult<&'a str, O, VerboseError<&'a str>>;

//============================================================================//
// Entry points
//============================================================================//

/// Parse a whole source file: a sequence of generic operations (usually one
/// top-level `"builtin.module"`).
pub fn parse_module(source: &str) -> MlirResult<io::Module<'_>> {
    match module(source) {
        Ok(("", module)) => Ok(module),
        Ok((rest, _)) => Err(parse_error_at(source, rest, "unexpected trailing input")),
        Err(err) => Err(convert_nom_error(source, err)),
    }
}

/// Parse a single generic operation, requiring the whole input to be consumed.
pub fn parse_operation(source: &str) -> MlirResult<io::Operation<'_>> {
    match operation(source) {
        Ok((rest, op)) => match trivia(rest) {
            Ok(("", _)) => Ok(op),
            Ok((rest, _)) => Err(parse_error_at(source, rest, "unexpected trailing input")),
            Err(err) => Err(convert_nom_error(source, err)),
        },
        Err(err) => Err(convert_nom_error(source, err)),
    }
}

//============================================================================//
// Whitespace and comments
//============================================================================//

fn trivia(input: &str) -> NomResult<'_, ()> {
    let mut rest = input;
    loop {
        let (next, _) = multispace0(rest)?;
        let (next, comment) = opt(preceded(tag("//"), not_line_ending))(next)?;
        if comment.is_none() {
            return Ok((next, ()));
        }
        rest = next;
    }
}

fn ws<'a, O, F>(inner: F) -> impl FnMut(&'a str) -> NomResult<'a, O>
where
    F: FnMut(&'a str) -> NomResult<'a, O>,
{
    delimited(trivia, inner, trivia)
}

//============================================================================//
// Lexical helpers
//============================================================================//

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$'
}

fn is_ssa_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.'
}

fn identifier(input: &str) -> NomResult<'_, &str> {
    context("identifier", |input| recognize(pair(take_while1(is_ident_start), take_while(is_ident_cont)))(input))(input)
}

fn quoted_ident(input: &str) -> NomResult<'_, &str> {
    delimited(char('"'), take_while1(|c: char| c != '"'), char('"'))(input)
}

fn ssa_binding_name(input: &str) -> NomResult<'_, &str> {
    recognize(preceded(char('%'), take_while1(is_ssa_cont)))(input)
}

/// `%name` or `%name#0` (the latter only appears in uses).
fn ssa_value(input: &str) -> NomResult<'_, &str> {
    recognize(pair(ssa_binding_name, opt(pair(char('#'), digit1))))(input)
}

fn block_label(input: &str) -> NomResult<'_, &str> {
    recognize(preceded(char('^'), take_while1(is_ssa_cont)))(input)
}

fn decimal_u32(input: &str) -> NomResult<'_, u32> {
    map_res(digit1, |s: &str| s.parse::<u32>())(input)
}

//============================================================================//
// Delimiter scanning
//============================================================================//

fn err_unbalanced<'a, O>(input: &'a str) -> NomResult<'a, O> {
    Err(Err::Error(VerboseError {
        errors: vec![(input, VerboseErrorKind::Context("unbalanced delimiters"))],
    }))
}

fn err_expected<'a, O>(input: &'a str, message: &'static str) -> NomResult<'a, O> {
    Err(Err::Error(VerboseError { errors: vec![(input, VerboseErrorKind::Context(message))] }))
}

/// Consume one balanced delimiter group, starting at the opening delimiter.
/// Handles `<...>`, `(...)`, `[...]`, `{...}`, nested mixed groups, strings,
/// and the `->` arrow (whose `>` is not a closing delimiter).
fn balanced_group(input: &str) -> NomResult<'_, &str> {
    let mut chars = input.char_indices();
    let (_, first) = match chars.next() {
        Some(item) => item,
        None => return err_unbalanced(input),
    };

    let expected = match first {
        '<' => '>',
        '(' => ')',
        '[' => ']',
        '{' => '}',
        _ => return err_unbalanced(input),
    };

    let mut stack = vec![expected];
    let mut in_string = false;
    let mut escaped = false;
    let mut previous = Some(first);

    for (index, c) in chars {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            previous = Some(c);
            continue;
        }

        match c {
            '"' => in_string = true,
            '<' => stack.push('>'),
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            '>' if previous == Some('-') => {
                // `->` arrow, not a closing angle bracket.
            }
            '>' | ')' | ']' | '}' => {
                if stack.last() == Some(&c) {
                    stack.pop();
                    if stack.is_empty() {
                        let end = index + c.len_utf8();
                        return Ok((&input[end..], &input[..end]));
                    }
                } else {
                    return err_unbalanced(&input[index..]);
                }
            }
            _ => {}
        }
        previous = Some(c);
    }

    err_unbalanced(input)
}

fn balanced_angle(input: &str) -> NomResult<'_, &str> {
    if input.starts_with('<') { balanced_group(input) } else { err_unbalanced(input) }
}

fn balanced_paren(input: &str) -> NomResult<'_, &str> {
    if input.starts_with('(') { balanced_group(input) } else { err_unbalanced(input) }
}

/// Scan a raw attribute value up to the next top-level `,` or `}`.
fn raw_attribute_value(input: &str) -> NomResult<'_, &str> {
    let mut stack: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    let mut previous: Option<char> = None;
    let mut end = input.len();

    for (index, c) in input.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            previous = Some(c);
            continue;
        }

        match c {
            '"' => in_string = true,
            '<' => stack.push('>'),
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            '>' if previous == Some('-') => {
                // `->` arrow.
            }
            '>' | ')' | ']' => {
                if stack.last() == Some(&c) {
                    stack.pop();
                } else {
                    return err_unbalanced(&input[index..]);
                }
            }
            '}' => {
                if stack.last() == Some(&'}') {
                    stack.pop();
                } else if stack.is_empty() {
                    end = index;
                    break;
                } else {
                    return err_unbalanced(&input[index..]);
                }
            }
            ',' if stack.is_empty() => {
                end = index;
                break;
            }
            _ => {}
        }
        previous = Some(c);
    }

    if in_string || !stack.is_empty() {
        return err_unbalanced(input);
    }

    let value = input[..end].trim_end();
    if value.is_empty() {
        return err_unbalanced(input);
    }
    let end = value.len();
    Ok((&input[end..], &input[..end]))
}

//============================================================================//
// Types and type lists
//============================================================================//

fn type_token(input: &str) -> NomResult<'_, &str> {
    context("type", |input| {
        alt((
            recognize(pair(char('!'), pair(identifier, opt(balanced_angle)))),
            recognize(pair(identifier, opt(balanced_angle))),
        ))(input)
    })(input)
}

fn type_list(input: &str) -> NomResult<'_, Vec<&str>> {
    delimited(ws(char('(')), separated_list0(ws(char(',')), ws(type_token)), ws(char(')')))(input)
}

fn result_types(input: &str) -> NomResult<'_, Vec<&str>> {
    alt((type_list, map(ws(type_token), |ty| vec![ty])))(input)
}

//============================================================================//
// Attributes
//============================================================================//

fn attr_name(input: &str) -> NomResult<'_, &str> {
    alt((quoted_ident, identifier))(input)
}

fn named_attribute(input: &str) -> NomResult<'_, io::NamedAttribute<'_>> {
    let (input, name) = ws(attr_name)(input)?;
    let (input, _) = ws(char('='))(input)?;
    let (input, value) = ws(raw_attribute_value)(input)?;
    Ok((input, io::NamedAttribute { name, value }))
}

fn attribute_dict(input: &str) -> NomResult<'_, Vec<io::NamedAttribute<'_>>> {
    delimited(ws(char('{')), separated_list0(ws(char(',')), named_attribute), ws(char('}')))(input)
}

//============================================================================//
// Locations
//============================================================================//

fn location(input: &str) -> NomResult<'_, &str> {
    recognize(tuple((tag("loc"), ws(balanced_paren))))(input)
}

//============================================================================//
// Operations
//============================================================================//

fn result_binding(input: &str) -> NomResult<'_, io::ResultBinding<'_>> {
    let (input, name) = ws(ssa_binding_name)(input)?;
    let (input, count) = opt(preceded(ws(char(':')), ws(decimal_u32)))(input)?;
    Ok((input, io::ResultBinding { name, count: count.unwrap_or(1) }))
}

fn result_list(input: &str) -> NomResult<'_, Vec<io::ResultBinding<'_>>> {
    separated_list1(ws(char(',')), result_binding)(input)
}

fn operand_list(input: &str) -> NomResult<'_, Vec<&str>> {
    delimited(ws(char('(')), separated_list0(ws(char(',')), ws(ssa_value)), ws(char(')')))(input)
}

fn successor_list(input: &str) -> NomResult<'_, Vec<&str>> {
    delimited(ws(char('[')), separated_list0(ws(char(',')), ws(block_label)), ws(char(']')))(input)
}

fn properties(input: &str) -> NomResult<'_, &str> {
    balanced_angle(input)
}

fn region_list(input: &str) -> NomResult<'_, Vec<io::Region<'_>>> {
    delimited(ws(char('(')), separated_list0(ws(char(',')), ws(region)), ws(char(')')))(input)
}

fn operation(input: &str) -> NomResult<'_, io::Operation<'_>> {
    context("operation", |input| {
        // Optional result binding: `%0 =`, `%0:2 =`, `%0, %1 =`.
        let (input, results) = opt(terminated(result_list, ws(char('='))))(input)?;
        let (input, _) = trivia(input)?;

        let (input, name) = ws(quoted_ident)(input)?;
        let (input, operands) = ws(operand_list)(input)?;
        let (input, successors) = opt(ws(successor_list))(input)?;
        let (input, properties) = opt(ws(properties))(input)?;
        let (input, regions) = opt(ws(region_list))(input)?;
        let (input, attributes) = opt(ws(attribute_dict))(input)?;

        let (input, _) = ws(char(':'))(input)?;
        let (input, input_types) = ws(type_list)(input)?;
        let (input, _) = ws(tag("->"))(input)?;
        let (input, result_types) = ws(result_types)(input)?;
        let (input, location) = opt(ws(location))(input)?;

        Ok((
            input,
            io::Operation {
                results: results.unwrap_or_default(),
                name,
                operands,
                successors: successors.unwrap_or_default(),
                properties,
                regions: regions.unwrap_or_default(),
                attributes: attributes.unwrap_or_default(),
                input_types,
                result_types,
                location,
            },
        ))
    })(input)
}

fn operations_until_block(input: &str) -> NomResult<'_, Vec<io::Operation<'_>>> {
    let mut operations = Vec::new();
    let mut rest = input;

    loop {
        let (input, _) = trivia(rest)?;
        if input.is_empty() || input.starts_with('}') || input.starts_with('^') {
            return Ok((input, operations));
        }

        let (input, op) = operation(input)?;
        operations.push(op);
        rest = input;
    }
}

fn top_level_operations(input: &str) -> NomResult<'_, Vec<io::Operation<'_>>> {
    let mut operations = Vec::new();
    let mut rest = input;

    loop {
        let (input, _) = trivia(rest)?;
        if input.is_empty() {
            return Ok((input, operations));
        }

        let (input, op) = operation(input)?;
        operations.push(op);
        rest = input;
    }
}

//============================================================================//
// Regions and blocks
//============================================================================//

fn block_argument(input: &str) -> NomResult<'_, io::BlockArgument<'_>> {
    let (input, name) = ws(ssa_binding_name)(input)?;
    let (input, _) = ws(char(':'))(input)?;
    let (input, ty) = ws(type_token)(input)?;
    Ok((input, io::BlockArgument { name, ty }))
}

fn block_header(input: &str) -> NomResult<'_, (&str, Vec<io::BlockArgument<'_>>)> {
    let (input, label) = ws(block_label)(input)?;
    let (input, arguments) =
        opt(delimited(ws(char('(')), separated_list0(ws(char(',')), block_argument), ws(char(')'))))(input)?;
    let (input, _) = ws(char(':'))(input)?;
    Ok((input, (label, arguments.unwrap_or_default())))
}

fn region(input: &str) -> NomResult<'_, io::Region<'_>> {
    let (mut input, _) = ws(char('{'))(input)?;
    let mut blocks = Vec::new();

    loop {
        let (input_after_trivia, _) = trivia(input)?;
        if input_after_trivia.starts_with('}') {
            let (input_after_brace, _) = char('}')(input_after_trivia)?;
            return Ok((input_after_brace, io::Region { blocks }));
        }

        let (input_after_header, header) = opt(block_header)(input_after_trivia)?;
        let (input_after_ops, operations) = operations_until_block(input_after_header)?;

        let (label, arguments) = match header {
            Some((label, arguments)) => (Some(label), arguments),
            None => (None, Vec::new()),
        };

        blocks.push(io::Block { label, arguments, operations });

        let (input_after_ops_trivia, _) = trivia(input_after_ops)?;
        if input_after_ops_trivia.starts_with('^') || input_after_ops_trivia.starts_with('}') {
            input = input_after_ops_trivia;
        } else {
            return err_expected(input_after_ops_trivia, "expected a block label or `}`");
        }
    }
}

//============================================================================//
// Top level
//============================================================================//

pub fn module(input: &str) -> NomResult<'_, io::Module<'_>> {
    let (input, operations) = top_level_operations(input)?;
    Ok((input, io::Module { operations }))
}

//============================================================================//
// Errors
//============================================================================//

fn parse_error_at(source: &str, rest: &str, message: impl Into<String>) -> MlirError {
    let offset = source.len().saturating_sub(rest.len());
    let (line, column) = line_column(source, offset);
    MlirError::Parse { message: message.into(), line, column }
}

fn line_column(source: &str, offset: usize) -> (usize, usize) {
    let mut line = 1;
    let mut column = 1;
    for c in source[..offset].chars() {
        if c == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

fn convert_nom_error(source: &str, err: Err<VerboseError<&str>>) -> MlirError {
    let verbose = match err {
        Err::Error(e) | Err::Failure(e) => e,
        Err::Incomplete(_) => return parse_error_at(source, "", "incomplete input"),
    };

    let failing = verbose.errors.first().map(|(input, _)| *input).unwrap_or(source);

    let mut parts = Vec::new();
    for (_, kind) in verbose.errors.iter().rev() {
        match kind {
            VerboseErrorKind::Context(context) => parts.push((*context).to_string()),
            VerboseErrorKind::Char(c) => parts.push(format!("unexpected `{c}`")),
            _ => {}
        }
    }
    if parts.is_empty() {
        parts.push("invalid syntax".to_string());
    }

    parse_error_at(source, failing, parts.join(": "))
}
