use crate::algorithms::{
    OptimizationParams, predict_argmax, predict_shortest_path_linebreaks_constrained,
    validate_optimization_params,
};
use crate::model::LoadedModel;
use crate::processors::base::ContentRegion;
use crate::processors::get_processor;
use anyhow::Result;
use candle_core::Tensor;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakAlgorithm {
    Optimal,
    Argmax,
}

pub fn validate_algorithm(algorithm: &str) -> Result<BreakAlgorithm> {
    match algorithm {
        "optimal" | "shortest-path" => Ok(BreakAlgorithm::Optimal),
        "argmax" => Ok(BreakAlgorithm::Argmax),
        _ => anyhow::bail!(
            "Unsupported line-breaking algorithm: {:?} (expected \"optimal\", \"shortest-path\", or \"argmax\")",
            algorithm
        ),
    }
}

pub struct TokenPrediction {
    pub token: String,
    pub label: String,
    pub class_id: usize,
}

fn predict_encoding_tiled(
    loaded: &LoadedModel,
    token_ids: &[u32],
    max_length: usize,
    overlap: usize,
) -> Result<Vec<Vec<f32>>> {
    let total_tokens = token_ids.len();

    if total_tokens == 0 {
        return Ok(Vec::new());
    }

    let num_labels = loaded.num_labels;
    let mut accumulated_logits = vec![vec![0.0f32; num_labels]; total_tokens];
    let mut counts = vec![0usize; total_tokens];

    let stride = if max_length > overlap {
        max_length - overlap
    } else {
        (max_length / 2).max(1)
    };

    let mut start = 0;
    while start < total_tokens {
        let end = (start + max_length).min(total_tokens);
        let slice_ids = &token_ids[start..end];
        let slice_len = slice_ids.len();

        let input_ids = Tensor::from_slice(slice_ids, (1, slice_len), &loaded.device)?;
        let token_type_ids =
            Tensor::zeros((1, slice_len), candle_core::DType::U32, &loaded.device)?;

        let slice_logits = loaded.model.forward(&input_ids, &token_type_ids)?;
        let slice_logits = slice_logits.squeeze(0)?; // [slice_len, num_labels]
        let logits_vec: Vec<Vec<f32>> = slice_logits.to_vec2()?;

        for (i, logits) in logits_vec.iter().enumerate() {
            let global_idx = start + i;
            for (c, &v) in logits.iter().take(num_labels).enumerate() {
                accumulated_logits[global_idx][c] += v;
            }
            counts[global_idx] += 1;
        }

        if end == total_tokens {
            break;
        }
        start += stride;
    }

    for (logits, &count) in accumulated_logits.iter_mut().zip(counts.iter()) {
        if count > 1 {
            let inv = 1.0 / (count as f32);
            for val in logits.iter_mut() {
                *val *= inv;
            }
        }
    }

    Ok(accumulated_logits)
}

pub fn predict_tokens_tiled(
    loaded: &LoadedModel,
    text: &str,
    max_length: usize,
    overlap: usize,
) -> Result<Vec<Vec<f32>>> {
    let encoding = loaded
        .tokenizer
        .encode(text, true)
        .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;

    predict_encoding_tiled(loaded, encoding.get_ids(), max_length, overlap)
}

fn tiling_params(loaded: &LoadedModel) -> (usize, usize) {
    let max_len = loaded.max_position_embeddings.max(16);
    let overlap = (max_len / 8).min(64);
    (max_len, overlap)
}

pub fn predict_tokens(loaded: &LoadedModel, text: &str) -> Result<Vec<TokenPrediction>> {
    let encoding = loaded
        .tokenizer
        .encode(text, true)
        .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;

    let (max_len, overlap) = tiling_params(loaded);
    let logits = predict_encoding_tiled(loaded, encoding.get_ids(), max_len, overlap)?;

    let tokens = encoding.get_tokens();
    let preds = predict_argmax(&logits);

    let mut results = Vec::with_capacity(tokens.len());
    for (token, &p) in tokens.iter().zip(preds.iter()) {
        let label = loaded
            .id2label
            .get(&p)
            .cloned()
            .unwrap_or_else(|| format!("class-{}", p));
        results.push(TokenPrediction {
            token: token.clone(),
            label,
            class_id: p,
        });
    }

    Ok(results)
}

fn ends_with_unescaped_percent(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.last() != Some(&b'%') {
        return false;
    }
    let mut backslashes = 0usize;
    let mut i = bytes.len().saturating_sub(1);
    while i > 0 && bytes[i - 1] == b'\\' {
        backslashes += 1;
        i -= 1;
    }
    backslashes.is_multiple_of(2)
}

/// Flatten a multi-line prose paragraph into a single line, returning the
/// flattened string and mapped unbreakable byte spans.
fn flatten_paragraph(
    text: &str,
    unbreakable_spans: &[(usize, usize)],
    latex_mode: bool,
    strip_blockquote_prefix: bool,
) -> (String, Vec<(usize, usize)>) {
    let bytes = text.as_bytes();
    let mut orig_to_flat = vec![0usize; bytes.len() + 1];
    let mut flat = String::with_capacity(text.len());

    let mut pos = 0usize;
    let mut line_idx = 0usize;

    while pos <= bytes.len() {
        let line_start = pos;
        let mut line_end = line_start;
        while line_end < bytes.len() && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let next_pos = if line_end < bytes.len() {
            line_end + 1
        } else {
            bytes.len() + 1
        };

        // Trim leading spaces/tabs on continuation lines and trailing spaces/tabs/CR on all lines.
        let mut content_start = line_start;
        if line_idx > 0 {
            while content_start < line_end
                && (bytes[content_start] == b' ' || bytes[content_start] == b'\t')
            {
                orig_to_flat[content_start] = flat.len();
                content_start += 1;
            }
            if strip_blockquote_prefix {
                while content_start < line_end && bytes[content_start] == b'>' {
                    orig_to_flat[content_start] = flat.len();
                    content_start += 1;
                    while content_start < line_end
                        && (bytes[content_start] == b' ' || bytes[content_start] == b'\t')
                    {
                        orig_to_flat[content_start] = flat.len();
                        content_start += 1;
                    }
                }
            }
        }
        let mut content_end = line_end;
        while content_end > content_start
            && (bytes[content_end - 1] == b' '
                || bytes[content_end - 1] == b'\t'
                || bytes[content_end - 1] == b'\r')
        {
            content_end -= 1;
        }

        if content_start < content_end {
            if !flat.is_empty() {
                if latex_mode && ends_with_unescaped_percent(&flat) {
                    flat.pop();
                } else {
                    flat.push(' ');
                }
            }

            let base_flat = flat.len();
            flat.push_str(&text[content_start..content_end]);
            for (offset, slot) in orig_to_flat[content_start..content_end]
                .iter_mut()
                .enumerate()
            {
                *slot = base_flat + offset;
            }
        }

        let after_flat = flat.len();
        orig_to_flat[content_end..=line_end.min(bytes.len())].fill(after_flat);

        pos = next_pos;
        line_idx += 1;
    }

    let mapped_spans = unbreakable_spans
        .iter()
        .filter_map(|&(s, e)| {
            let fs = orig_to_flat[s.min(bytes.len())];
            let fe = orig_to_flat[e.min(bytes.len())];
            if fs < fe { Some((fs, fe)) } else { None }
        })
        .collect();

    (flat, mapped_spans)
}

/// Replace unescaped `\%` with `[percent]` for LaTeX model input and remap byte spans.
fn encode_latex_percent(text: &str, spans: &[(usize, usize)]) -> (String, Vec<(usize, usize)>) {
    let bytes = text.as_bytes();
    let mut map = vec![0usize; bytes.len() + 1];
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'\\' {
            let mut j = i;
            while j < bytes.len() && bytes[j] == b'\\' {
                j += 1;
            }
            let backslashes = j - i;
            if j < bytes.len() && bytes[j] == b'%' && backslashes % 2 == 1 {
                for m in 0..(backslashes - 1) {
                    map[i + m] = out.len();
                    out.push('\\');
                }
                map[j - 1] = out.len();
                out.push_str("[percent]");
                map[j] = out.len();
                i = j + 1;
            } else {
                for m in 0..backslashes {
                    map[i + m] = out.len();
                    out.push('\\');
                }
                i = j;
            }
        } else {
            map[i] = out.len();
            let ch = text[i..].chars().next().unwrap();
            let ch_len = ch.len_utf8();
            out.push(ch);
            for k in 1..ch_len {
                map[i + k] = out.len();
            }
            i += ch_len;
        }
    }
    map[bytes.len()] = out.len();

    let mapped = spans
        .iter()
        .filter_map(|&(s, e)| {
            let ms = map[s.min(bytes.len())];
            let me = map[e.min(bytes.len())];
            if ms < me { Some((ms, me)) } else { None }
        })
        .collect();

    (out, mapped)
}

fn trim_trailing_line_ws(buf: &mut String) {
    while buf.ends_with(' ') || buf.ends_with('\t') {
        buf.pop();
    }
}

/// Format one prose region, keeping unbreakable spans intact and trimming trailing spaces.
pub fn format_region(
    loaded: &LoadedModel,
    region: &ContentRegion,
    algorithm: &str,
    params: &OptimizationParams,
) -> Result<String> {
    let algo = validate_algorithm(algorithm)?;
    validate_optimization_params(params)?;
    let line_ending = if region.text.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    format_region_with_line_ending(loaded, region, algo, params, line_ending)
}

fn format_region_with_line_ending(
    loaded: &LoadedModel,
    region: &ContentRegion,
    algorithm: BreakAlgorithm,
    params: &OptimizationParams,
    line_ending: &str,
) -> Result<String> {
    let strip_blockquote_prefix = !region.latex_mode && region.continuation_prefix.contains('>');
    let (flat_text, flat_spans) = flatten_paragraph(
        &region.text,
        &region.unbreakable_spans,
        region.latex_mode,
        strip_blockquote_prefix,
    );

    if flat_text.trim().is_empty() {
        return Ok(region.text.clone());
    }

    let (model_input, model_spans) = if region.latex_mode {
        encode_latex_percent(&flat_text, &flat_spans)
    } else {
        (flat_text, flat_spans)
    };

    let encoding = loaded
        .tokenizer
        .encode(model_input.as_str(), true)
        .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;

    let tokens = encoding.get_tokens();
    let total_tokens = tokens.len();
    if total_tokens <= 2 {
        let out = if region.latex_mode {
            model_input.replace("[percent]", "\\%")
        } else {
            model_input
        };
        return Ok(out);
    }

    let offsets = encoding.get_offsets();
    let (max_len, overlap) = tiling_params(loaded);
    let logits = predict_encoding_tiled(loaded, encoding.get_ids(), max_len, overlap)?;

    // Forbid breaks:
    // - at [CLS] (0) or the first real token,
    // - outside whitespace boundaries between tokens,
    // - inside unbreakable spans (inline math, citations, and labels), and
    // - after opening delimiters or ties, or before closing delimiters or punctuation.
    let mut forbidden = vec![false; total_tokens];
    forbidden[0] = true;
    if total_tokens > 1 {
        forbidden[1] = true;
    }

    let mut prev_end: Option<usize> = None;
    for i in 1..(total_tokens - 1) {
        let (start, end) = offsets[i];
        if start >= end || end > model_input.len() {
            forbidden[i] = true;
            continue;
        }

        let Some(pe) = prev_end else {
            forbidden[i] = true;
            prev_end = Some(end);
            continue;
        };

        let between = if start >= pe {
            &model_input[pe..start]
        } else {
            ""
        };
        if between.is_empty() || !between.bytes().all(|b| b == b' ' || b == b'\t') {
            forbidden[i] = true;
        }

        if !forbidden[i] {
            for &(us, ue) in &model_spans {
                if start > us && start < ue {
                    forbidden[i] = true;
                    break;
                }
            }
        }

        if !forbidden[i] {
            if let Some(prev_ch) = model_input[..pe].chars().next_back()
                && matches!(prev_ch, '{' | '[' | '(' | '~' | '\\')
            {
                forbidden[i] = true;
            }
            if let Some(next_ch) = model_input[start..end].chars().next()
                && matches!(
                    next_ch,
                    '}' | ']' | ')' | ',' | '.' | ';' | ':' | '!' | '?' | '\''
                )
            {
                forbidden[i] = true;
            }
        }

        prev_end = Some(end);
    }

    let is_break: Vec<bool> = match algorithm {
        BreakAlgorithm::Optimal => {
            let break_indices =
                predict_shortest_path_linebreaks_constrained(&logits, params, &forbidden);
            let mut breaks = vec![false; total_tokens];
            for idx in break_indices {
                if idx < total_tokens && !forbidden[idx] {
                    breaks[idx] = true;
                }
            }
            breaks
        }
        BreakAlgorithm::Argmax => {
            let preds = predict_argmax(&logits);
            preds
                .iter()
                .enumerate()
                .map(|(idx, &p)| {
                    if forbidden[idx] {
                        return false;
                    }
                    let label = loaded.id2label.get(&p).map(|s| s.as_str()).unwrap_or("off");
                    label != "off"
                })
                .collect()
        }
    };

    // Reconstruct output from flattened source slices
    let mut output = String::with_capacity(model_input.len() + 64);
    let mut last_char_end: Option<usize> = None;

    for i in 1..(total_tokens - 1) {
        let (start, end) = offsets[i];
        if start >= end || end > model_input.len() {
            continue;
        }

        let orig_slice = &model_input[start..end];

        if is_break[i] && last_char_end.is_some() {
            trim_trailing_line_ws(&mut output);
            output.push_str(line_ending);
            output.push_str(&region.continuation_prefix);
            output.push_str(&region.continuation_indent);
            output.push_str(orig_slice);
        } else if let Some(last_end) = last_char_end {
            if start >= last_end {
                output.push_str(&model_input[last_end..start]);
            }
            output.push_str(orig_slice);
        } else {
            if start > 0 {
                output.push_str(&model_input[..start]);
            }
            output.push_str(orig_slice);
        }

        last_char_end = Some(end);
    }

    if let Some(last_end) = last_char_end
        && last_end < model_input.len()
    {
        output.push_str(&model_input[last_end..]);
    }
    trim_trailing_line_ws(&mut output);

    if region.latex_mode {
        output = output.replace("[percent]", "\\%");
    }

    Ok(output)
}

/// Format a document with the syntax processor selected by `file_type` or `path_hint`.
pub fn format_document(
    loaded: &LoadedModel,
    text: &str,
    file_type: Option<&str>,
    path_hint: Option<&Path>,
    algorithm: &str,
    params: &OptimizationParams,
) -> Result<String> {
    let algo = validate_algorithm(algorithm)?;
    validate_optimization_params(params)?;
    let line_ending = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut processor = get_processor(file_type, path_hint)?;
    processor.process_regions(text, &mut |region| {
        format_region_with_line_ending(loaded, region, algo, params, line_ending)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_algorithm() {
        assert_eq!(
            validate_algorithm("optimal").unwrap(),
            BreakAlgorithm::Optimal
        );
        assert_eq!(
            validate_algorithm("shortest-path").unwrap(),
            BreakAlgorithm::Optimal
        );
        assert_eq!(
            validate_algorithm("argmax").unwrap(),
            BreakAlgorithm::Argmax
        );
        assert!(validate_algorithm("beam-search").is_err());
        assert!(validate_algorithm("").is_err());
    }

    #[test]
    fn test_encode_latex_percent_counts_backslashes() {
        let (out1, spans1) = encode_latex_percent("50\\% ok", &[(0, 4)]);
        assert_eq!(out1, "50[percent] ok");
        assert_eq!(spans1, vec![(0, "50[percent]".len())]);

        let (out2, _) = encode_latex_percent("\\\\\\% ok", &[]);
        assert_eq!(out2, "\\\\[percent] ok");
        assert_eq!(out2.replace("[percent]", "\\%"), "\\\\\\% ok");

        let (out3, _) = encode_latex_percent("\\\\% ok", &[]);
        assert_eq!(out3, "\\\\% ok");
    }
}
