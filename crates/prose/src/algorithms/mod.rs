use anyhow::{Result, bail};
use std::cmp::Ordering;

#[derive(Debug, Clone)]
pub struct OptimizationParams {
    pub min_tokens_per_line: usize,
    pub max_tokens_per_line: usize,
    pub length_penalty_weight: f32,
    pub off_bias_delta: f32,
}

impl Default for OptimizationParams {
    fn default() -> Self {
        Self {
            min_tokens_per_line: 8,
            max_tokens_per_line: 10,
            length_penalty_weight: 0.05,
            off_bias_delta: 0.0,
        }
    }
}

pub fn validate_optimization_params(params: &OptimizationParams) -> Result<()> {
    if params.min_tokens_per_line > params.max_tokens_per_line {
        bail!(
            "min_tokens_per_line ({}) must be <= max_tokens_per_line ({})",
            params.min_tokens_per_line,
            params.max_tokens_per_line
        );
    }
    Ok(())
}

pub fn line_length_loss(length: usize, lower: usize, upper: usize, weight: f32) -> f32 {
    if length >= lower && length <= upper {
        0.0
    } else if length < lower {
        let diff = (lower - length) as f32;
        weight * diff * diff
    } else {
        let diff = (length - upper) as f32;
        weight * diff * diff
    }
}

pub fn log_softmax(values: &[f32]) -> Vec<f32> {
    if values.is_empty() {
        return Vec::new();
    }
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = values.iter().map(|&v| (v - max).exp()).sum();
    let log_sum = sum.ln() + max;
    values.iter().map(|&v| v - log_sum).collect()
}

pub fn logsumexp(values: &[f32]) -> f32 {
    if values.is_empty() {
        return f32::NEG_INFINITY;
    }
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = values.iter().map(|&v| (v - max).exp()).sum();
    sum.ln() + max
}

pub fn predict_shortest_path_linebreaks(
    logits: &[Vec<f32>],
    params: &OptimizationParams,
) -> Vec<usize> {
    let forbidden = vec![false; logits.len()];
    predict_shortest_path_linebreaks_constrained(logits, params, &forbidden)
}

pub fn predict_shortest_path_linebreaks_constrained(
    logits: &[Vec<f32>],
    params: &OptimizationParams,
    forbidden_breaks: &[bool],
) -> Vec<usize> {
    let num_tokens = logits.len();
    if num_tokens == 0 {
        return Vec::new();
    }

    let mut off_costs = Vec::with_capacity(num_tokens);
    let mut break_costs = Vec::with_capacity(num_tokens);

    for (idx, row) in logits.iter().enumerate() {
        let log_probs = log_softmax(row);
        let off_cost = -log_probs[0] + params.off_bias_delta;
        let is_forbidden = forbidden_breaks.get(idx).copied().unwrap_or(false);
        let break_cost = if is_forbidden || row.len() <= 1 {
            f32::INFINITY
        } else {
            -logsumexp(&log_probs[1..])
        };
        off_costs.push(off_cost);
        break_costs.push(break_cost);
    }

    let mut off_cost_prefix = vec![0.0f32; num_tokens + 1];
    for i in 0..num_tokens {
        off_cost_prefix[i + 1] = off_cost_prefix[i] + off_costs[i];
    }

    let mut dp = vec![f32::INFINITY; num_tokens + 1];
    let mut prev = vec![0usize; num_tokens + 1];
    dp[0] = 0.0;

    for end in 1..=num_tokens {
        for start in 0..end {
            if !dp[start].is_finite() {
                continue;
            }
            if start > 0 && !break_costs[start].is_finite() {
                continue;
            }

            let length = end - start;
            let len_loss = line_length_loss(
                length,
                params.min_tokens_per_line,
                params.max_tokens_per_line,
                params.length_penalty_weight,
            );

            let boundary_delta = if start == 0 {
                0.0
            } else {
                break_costs[start] - off_costs[start]
            };

            // Range cost: all tokens between start and end remain 'off'
            let segment_off_cost = off_cost_prefix[end] - off_cost_prefix[start];
            let cost = dp[start] + segment_off_cost + len_loss + boundary_delta;

            if cost < dp[end] {
                dp[end] = cost;
                prev[end] = start;
            }
        }
    }

    let mut breaks = Vec::new();
    let mut curr = prev[num_tokens];
    while curr > 0 {
        breaks.push(curr);
        curr = prev[curr];
    }
    breaks.reverse();
    breaks
}

pub fn predict_argmax(logits: &[Vec<f32>]) -> Vec<usize> {
    logits
        .iter()
        .map(|l| {
            l.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(Ordering::Equal))
                .map(|(idx, _)| idx)
                .unwrap_or(0)
        })
        .collect()
}
