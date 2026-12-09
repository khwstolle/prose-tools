use prose::algorithms::{
    OptimizationParams, line_length_loss, predict_argmax, predict_shortest_path_linebreaks,
    predict_shortest_path_linebreaks_constrained, validate_optimization_params,
};

#[test]
fn test_line_length_loss() {
    // Within bounds: loss is 0
    assert_eq!(line_length_loss(10, 5, 15, 1.0), 0.0);
    // Lower bound violation: (5 - 3)^2 = 4
    assert_eq!(line_length_loss(3, 5, 15, 1.0), 4.0);
    // Upper bound violation: (18 - 15)^2 = 9
    assert_eq!(line_length_loss(18, 5, 15, 1.0), 9.0);
}

#[test]
fn test_shortest_path_breaks() {
    let params = OptimizationParams {
        min_tokens_per_line: 2,
        max_tokens_per_line: 5,
        length_penalty_weight: 0.1,
        off_bias_delta: 0.0,
    };

    // Construct a sequence of 6 tokens where token 3 has high break logit
    let mut logits = vec![vec![2.0, -2.0]; 6];
    logits[3] = vec![-2.0, 3.0]; // strong break at position 3

    let breaks = predict_shortest_path_linebreaks(&logits, &params);
    assert!(!breaks.is_empty(), "Expected candidate breaks to be found");
    assert!(breaks.contains(&3), "Expected break at index 3");

    // Forbidding index 3 prevents breaking at index 3
    let mut forbidden = vec![false; 6];
    forbidden[3] = true;
    let constrained = predict_shortest_path_linebreaks_constrained(&logits, &params, &forbidden);
    assert!(
        !constrained.contains(&3),
        "Constrained DP broke at forbidden index 3"
    );
}

#[test]
fn test_argmax() {
    let logits = vec![
        vec![5.0, 1.0, 0.0],
        vec![0.0, 4.0, 1.0],
        vec![1.0, 0.0, 8.0],
    ];
    let preds = predict_argmax(&logits);
    assert_eq!(preds, vec![0, 1, 2]);
}

#[test]
fn test_validate_optimization_params() {
    let valid = OptimizationParams {
        min_tokens_per_line: 8,
        max_tokens_per_line: 8,
        ..OptimizationParams::default()
    };
    assert!(validate_optimization_params(&valid).is_ok());

    let invalid = OptimizationParams {
        min_tokens_per_line: 12,
        max_tokens_per_line: 8,
        ..OptimizationParams::default()
    };
    let err = validate_optimization_params(&invalid).unwrap_err();
    assert!(err.to_string().contains("must be <="));
}
