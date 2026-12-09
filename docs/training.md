# Training and Export

Install the training extras:

```bash
pip install "prose-tools[train]"
```

1. Build a dataset from `data_dir/train/` and `data_dir/test/`:

   ```bash
   python -m prose.train.dataset --data-dir ./data/raw --dataset-name prose-tools --save-dir ./data
   ```

2. Fine-tune a token classifier (`off`, `space-<i>`, and `nospace-<i>` labels):

   ```bash
   prose-train prajjwal1/bert-small --dataset-name ./data/prose-tools --max-steps 1000
   ```

3. Evaluate checkpoints on the test split:

   ```bash
   python -m prose.train.eval --dataset-path ./data/prose-tools --checkpoints-glob "checkpoints/*/checkpoint-*"
   ```

4. Package the model files for upload (`config.json`, `tokenizer.json`, `model.safetensors`, and `README.md`):

   ```bash
   python -m prose.train.export checkpoints/prose-format-bert-small/checkpoint-1000 -o ./models/my-model
   ```
