# Re-select checkpoints from a Transformers Trainer run

Install with pip install -e '.[hf]'. Prepare deterministic validation batches
with the same tokenizer and preprocessing as the training run. Each batch maps
input names to tensors and includes labels. Use an unshuffled, reusable
DataLoader, not a one-shot generator.

    from recovering_accuracy import select
    from recovering_accuracy.adapters import from_hf_trainer

    archive = from_hf_trainer(
        "trainer-output", validation_loader, "outputs/validation",
        final_step=2000, device="cuda",
    )
    winner = select(archive, rule="cal_brier").winner
    print(winner.budget)

The default loader opens saved sequence classifiers from local
checkpoint-<step> directories. For an adapter-only or vision checkpoint,
provide model_loader(path) that returns the correctly reconstructed model.
Each model must return an object with a logits attribute. Mark the final
scheduled step explicitly even if no checkpoint was retained at that step.
Load the chosen checkpoint for deployment; the adapter does not change weights.
If calibrated probabilities are needed, fit one inverse temperature on the
selected checkpoint's full validation set.
