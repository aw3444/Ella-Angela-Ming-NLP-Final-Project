from transformers import (
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed
)

from src.metrics import compute_metrics
from src.models.poe_loss import poe_loss
from src.models.standard import build_standard_detector


MODEL_NAME = "answerdotai/ModernBERT-base"

class PoETrainer(Trainer):
    # the fixed task prior only enters the training loss; dev loss, token F1 (checkpoint selection)
    # and predictions use the detector alone, exactly as in standard training
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # the prior is never a model input
        bias_probabilities = inputs.get("bias_probability")
        model_inputs = {key: value for key, value in inputs.items() if key != "bias_probability"}

        if not model.training:
            return super().compute_loss(
                model, model_inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        if bias_probabilities is None:
            raise ValueError("PoE training batch has no bias_probability; build the training set with token_priors")

        # one forward pass without labels, so the model skips its own cross-entropy;
        # poe_loss averages over the micro-batch's labeled tokens like that cross-entropy,
        # so the Trainer scales both losses the same way under gradient accumulation
        labels = model_inputs.pop("labels")
        outputs = model(**model_inputs)
        loss = poe_loss(outputs.logits, labels, bias_probabilities)

        return (loss, outputs) if return_outputs else loss


def train_standard_detector(
    train_dataset,
    val_dataset,
    max_steps=-1,
    output_dir="checkpoints/standard",
    batch_size=2,
    seed=123,
    poe=False
):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = build_standard_detector(MODEL_NAME)

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=4,
        logging_steps=10,
        logging_first_step=True,
        learning_rate=1e-5,
        num_train_epochs=6,
        weight_decay=0.01,
        lr_scheduler_type="constant",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        data_seed=seed,
        report_to="none",
        max_steps=max_steps,
        # PoE keeps bias_probability, which the model's forward does not take
        remove_unused_columns=not poe
    )

    # PoE changes only the training loss; every other setting is shared with standard training
    trainer_class = PoETrainer if poe else Trainer

    trainer = trainer_class(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(
            tokenizer=tokenizer,
        ),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    return trainer
