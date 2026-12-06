"""Explicit training-only options for measured ModernGENA Large classifiers.

Inference preparation is neither required nor invoked. Native HF group creation,
Trainer, scheduler and checkpoint behavior remain owned by the caller.
"""

def trainer_options(model, training_args, *, profile):
    """Return a native Trainer keyword mapping, opting in only qualified rows.

    Unsupported profiles and settings return Hugging Face's original optimizer
    choice. The selected optimizer checks every actual step before any writes;
    cold, unsupported or unavailable-binary steps use native AdamW.
    """
    from transformers import Trainer
    if profile == 'moderngena_large_plain':
        from kernels.model.foreach_exact_adamw.instance import trainer_optimizer_choice
        choice = trainer_optimizer_choice(training_args, model, enabled=True)
    elif profile == 'moderngena_large_rmt_plain':
        from kernels.model.foreach_exact_adamw.rmt_instance import trainer_rmt_optimizer_choice
        choice = trainer_rmt_optimizer_choice(training_args, model, enabled=True)
    else:
        choice = Trainer.get_optimizer_cls_and_kwargs(training_args, model)
    return {'optimizer_cls_and_kwargs': choice}
