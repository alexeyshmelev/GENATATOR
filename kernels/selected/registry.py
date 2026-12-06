"""Selected classifier dispatch with a native CUDA architecture fallback."""
def prepare_selected(model,profile,rows):
    if profile.backbone=='moderngena':
        import torch

        device = next(model.parameters()).device
        if device.type == 'cuda' and torch.cuda.get_device_capability(device) != (8, 0):
            from .core import NativeEntry, PreparedPlan, copy_rows

            owned = copy_rows(rows, device)
            entries = {
                row_id: NativeEntry(model, row['gpu'], profile.configured_precision)
                for row_id, row in owned.items()
            }
            return PreparedPlan(entries, metadata={
                'profile': profile.name,
                'recipe': 'native ModernGENA classifier',
                'precision': profile.configured_precision,
                'graph_count': 0,
                'native_entries': len(entries),
                'fallback_reason': 'unsupported CUDA architecture',
                'validation_in_prediction': False,
            })

        if profile.family=='amt':
            if profile.name=='moderngena_base_amt_plain':
                from .amt_mixed import prepare_mixed_amt
                return prepare_mixed_amt(model,profile,rows)
            if profile.name=='moderngena_large_amt_plain':
                from .amt_mixed_large import prepare_large_mixed_amt
                return prepare_large_mixed_amt(model,profile,rows)
            from .amt import prepare_amt
            return prepare_amt(model,profile,rows)
        from .modern import prepare_modern
        return prepare_modern(model,profile,rows)
    from .legacy import prepare_legacy
    return prepare_legacy(model,profile,rows)
