import torch

def report_model_device(model, name: str='model') -> torch.device:
    device = None
    try:
        if hasattr(model, 'device') and getattr(model, 'device') is not None:
            device = getattr(model, 'device')
        elif hasattr(model, 'hf_device_map') and getattr(model, 'hf_device_map'):
            dm = getattr(model, 'hf_device_map')
            try:
                items = list(dm.items())[:4]
                summary = ', '.join([f'{k}:{v}' for (k, v) in items])
            except Exception:
                summary = 'sharded'
            msg = f'[{name}] device: <sharded> ({summary})'
            print(msg)
            return device
        else:
            try:
                p = next(model.parameters())
                device = p.device
            except StopIteration:
                device = torch.device('cpu')
            except Exception:
                device = torch.device('cpu')
    except Exception:
        device = torch.device('cpu')
    msg = f'[{name}] device: {device}'
    if isinstance(device, torch.device) and str(device).startswith('cuda'):
        try:
            idx = device.index if hasattr(device, 'index') else torch.cuda.current_device()
        except Exception:
            idx = 'unknown'
        msg += f' (cuda index: {idx})'
    print(msg)
    return device
