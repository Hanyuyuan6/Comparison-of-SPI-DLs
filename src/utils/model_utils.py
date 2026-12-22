import torch
import time

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def measure_inference_time(model, input_shape, device='cuda', num_runs=100):
    model.eval()
    model = model.to(device)

    dummy_input = torch.randn(1, *input_shape[1:]).to(device)

    # warm-up
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)

    if isinstance(device, torch.device):
        is_cuda = (device.type == 'cuda')
    else:
        is_cuda = str(device).startswith('cuda')

    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.time()

    for _ in range(num_runs):
        with torch.no_grad():
            _ = model(dummy_input)

    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    end_time = time.time()

    # ms per run
    avg_time = (end_time - start_time) / num_runs * 1000
    return avg_time

def calculate_flops(model, input_shape=None, model_params=None):
    """FLOPs of one forward pass in GFLOPs, or None if thop cannot profile the model."""
    try:
        from thop import profile

        # the reconstruction networks take a flat measurement vector (1, bucket_size)
        if model_params is not None and "bucket_size" in model_params:
            bucket_size = model_params["bucket_size"]

            dummy_input = torch.randn(1, bucket_size)
        elif model_params is not None and "img_size" in model_params:
            img_size = model_params["img_size"]

            # image input
            dummy_input = torch.randn(1, 1, img_size, img_size)
        else:
            dummy_input = torch.randn(1, *input_shape[1:])

        dummy_input = dummy_input.to(next(model.parameters()).device)

        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        return flops / 1e9  # GFLOPs

    except Exception as e:
        print(f"[WARN] FLOPs calculation skipped: {e}")
        return None