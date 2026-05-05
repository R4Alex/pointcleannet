import os
import torch


def load_legacy_pth(path):
    attempts = [
        {
            "map_location": "cpu",
            "weights_only": False,
            "encoding": "latin1",
        },
        {
            "map_location": "cpu",
            "weights_only": False,
        },
    ]

    last_error = None

    for kwargs in attempts:
        try:
            print("\nTrying:", kwargs)
            obj = torch.load(path, **kwargs)
            print("Loaded OK:", path)
            return obj
        except Exception as exc:
            print("Failed:", type(exc).__name__, exc)
            last_error = exc

    raise last_error


base_dir = os.path.expanduser("~/pointcleannet/models/outliersRemovalModel")

param_filename = os.path.join(base_dir, "PointCleanNetOutliers_params.pth")
model_filename = os.path.join(base_dir, "PointCleanNetOutliers_model.pth")

print("Loading params...")
params = load_legacy_pth(param_filename)

print("\nParams type:", type(params))
print("Params content:")
print(getattr(params, "__dict__", params))

print("\nLoading model weights...")
state = load_legacy_pth(model_filename)

print("\nState type:", type(state))

if hasattr(state, "keys"):
    keys = list(state.keys())
    print("Number of tensors:", len(keys))
    print("First keys:")

    for key in keys[:15]:
        value = state[key]
        shape = tuple(value.shape) if hasattr(value, "shape") else type(value)
        print(" -", key, shape)
else:
    print(state)
