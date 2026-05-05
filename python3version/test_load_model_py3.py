import os
import torch

from pcpnet import ResPCPNet


BASE_DIR = os.path.expanduser("~/pointcleannet")
MODEL_DIR = os.path.join(BASE_DIR, "models", "outliersRemovalModel")

param_filename = os.path.join(MODEL_DIR, "PointCleanNetOutliers_params.pth")
model_filename = os.path.join(MODEL_DIR, "PointCleanNetOutliers_model.pth")


trainopt = torch.load(
    param_filename,
    map_location="cpu",
    weights_only=False,
    encoding="latin1",
)

state = torch.load(
    model_filename,
    map_location="cpu",
    weights_only=False,
    encoding="latin1",
)

trainopt.outputs = ["outliers"]

pred_dim = 0
for output in trainopt.outputs:
    if output == "outliers":
        pred_dim += 1
    else:
        raise ValueError("Unknown output: {}".format(output))

model = ResPCPNet(
    num_points=trainopt.points_per_patch,
    output_dim=pred_dim,
    use_point_stn=trainopt.use_point_stn,
    use_feat_stn=trainopt.use_feat_stn,
    sym_op=trainopt.sym_op,
    point_tuple=trainopt.point_tuple,
)

missing, unexpected = model.load_state_dict(state, strict=False)

print("Model loaded")
print("missing keys:", missing)
print("unexpected keys:", unexpected)

model.eval()

dummy = torch.randn(2, 3, trainopt.points_per_patch)

with torch.no_grad():
    pred, trans, _, _ = model(dummy)

print("dummy input:", tuple(dummy.shape))
print("prediction:", tuple(pred.shape))
print("OK")
