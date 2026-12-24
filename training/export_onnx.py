"""Export the trained checkpoint to ONNX.

The exported graph returns `probs` and `cam`. The network ends in global average pooling and one linear
layer, so the class activation map is exact: the linear weights applied to the last feature map.
Weights are stored as float16 to halve the file; the runtime still computes in float32.
"""
import sys

import numpy as np
import onnx
import timm
import torch
from onnx import TensorProto, helper, numpy_helper


class WithCam(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        features = self.net.forward_features(image)
        logits = self.net.classifier(features.mean((2, 3)))
        cam = torch.nn.functional.conv2d(features, self.net.classifier.weight[:, :, None, None])
        return logits.softmax(1), cam


def shrink(path):
    model = onnx.load(path)
    casts, kept = [], []
    for w in model.graph.initializer:
        if w.data_type == TensorProto.FLOAT and int(np.prod(w.dims)) > 64:
            half = numpy_helper.from_array(numpy_helper.to_array(w).astype(np.float16), w.name + '_f16')
            kept.append(half)
            casts.append(helper.make_node('Cast', [half.name], [w.name], to=TensorProto.FLOAT))
        else:
            kept.append(w)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export(checkpoint, classes, out):
    net = timm.create_model('efficientnet_b0', num_classes=classes)
    net.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    wrapped = WithCam(net).eval()
    torch.onnx.export(wrapped, torch.zeros(2, 3, 224, 224), out, input_names=['image'], output_names=['probs', 'cam'],
                      dynamic_axes={'image': {0: 'n'}, 'probs': {0: 'n'}, 'cam': {0: 'n'}}, opset_version=17, dynamo=False)
    shrink(out)
    return wrapped


if __name__ == '__main__':
    export(sys.argv[1], int(sys.argv[2]), sys.argv[3])
