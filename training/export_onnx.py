"""Step 5. Export the trained checkpoints to ONNX and start model/model_info.json.

    python training/export_onnx.py WORK_DIR

The first network ends in average pooling, a layer norm and one linear layer, so its evidence map comes from the
model's own last layer, with no approximation by gradients. Weights are stored as int8, one scale per channel, which
makes the files four times smaller. The runtime expands them and computes in float32.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import timm
import torch
from onnx import TensorProto, helper, numpy_helper

MODEL = Path(__file__).resolve().parent.parent / 'model'
NETWORKS = [('cx.pt', 'convnext_tiny.in12k_ft_in1k', 'convnext_tiny.onnx'), ('dn.pt', 'vit_small_patch14_reg4_dinov2.lvd142m', 'dinov2_small.onnx')]


class Classifier(torch.nn.Module):
    def __init__(self, net, with_cam):
        super().__init__()
        self.net, self.with_cam = net, with_cam

    def forward(self, image):
        if not self.with_cam:
            return self.net(image).softmax(1)
        features = self.net.forward_features(image)
        logits = self.net.forward_head(features)
        each_place = self.net.head.norm(features)
        cam = torch.nn.functional.conv2d(each_place, self.net.head.fc.weight[:, :, None, None])
        return logits.softmax(1), cam


def shrink(path):
    model = onnx.load(path)
    nodes, kept = [], []
    for w in model.graph.initializer:
        a = numpy_helper.to_array(w)
        if w.data_type == TensorProto.FLOAT and a.ndim >= 2 and a.size > 2048 and a.shape[0] > 1:
            scale = np.maximum(np.abs(a).reshape(a.shape[0], -1).max(1), 1e-8).astype(np.float32) / 127
            q = np.clip(np.round(a / scale.reshape(-1, *[1] * (a.ndim - 1))), -127, 127).astype(np.int8)
            kept += [numpy_helper.from_array(q, w.name + '_q'), numpy_helper.from_array(scale, w.name + '_s')]
            nodes.append(helper.make_node('DequantizeLinear', [w.name + '_q', w.name + '_s'], [w.name], axis=0))
        else:
            kept.append(w)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    nodes += list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main(work):
    work = Path(work)
    classes, specs = json.loads((work / 'meta.json').read_text())['classes'], []
    for i, (checkpoint, name, file) in enumerate(NETWORKS):
        net = timm.create_model(name, num_classes=len(classes), **({'img_size': 224} if 'vit' in name else {}))
        net.load_state_dict(torch.load(work / checkpoint, map_location='cpu'))
        outputs = ['probs', 'cam'] if i == 0 else ['probs']
        torch.onnx.export(Classifier(net, i == 0).eval(), torch.zeros(2, 3, 224, 224), str(MODEL / file), input_names=['image'], output_names=outputs,
                          dynamic_axes={k: {0: 'n'} for k in ['image', *outputs]}, opset_version=17, dynamo=False)
        shrink(str(MODEL / file))
        specs.append({'file': file, 'architecture': name, 'img_size': 224, **json.loads((work / f'{checkpoint}.norm.json').read_text())})
    info = {'version': '5.0.0', 'networks': specs, 'classes': classes, 'temperature': 1.0, 'bias': [0.0] * len(classes), 'alert_level': 0.4, 'unsure_below': 0.4, 'metrics': None}
    (MODEL / 'model_info.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
