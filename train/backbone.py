"""PP-OCRv6 Small (Apache-2.0), adapted for short Latin words and ARM64."""

import hashlib
import subprocess
from pathlib import Path

import onnx
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from labels import ALPHABET

WORK = Path('out/v05')
REV = 'b8f84f0b80c529de40b4fbb3544b84fa7233a513'
BASE = f'https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/{REV}/inference.'


def backbone(height=32):
    WORK.mkdir(exist_ok=True, parents=True)
    for ext, digest in [('onnx', '5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634'),
                        ('yml', 'ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1')]:
        path = WORK / f'small.{ext}'
        if not path.exists():
            subprocess.run(['curl', '-fsSL', '--retry', '3', BASE+ext, '-o', path], check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'checksum mismatch: {path}')
    net = onnx.load(WORK / 'small.onnx')
    g = net.graph
    vocab = yaml.safe_load((WORK/'small.yml').read_text())['PostProcess']['character_dict']
    order = [0] + [vocab.index(c) + 1 for c in ALPHABET]
    for t in g.initializer:
        if t.name in ('linear_8.w_0', 'linear_8.b_0'):
            t.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(t)[..., order], t.name))
    g.output[0].type.tensor_type.shape.dim[-1].dim_value = len(order)
    g.input[0].type.tensor_type.shape.dim[2].dim_value = height
    pool = next(n for n in g.node if n.op_type == 'AveragePool')
    for attr in pool.attribute:
        if attr.name in ('kernel_shape', 'strides'):
            attr.ints[0] = height // 16
    del g.value_info[:]
    return net


class _SoftmaxWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return F.softmax(self.model(x), dim=-1)


class Reader(nn.Module):
    """Trainable equivalent of the pinned ONNX graph. Preserve tensor names for export."""
    def __init__(self, height=32, vertical_conv_pool=False, pos_embed_steps=0,
                 svtr_layers=2):
        super().__init__()
        self.height = height
        self.vertical_conv_pool = bool(vertical_conv_pool)
        self.pos_embed_steps = int(pos_embed_steps)
        if int(svtr_layers) < 2:
            raise ValueError('svtr_layers must be >= 2')
        self.svtr_layers = int(svtr_layers)
        graph = backbone(height).graph
        p = {v.name: torch.tensor(onnx.numpy_helper.to_array(v)) for v in graph.initializer}
        self.c = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.ln = nn.ModuleList()
        self.fc = nn.ModuleList()
        self.source = {}

        def bind(param, name, transpose=False):
            value = p[name].T if transpose else p[name]
            with torch.no_grad():
                param.copy_(value.reshape_as(param))
            self.source[name] = (param, transpose)

        for i, n in enumerate(n for n in graph.node if n.op_type == 'Conv'):
            out, inc, h, w = p[n.input[1]].shape
            attr = {v.name: onnx.helper.get_attribute_value(v) for v in n.attribute}
            group = attr['group']
            conv = nn.Conv2d(inc*group, out, (h,w), tuple(attr['strides']),
                             tuple(attr.get('pads', [0,0])[:2]), groups=group, bias=i<54)
            bind(conv.weight, n.input[1])
            if i < 54:
                bind(conv.bias, f'p2o.pd_op.reshape.{i}.0')
            self.c.append(conv)
        for n in (n for n in graph.node if n.op_type == 'BatchNormalization'):
            bn = nn.BatchNorm2d(len(p[n.input[1]]))
            for param, key in zip((bn.weight, bn.bias, bn.running_mean, bn.running_var), n.input[1:], strict=True):
                bind(param, key)
            self.norm.append(bn)
        for i in range(5):
            layer = nn.LayerNorm(120, eps=1e-6 if i == 4 else 1e-5)
            bind(layer.weight, f'helper.reshape.{2*i}')
            bind(layer.bias, f'helper.reshape.{2*i+1}')
            self.ln.append(layer)
        for i in range(9):
            name = f'linear_{i}.w_0'
            layer = nn.Linear(*p[name].shape)
            bind(layer.weight, name, transpose=True)
            bind(layer.bias, f'linear_{i}.b_0')
            self.fc.append(layer)
        self.encoded_channels = self.c[53].out_channels

        if self.vertical_conv_pool:
            pool_h, pool_w = height // 16, 2
            self.vertical_pool = nn.Conv2d(
                self.encoded_channels, self.encoded_channels,
                kernel_size=(pool_h, pool_w), stride=(pool_h, pool_w),
                groups=self.encoded_channels, bias=False)
            with torch.no_grad():
                self.vertical_pool.weight.fill_(1.0 / (pool_h * pool_w))
        else:
            self.vertical_pool = None

        if self.pos_embed_steps > 0:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.pos_embed_steps, 120))
        else:
            self.pos_embed = None

        if self.svtr_layers > 2:
            for _ in range(2, self.svtr_layers):
                self.ln.append(nn.LayerNorm(120, eps=1e-5))
                self.ln.append(nn.LayerNorm(120, eps=1e-5))
                qkv = nn.Linear(120, 360)
                attn_out = nn.Linear(120, 120)
                mlp_up = nn.Linear(120, 240)
                mlp_down = nn.Linear(240, 120)
                with torch.no_grad():
                    attn_out.weight.zero_()
                    attn_out.bias.zero_()
                    mlp_down.weight.zero_()
                    mlp_down.bias.zero_()
                self.fc.extend([qkv, attn_out, mlp_up, mlp_down])

    def export(self):
        if (self.vertical_conv_pool or self.pos_embed_steps > 0
                or self.svtr_layers != 2):
            raise ValueError('use export_onnx for upgraded architecture')
        net = backbone(self.height)
        for t in net.graph.initializer:
            if t.name in self.source:
                param, transpose = self.source[t.name]
                value = param.detach().cpu().numpy()
                if transpose:
                    value = value.T
                t.CopyFrom(onnx.numpy_helper.from_array(value.reshape(t.dims), t.name))
        onnx.checker.check_model(net)
        return net

    def export_onnx(self, path, width):
        """Export the full Reader to ONNX (opset 17) with final Softmax."""
        width = int(width)
        if width % 8:
            raise ValueError('width must be divisible by 8')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        was_training = self.training
        self.eval()
        self._export_shape = (1, width // 8)
        try:
            wrapper = _SoftmaxWrapper(self)
            dummy = torch.zeros(1, 3, self.height, width, dtype=torch.float32)
            torch.onnx.export(
                wrapper, dummy, str(path), opset_version=17,
                input_names=['in0'], output_names=['out0'], dynamo=False)
        finally:
            del self._export_shape
            self.train(was_training)
        return path

    def encode(self, x):
        c = self.c
        stem = F.relu(c[0](x))
        pad = (0,1,0,1)
        a = F.relu(c[1](F.pad(stem, pad)))
        b = F.relu(c[2](F.pad(a, pad)))
        x = torch.cat((F.max_pool2d(F.pad(stem, pad), 2, 1), b), 1)
        x = F.relu(c[4](F.relu(c[3](x))))
        for i in (5,10,13,16,19,24,27,32,35,40,43,46,51):
            z = c[i](x)
            if i in (5,19,27,35,46):
                se = c[i+2](F.relu(c[i+1](z.mean((2,3), keepdim=True))))
                z = z * F.hardsigmoid(se)
                i += 2
            y = c[i+2](F.gelu(c[i+1](z)))
            x = y if i in (16,43) else z + y
        if self.vertical_conv_pool:
            return self.vertical_pool(x)
        return F.avg_pool2d(x, (self.height // 16, 2))

    def decode(self, z):
        skip = F.silu(self.norm[0](self.c[54](z)))
        x = F.silu(self.norm[1](self.c[55](z)))
        x = x + F.silu(self.norm[2](self.c[56](x)))
        x = x.squeeze(2).transpose(1, 2)
        export_shape = getattr(self, '_export_shape', None)
        if export_shape is not None:
            batch, steps = export_shape
        else:
            batch, steps, _ = x.shape
        if self.pos_embed is not None:
            pos = self.pos_embed
            if steps != self.pos_embed_steps:
                pos = F.interpolate(
                    pos.transpose(1, 2), size=steps, mode='linear',
                    align_corners=False).transpose(1, 2)
            x = x + pos
        for i in (0, 4):
            qkv = self.fc[i](self.ln[i//2](x)).reshape(batch, steps, 3, 8, 15)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attn = ((q * (15**-.5)) @ k.transpose(-1, -2)).softmax(-1)
            x = x + self.fc[i+1]((attn @ v).transpose(1, 2).reshape(batch, steps, 120))
            x = x + self.fc[i+3](F.silu(self.fc[i+2](self.ln[i//2+1](x))))
        for layer_idx in range(2, self.svtr_layers):
            ln_attn = self.ln[5 + 2 * (layer_idx - 2)]
            ln_mlp = self.ln[6 + 2 * (layer_idx - 2)]
            base = 9 + 4 * (layer_idx - 2)
            qkv = self.fc[base](ln_attn(x)).reshape(batch, steps, 3, 8, 15)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attn = ((q * (15**-.5)) @ k.transpose(-1, -2)).softmax(-1)
            x = x + self.fc[base+1](
                (attn @ v).transpose(1, 2).reshape(batch, steps, 120))
            x = x + self.fc[base+3](
                F.silu(self.fc[base+2](ln_mlp(x))))
        return self.fc[8](self.ln[4](x) + skip.squeeze(2).transpose(1, 2))

    def forward(self, x):
        return self.decode(self.encode(x))
