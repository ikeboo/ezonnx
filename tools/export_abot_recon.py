"""Export the official ABot-Recon checkpoint (CC BY-NC 4.0) as FP32 ONNX.

Use PyTorch 2.8 CPU, torchvision 0.23, onnx 1.18, and an editable checkout of
https://github.com/amap-cvlab/ABot-Recon at 1d78dc04f39dcf4d44cb2851619db540778af6c8.
No compiled RoPE, FlashInfer or loop-closure dependencies are needed.
"""
import argparse
import os
import tempfile
from pathlib import Path

os.environ["ABOT_RECON_ROPE2D_BACKEND"] = "torch"

import onnx
import torch
import torch.nn.functional as F
from abot_recon.config import InferenceConfig
from abot_recon.model import build_model
from abot_recon.modeling.pi3.models.depth_utils import depth_from_log_z
from onnx import TensorProto, helper
from onnx.external_data_helper import set_external_data
from torch import nn

H, W = 280, 504


class Encoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.encoder = net.encoder
        self.register_buffer("mean", net.image_mean.reshape(1, 3, 1, 1))
        self.register_buffer("std", net.image_std.reshape(1, 3, 1, 1))
        self.register_buffer("position", net.encoder.interpolate_pos_encoding(
            torch.zeros(1, H // 14 * (W // 14) + 1, 1024), H, W
        ))

    def forward(self, image):
        encoder = self.encoder
        patches = encoder.patch_embed((image - self.mean) / self.std)
        tokens = torch.cat((encoder.cls_token, patches), dim=1) + self.position
        tokens = torch.cat((tokens[:, :1], encoder.register_tokens, tokens[:, 1:]), dim=1)
        for block in encoder.blocks:
            tokens = block(tokens)
        return encoder.norm(tokens)[:, 1 + encoder.num_register_tokens:]


def position_grid(register_count):
    patches = torch.cartesian_prod(torch.arange(H // 14), torch.arange(W // 14)) + 1
    return torch.cat((torch.zeros(register_count, 2, dtype=torch.long), patches))[None]


def rotate(x, cos, sin):
    real, imaginary = x[..., ::2], x[..., 1::2]
    return torch.stack((real * cos - imaginary * sin, real * sin + imaginary * cos), -1).flatten(-2)


class Decoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.blocks = net.decoder
        self.register_token = net.register_token
        self.register_buffer("pos", position_grid(net.patch_start_idx))

    def forward(self, features, key, value, cos, sin):
        hidden = torch.cat((self.register_token.reshape(1, -1, 1024), features), dim=1)
        new_k, new_v = [], []
        for layer, (local, glob) in enumerate(zip(self.blocks[::2], self.blocks[1::2])):
            local_out = local(hidden, xpos=self.pos, use_cache=False)
            x = glob.norm1(local_out)
            attn = glob.attn
            q, k, v = attn.qkv(x).reshape(1, -1, 3, attn.num_heads, 64).permute(2, 0, 3, 1, 4)
            q = rotate(attn.q_norm(q), cos, sin)
            k = rotate(attn.k_norm(k), cos, sin)
            out = F.scaled_dot_product_attention(
                q, torch.cat((key[layer], k), dim=2), torch.cat((value[layer], v), dim=2)
            )
            out = out.transpose(1, 2).reshape_as(x)
            hidden = local_out + glob.ls1(attn.proj(attn._apply_output_gate(x, out)))
            hidden = hidden + glob.ls2(glob.mlp(glob.norm2(hidden)))
            new_k.append(k)
            new_v.append(v)
        return torch.cat((local_out, hidden), dim=-1), torch.stack(new_k), torch.stack(new_v)


class Heads(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.point_decoder, self.point_head = net.point_decoder, net.point_head
        self.conf_decoder, self.conf_head = net.conf_decoder, net.conf_head
        self.camera_decoder = net.camera_decoder
        self.register_buffer("pos", position_grid(net.patch_start_idx))
        self.start = net.patch_start_idx
        self.log_max = net.point_z_log_max

    def forward(self, features):
        point = self.point_decoder(features, xpos=self.pos)[:, self.start:]
        xyz = self.point_head([point], (H, W)).reshape(H, W, 3)
        z = depth_from_log_z(xyz[..., 2:3], self.log_max)
        conf = self.conf_decoder(features, xpos=self.pos)[:, self.start:]
        confidence = self.conf_head([conf], (H, W)).reshape(H, W).sigmoid()
        return torch.cat((xyz[..., :2] * z, z), -1), confidence, self.camera_decoder(features, xpos=self.pos)


class Pose(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.head = net.camera_head

    def forward(self, previous, current, history):
        head = self.head
        prev, curr = head._describe_frames(torch.stack((previous, current), dim=1)).unbind(1)
        raw = head._predict_delta(prev, curr)
        rot, state = head.rot_correction(
            prev, curr, previous[:, head.num_pose_tokens:], current[:, head.num_pose_tokens:], history
        )
        rotation = raw[:, :3, :3] @ head._rotvec_to_mat(rot)
        pose = torch.cat((torch.cat((rotation, raw[:, :3, 3:]), -1), raw[:, 3:]), -2)
        return pose[0], state


def export(module, inputs, names, outputs, directory, role, dynamic=None):
    # Leave parameters as graph inputs during tracing. Then write one tensor
    # at a time to ONNX external data so the exporter need not materialize a
    # second copy of the multi-GB checkpoint or serialize a >2 GB protobuf.
    path = directory / f"abot-recon_default_{role}.onnx"
    tmp = tempfile.NamedTemporaryFile(suffix=".onnx", dir=directory)
    torch.onnx.export(
        module.eval(), inputs, tmp.name, dynamo=False, opset_version=18,
        input_names=names, output_names=outputs, dynamic_axes=dynamic,
        export_params=False, keep_initializers_as_inputs=True, do_constant_folding=False,
    )
    graph = onnx.load(tmp.name)
    state = module.state_dict()
    external = path.with_suffix(".onnx_data")
    remaining = []
    with external.open("wb") as dest:
        for value in graph.graph.input:
            name = value.name
            if name in names:
                remaining.append(value)
                continue
            tensor = state[name].detach().contiguous().numpy()
            offset = dest.tell()
            dest.write(memoryview(tensor).cast("B"))
            item = TensorProto(name=name, dims=tensor.shape, data_type=helper.np_dtype_to_tensor_dtype(tensor.dtype), raw_data=b"0")
            set_external_data(item, location=external.name, offset=offset, length=tensor.nbytes)
            item.ClearField("raw_data")
            graph.graph.initializer.append(item)
    del graph.graph.input[:]
    graph.graph.input.extend(remaining)
    onnx.save(graph, path)
    onnx.checker.check_model(str(path))
    print(path, external.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", choices=["encoder", "decoder", "heads", "pose"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.mha.set_fastpath_enabled(False)
    net = build_model(InferenceConfig(
        checkpoint=args.checkpoint, device="cpu", amp_dtype="fp32",
        attention_backend="sdpa", loop_closure=False,
    )).network.eval()
    parts = [args.part] if args.part else ["encoder", "decoder", "heads", "pose"]
    p = H // 14 * (W // 14)
    tokens = p + net.patch_start_idx
    with torch.no_grad():
        for part in parts:
            if part == "encoder":
                export(Encoder(net), (torch.zeros(1, 3, H, W),), ["image"], ["features"], args.output, part)
            elif part == "decoder":
                nh = net.decoder[1].attn.num_heads
                cache = torch.zeros(len(net.decoder) // 2, 1, nh, tokens, 64)
                trig = torch.zeros(1, 1, tokens, 32)
                export(Decoder(net), (torch.zeros(1, p, 1024), cache, cache.clone(), trig + 1, trig),
                       ["features", "key", "value", "cos", "sin"],
                       ["decoded", "new_key", "new_value"], args.output, part,
                       {"key": {3: "history_tokens"}, "value": {3: "history_tokens"}})
            elif part == "heads":
                export(Heads(net), (torch.zeros(1, tokens, 2048),), ["decoded"],
                       ["local_points", "confidence", "camera"], args.output, part)
            else:
                pose = torch.zeros(1, tokens, net.camera_head.frame_descriptor[0].normalized_shape[0])
                rot = net.camera_head.rot_correction
                history = torch.zeros(1, 1, rot.conv.in_channels)
                export(Pose(net), (pose, pose.clone(), history), ["previous", "current", "history"],
                       ["relative_pose", "next_history"], args.output, part,
                       {"history": {1: "history_length"}, "next_history": {1: "next_length"}})


if __name__ == "__main__":
    main()
