import torch
from torchvision.models import get_model
from torch.utils.data.dataloader import DataLoader

import numpy as np

from matplotlib import pyplot as plt

import os
import json
import csv
import time
import warnings
import tempfile
from contextlib import contextmanager

try:
    import fcntl
except ImportError:
    fcntl = None

from tqdm import tqdm

from MiCoDistill import DISTILL_OBJECTIVES, Distillation
from MiCoMisc import AttentionQuantMixin
from MiCoModel import MiCoModel, from_torch
from MiCoQLayers import BitConv2d, BitLinear, BitQLayer
from MiCoCodeGen import MiCoCodeGen
from MiCoUtils import fuse_model
from SimUtils import gen_sim_bitfusion, sim_mico, run_host

from copy import deepcopy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

warnings.filterwarnings("ignore")


def _fp_teacher(model):
    """Never change a caller's training mode, parameters or quantization switches."""
    teacher = deepcopy(model).eval().requires_grad_(False)
    for layer in teacher.modules():
        if isinstance(layer, BitQLayer):
            # unset_qscheme() alone leaves the QAT branch active.
            layer.qat = layer.qforward = False
            layer.qw = layer.qw_scale = None
        if isinstance(layer, AttentionQuantMixin):
            layer.set_quantization()
    return teacher


class MiCoEval:
    def __init__(self, model: MiCoModel | str,
                 epochs: int = 0,
                 train_loader: DataLoader | None = None,
                 test_loader: DataLoader | None = None,
                 pretrained_model: str = "",
                 lr=0.0001, model_name = "", 
                 objective='ptq_acc',
                 constraint='bops',
                 linear_group_size = 0,
                 output_json='output/json/mico_eval.json', *,
                 calibration=None, teacher=None, forward_fn=None,
                 temperature=1.0, cache_teacher=True) -> None:
        """For kl/cosine supply a batched tensor or an iterable of DistillBatch.

        forward_fn(model, batch) optionally maps either model to aligned logits
        or features. The in-memory model weights suffice if no checkpoint is given.
        """
        distilling = objective in DISTILL_OBJECTIVES
        if distilling and calibration is None:
            raise ValueError('kl/cosine require explicit unlabeled calibration inputs')
        if not distilling and calibration is not None:
            raise ValueError('calibration requires objective="kl" or "cosine"')

        self.model = model
        self.epochs = epochs
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.pretrained_model = pretrained_model
        self.group_size = linear_group_size
        self.lr = lr

        self.from_torch = isinstance(model, str)  # If model is a string, load from torchvision

        if distilling and not self.from_torch:
            # Scheme changes replace modules. Isolate the student too, including
            # when the caller supplied the very same object as teacher.
            self.model = deepcopy(model).requires_grad_(False)
            if self.pretrained_model:
                self.load_pretrain(device=self.model.current_device())
        else:
            self.load_pretrain()
            print("Pretrained Model Loaded.")

        self.output_json = output_json
        self.cache_format = 'csv' if str(self.output_json).lower().endswith('.csv') else 'json'
        self.model_name = model_name
        self.n_layers = self.model.n_layers
        self.dim = self.n_layers * 2
        
        self._distillation = None
        if distilling:
            source = self.model if teacher is None else teacher
            self._distillation = Distillation(_fp_teacher(source), calibration,
                                              forward_fn=forward_fn, temperature=temperature,
                                              cache_teacher=cache_teacher)
        self.data_trace = {} if distilling else self._load_data_trace()
        
        self.set_eval(objective)
        self.set_constraint(constraint)

        if distilling:
            self.fp_res = self.fp_acc = self.fp_loss = None
        else:
            self.fp_res = self.eval_fp()
            self.fp_acc = self.eval_fp()['TestAcc']
            self.fp_loss = self.eval_fp()['TestLoss']
        # Initial Conversion and Test
        self.baseline_score = self.eval_f([8]*self.n_layers*2)
        self.baseline_acc = None if distilling else self.baseline_score
        self.layers = self.model.get_qlayers()
        assert self.n_layers > 0, "No QLayer found! Please convert the model first."
        
        self.layer_macs = [layer.get_mac() for layer in self.layers]
        self.layer_params = [layer.get_params() for layer in self.layers]
        self.layer_type = [type(layer) for layer in self.layers]
        self.layer_features = [layer.layer_features for layer in self.layers]

        # A Regression Model for Hardware Latency
        self.mico_target = "small"
        self.misc_latency = 0.0
        self.misc_proxy = None

        # Proxy Calibration
        self.intercept = 0.0
        self.slope = 1.0

        print("Model:", self.model._get_name())
        print("Number of QLayers: ", self.n_layers)
        print("Total MACs: ", np.sum(self.layer_macs))
        print("Total Params: ", np.sum(self.layer_params))
        if distilling:
            print(f"INT8 negative {objective} loss:", self.baseline_score)
        else:
            print("INT8 Model Accuracy: ", self.baseline_acc)
            print("FP Model Accuracy: ", self.fp_acc)
            print("FP Model Loss:", self.fp_loss)
        return
    
    def get_layer_info(self):
        layer_info = []
        for i in range(self.n_layers):
            info = {
                "Layer Index": i,
                "Layer Type": str(self.layer_type[i]),
                "Layer MACs": self.layer_macs[i],
                "Layer Params": self.layer_params[i],
                "Layer Features": self.layer_features[i]
            }
            layer_info.append(info)
        return layer_info

    def _scheme_to_key(self, scheme: list):
        return ",".join(str(int(x)) for x in scheme)

    def _cache_lock_path(self):
        return f"{self.output_json}.lock"

    @contextmanager
    def _cache_lock(self, exclusive: bool):
        lock_path = self._cache_lock_path()
        lock_dir = os.path.dirname(lock_path)
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
        with open(lock_path, "a+") as lock_file:
            if fcntl is not None:
                lock_mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                fcntl.flock(lock_file.fileno(), lock_mode)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _load_data_trace_unlocked(self):
        if not os.path.exists(self.output_json):
            return {}
        if self.cache_format == 'csv':
            data_trace = {}
            with open(self.output_json, 'r', newline='') as f:
                for row in csv.DictReader(f):
                    scheme = row.get("scheme")
                    objective = row.get("objective")
                    value = row.get("value")
                    if scheme is None or objective is None or value is None:
                        continue
                    data_trace.setdefault(scheme, {})[objective] = float(value)
            return data_trace
        with open(self.output_json, 'r') as f:
            return json.load(f)

    def _save_data_trace_unlocked(self, data_trace: dict):
        output_dir = os.path.dirname(self.output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        temp_dir = output_dir if output_dir else "."
        fd, tmp_path = tempfile.mkstemp(prefix=".micoeval_", suffix=".tmp", dir=temp_dir)
        try:
            if self.cache_format == 'csv':
                with os.fdopen(fd, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["scheme", "objective", "value"])
                    for scheme, objectives in data_trace.items():
                        for objective, value in objectives.items():
                            writer.writerow([scheme, objective, value])
            else:
                with os.fdopen(fd, 'w') as f:
                    json.dump(data_trace, f, indent=4)
            os.replace(tmp_path, self.output_json)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _load_data_trace(self):
        with self._cache_lock(exclusive=False):
            return self._load_data_trace_unlocked()

    def _save_data_trace(self):
        with self._cache_lock(exclusive=True):
            self._save_data_trace_unlocked(self.data_trace)

    def _lookup_cached_result(self, data_trace: dict, cache_key: str, legacy_key: str):
        if cache_key in data_trace:
            return data_trace[cache_key].get(self.objective), False
        legacy_values = data_trace.get(legacy_key)
        if legacy_values is None:
            return None, False
        data_trace[cache_key] = data_trace.pop(legacy_key, {})
        return data_trace[cache_key].get(self.objective), True

    def eval(self, scheme: list, offline: bool = False, use_cache: bool = True):
        if not use_cache:
            return self.eval_f(scheme)

        if self.objective in DISTILL_OBJECTIVES:
            # The legacy file key omits inputs, teacher/student weights, adapters
            # and temperature. Reuse only the evaluator-local teacher targets.
            if offline:
                raise ValueError('No cached result: kl/cosine do not use the disk score cache')
            return self.eval_f(scheme)

        cache_key = self._scheme_to_key(scheme)
        legacy_key = str(scheme)
        with self._cache_lock(exclusive=True):
            current_trace = self._load_data_trace_unlocked()
            res, migrated = self._lookup_cached_result(current_trace, cache_key, legacy_key)
            if migrated:
                self._save_data_trace_unlocked(current_trace)
            self.data_trace = current_trace

        if res is None and offline:
            raise ValueError(f"Missing cached result for scheme {scheme} (key={cache_key}) objective [{self.objective}] in {self.output_json}")
        if res is not None:
            return res

        res = self.eval_f(scheme)

        with self._cache_lock(exclusive=True):
            current_trace = self._load_data_trace_unlocked()
            cached_res, migrated = self._lookup_cached_result(current_trace, cache_key, legacy_key)
            if cached_res is not None:
                if migrated:
                    self._save_data_trace_unlocked(current_trace)
                self.data_trace = current_trace
                return cached_res

            current_trace.setdefault(cache_key, {})[self.objective] = res
            self._save_data_trace_unlocked(current_trace)
            self.data_trace = current_trace

        return res

    def set_eval(self, objective: str):
        if objective in DISTILL_OBJECTIVES and self._distillation is None:
            raise ValueError('initialize MiCoEval with kl/cosine and unlabeled calibration inputs')
        self.objective = objective
        self.eval_f = self.eval_dict()[objective]
        return
    
    def set_constraint(self, constraint: str):
        self.constraint = constraint
        self.constr = self.eval_dict()[constraint]
        return

    def eval_dict(self):
        return {
            'kl': lambda scheme: -self.distill_metrics(scheme, 'kl')['loss'],
            'cosine': lambda scheme: -self.distill_metrics(scheme, 'cosine')['loss'],
            'ptq_acc': self.eval_ptq,
            'qat_acc': self.eval_qat,
            'torchao_acc': self.eval_torchao,
            'bops': self.eval_bops,
            'cbops': self.eval_cbops,
            'size': self.eval_size,
            'latency_host': lambda scheme: self.eval_latency(scheme, 'host'),
            'latency_bitfusion': lambda scheme: self.eval_latency(scheme, 'bitfusion'),
            'latency_mico': lambda scheme: self.eval_latency(scheme, 'mico'),
            'latency_proxy': lambda scheme: self.eval_latency(scheme, 'proxy'),
            'latency_torchao': lambda scheme: self.eval_latency(scheme, 'torchao')
        }

    def load_pretrain(self, device=None):
        if device is None:
            device = DEVICE
        if self.from_torch:
            self.model = get_model(self.model, weights="DEFAULT").to(device)
            self.model = from_torch(self.model).to(device)
        else:
            self.model = self.model.to(device)
            ckpt = torch.load(self.pretrained_model, weights_only=False, map_location=device)
            if "model" in ckpt:
                ckpt = ckpt["model"]
            self.model.load_state_dict(ckpt)
        return

    def set_proxy(self, matmul_proxy, conv2d_proxy):
        self.matmul_proxy = matmul_proxy
        self.conv2d_proxy = conv2d_proxy
        return
    
    def set_misc_proxy(self, misc_proxy):
        self.misc_proxy = misc_proxy
        return
    
    def get_misc_latency(self):
        # assert self.misc_proxy is not None, "Misc Proxy not set."
        self.misc_latency = 0.0

        ignored_misc = ["memcpy", 
                        "MiCo_flatten2d_f32", 
                        "MiCo_relu4d_f32",
                        "MiCo_relu2d_f32"]

        gen_model = deepcopy(self.model)
        gen_model = fuse_model(gen_model)
        gen_model.set_qscheme([[8]*self.n_layers, [8]*self.n_layers], group_size=self.group_size)
        codegen = MiCoCodeGen(gen_model)
        self.input_size = self.train_loader.dataset[0][0].shape
        example_input = torch.randn(1, *self.input_size).to(DEVICE)
        codegen.forward(example_input)
        for forward_pass in codegen.model_forward:
            if ("bitconv2d" in forward_pass) or \
                ("bitlinear" in forward_pass) or \
                ('CONNECT' in forward_pass):
                continue
            else:
                layer_name = forward_pass.split('(')[0]
                if layer_name in ignored_misc:
                    continue
                else:
                    layer_name = layer_name.replace('MiCo_', '')
                    print("Misc Layer Name:", layer_name)
                    layer_args = forward_pass.split('(')[1].split(')')[0]
                    layer_args = layer_args.split(', ')
                    layer_feature = []
                    for layer_arg in layer_args:
                        if layer_arg.startswith('&model->'):
                            tensor_name = layer_arg.split('->')[1]
                            # Find variable size in the model init pass
                            tensor_shape = codegen.tensors[tensor_name]["tensor"].shape
                            layer_feature += tensor_shape
                        else:
                            layer_feature.append(int(layer_arg))
                    # Post-process on feature
                    if layer_name in ["avgpool4d_f32", "maxpool4d_f32"]:
                        layer_feature = layer_feature[4:] # Skip output shape
                        layer_feature = layer_feature[1:] # Skip batch size
                        # TODO: Include Padding Size
                        layer_feature = layer_feature[:-1] # Skip padding size
                    layer_feature = np.array([layer_feature])
                    print("Misc Layer Feature:", layer_feature)
                    layer_latency = self.misc_proxy(
                        self.mico_target, layer_name, layer_feature)[0]
                    print("Misc Layer Latency:", layer_latency)
                    self.misc_latency += layer_latency
        print("Misc Latency:", self.misc_latency)
        return
    
    def set_mico_target(self, mico_type: str):
        self.mico_target = mico_type

    def eval_fp(self):
        self.model.unset_qscheme()
        return self.model.test(self.test_loader)

    def distill_metrics(self, scheme: list, objective=None):
        """Evaluate a PTQ scheme and report positive loss and diagnostics."""
        if self._distillation is None:
            raise ValueError('initialize MiCoEval with kl/cosine and unlabeled calibration inputs')
        if len(scheme) != self.dim:
            raise ValueError(f'expected {self.dim} weight/activation bits')
        bits = list(scheme)
        self.model.set_qscheme([bits[:self.n_layers], bits[self.n_layers:]],
                               qat=False, group_size=self.group_size)
        # set_qscheme creates new modules in training mode.
        self.model.eval()
        return self._distillation.score(self.model, self.objective if objective is None else objective)

    def eval_ptq_loss(self, scheme: list):
        wq = scheme[:self.n_layers]
        aq = scheme[self.n_layers:]
        # self.load_pretrain()
        self.model.set_qscheme([wq, aq], group_size=self.group_size)
        return self.model.test(self.test_loader)['TestLoss']

    def eval_ptq(self, scheme: list):
        wq = scheme[:self.n_layers]
        aq = scheme[self.n_layers:]
        # self.load_pretrain()
        self.model.set_qscheme([wq, aq], group_size=self.group_size)
        return self.model.test(self.test_loader)['TestAcc']
    
    def eval_qat(self, scheme: list, epochs: int = None):
        if epochs is None:
            epochs = self.epochs
        wq = scheme[:self.n_layers]
        aq = scheme[self.n_layers:]
        self.load_pretrain()
        self.model.set_qscheme([wq, aq], qat=True, group_size=self.group_size)
        self.model.train_loop(epochs, self.train_loader, self.test_loader, 
                              verbose=True, lr=self.lr)
        return self.model.test(self.test_loader)['TestAcc']
    
    def eval_torchao(self, scheme: list):
        wq = scheme[:self.n_layers]
        aq = scheme[self.n_layers:]
        # self.load_pretrain()
        self.model.set_qscheme_torchao([wq, aq])
        return self.model.test(self.test_loader)['TestAcc']

    # Classic Bit Operation Counts
    def eval_bops(self, scheme: list):
        bops = 0
        wq = np.array(scheme[:self.n_layers])
        aq = np.array(scheme[self.n_layers:])
        bops = np.dot(wq*aq, self.layer_macs)
        return bops
    
    def eval_cbops(self, scheme: list):
        return float(np.sum(self.eval_cbops_feat(scheme)))

    def eval_cbops_feat(self, scheme: list, layer_type=None):
        """Return aggregated 3D CBOPs features: [BMACS, W_LOADS, A_LOADS]."""
        wq = np.array(scheme[:self.n_layers])
        aq = np.array(scheme[self.n_layers:])
        macs = np.array(self.layer_macs)

        if layer_type is not None:
            mask = np.array([isinstance(layer, layer_type) for layer in self.layers])
            wq = wq[mask]
            aq = aq[mask]
            macs = macs[mask]

        q_max = np.maximum(aq, wq)
        bmacs = np.dot(macs, q_max)
        w_loads = np.dot(macs, wq)
        a_loads = np.dot(macs, aq)
        return np.array([bmacs, w_loads, a_loads], dtype=float)

    def eval_pred_latency(self, scheme: list):

        wq = np.array(scheme[:self.n_layers])
        aq = np.array(scheme[self.n_layers:])

        # Batch layers by type for vectorized prediction
        conv2d_features = []
        linear_features = []
        for i in range(self.n_layers):
            if isinstance(self.layers[i], BitConv2d):
                feat = self._proxy_layer_feature(
                    self.conv2d_proxy, i, aq[i], wq[i]
                )
                conv2d_features.append(feat)
            elif isinstance(self.layers[i], BitLinear):
                feat = self._proxy_layer_feature(
                    self.matmul_proxy, i, aq[i], wq[i]
                )
                linear_features.append(feat)

        pred_latency = 0.0
        if conv2d_features:
            pred_latency += np.sum(self.conv2d_proxy.predict(np.array(conv2d_features)))
        if linear_features:
            pred_latency += np.sum(self.matmul_proxy.predict(np.array(linear_features)))
        pred_latency += self.misc_latency
        pred_latency = self.slope * pred_latency + self.intercept
        return pred_latency

    def _proxy_layer_feature(self, proxy, layer_idx: int, aq, wq):
        macs = self.layer_macs[layer_idx]
        if self._proxy_accepts_macs_bitwidth_only(proxy):
            return [macs, aq, wq]
        return [macs] + self.layer_features[layer_idx] + [aq, wq]

    def _proxy_accepts_macs_bitwidth_only(self, proxy) -> bool:
        preprocess_name = getattr(proxy, "preprocess_name", None)
        return preprocess_name in {"macs+", "bops", "sumq", "maxq", "cbops"}

    def calibrate_proxy(self, min_q: int = 2, max_q: int = 8, target: str = 'bitfusion'):
        
        print("Calibrating Proxy...")

        min_pred = self.eval_pred_latency([min_q] * self.n_layers * 2)
        min_real = self.eval_latency([min_q] * self.n_layers * 2, target=target)
        print("Min Predicted Latency:", min_pred)
        print("Min Real Latency:", min_real)

        max_pred = self.eval_pred_latency([max_q] * self.n_layers * 2)
        max_real = self.eval_latency([max_q] * self.n_layers * 2, target=target)
        print("Max Predicted Latency:", max_pred)
        print("Max Real Latency:", max_real)

        # Linear Calibration
        self.slope = (max_real - min_real) / (max_pred - min_pred)
        self.intercept = min_real - self.slope * min_pred
        
        return min_real, max_real

    def eval_size(self, scheme:list):
        size = 0
        wq = np.array(scheme[:self.n_layers])
        size = np.dot(wq, self.layer_params)
        return size

    def eval_latency(self, scheme: list, target: str = 'bitfusion'):

        wq = scheme[:self.n_layers]
        aq = scheme[self.n_layers:]

        res = -1
        gen_model = deepcopy(self.model)
        if target == 'bitfusion':
            gen_model.set_qscheme([wq, aq], group_size=self.group_size)
            self.input_size = self.train_loader.dataset[0][0].shape
            example_input = torch.randn(1, *self.input_size).to(DEVICE)
            res = gen_sim_bitfusion(gen_model, 16, example_input) # Default Batch Size = 16
        elif target == 'mico':
            assert self.mico_target is not None, "MiCo Target not set."
            gen_model = fuse_model(gen_model)
            gen_model.set_qscheme([wq, aq], group_size=self.group_size)
            codegen = MiCoCodeGen(gen_model)
            self.input_size = self.train_loader.dataset[0][0].shape
            example_input = torch.randn(1, *self.input_size).to(DEVICE)
            codegen.forward(example_input)
            codegen.convert()
            codegen.build(target="mico_fpu")
            
            res = sim_mico(self.mico_target)

        elif target == 'host':
            gen_model = fuse_model(gen_model)
            gen_model.set_qscheme([wq, aq], group_size=self.group_size)
            codegen = MiCoCodeGen(gen_model)
            self.input_size = self.train_loader.dataset[0][0].shape
            example_input = torch.randn(1, *self.input_size).to(DEVICE)
            codegen.forward(example_input)
            codegen.convert()
            codegen.build(target="host", options="OPT=lut")
            res = run_host()
            
        elif target == 'proxy':
            res = self.eval_pred_latency(scheme)
        elif target == 'torchao':
            self.model.set_qscheme_torchao([wq, aq])
            start_time = time.time()
            self.model.test(self.test_loader)
            end_time = time.time()
            res = end_time - start_time
        else:
            raise ValueError(f"Target \"{target}\" not supported.")
        if res is None:
            raise ValueError(f"Error in simulating the model on {target}.")
        return res
    
# Test
if __name__ == "__main__":
    from models import MLP, LeNet, VGG, resnet_alt_8
    from MiCoDatasets import mnist, cifar10

    # model = LeNet(1)
    # train_loader, test_loader = mnist(shuffle=False)
    # evaluator = MiCoEval(model, 10, train_loader, test_loader, 
    #                      "output/ckpt/lenet_mnist.pth", model_name="lenet")
    
    # model = VGG(3, num_class=10)
    # train_loader, test_loader = cifar10(shuffle=False)
    # evaluator = MiCoEval(model, 10, train_loader, test_loader, 
    #                      "output/ckpt/vgg_cifar10.pth", model_name="vgg")
    # res = evaluator.eval([8]*model.n_layers*2)
    # print("Accuracy:", res)
    # res = evaluator.constr([8]*model.n_layers*2)
    # print("BOPs:", res)

    # model = MLP(256, config={"Layers": [64, 64, 64, 10]})
    # train_loader, test_loader = mnist(shuffle=False, resize=16)
    # evaluator = MiCoEval(model, 10, train_loader, test_loader, 
    #                     "output/ckpt/mlp_mnist.pth", model_name="mlp")

    model = resnet_alt_8(10)
    train_loader, test_loader = cifar10(shuffle=False)
    model.default_dataset = "CIFAR10"

    evaluator = MiCoEval(model, 10, train_loader, test_loader, 
                         "output/ckpt/resnet8_cifar10.pth", model_name="resnet8")
    
    res = evaluator.eval_latency([8]*model.n_layers*2, 'host')
    print("Latency:", res)
