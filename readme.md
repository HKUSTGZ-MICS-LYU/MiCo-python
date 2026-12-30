# MiCo: End-to-End Mixed Precision Neural Network Co-Exploration Framework for Edge AI

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python 3.10+"/></a>
  <a href="https://github.com/HKUSTGZ-MICS-LYU/MiCo-python"><img src="https://img.shields.io/badge/Paper-ICCAD_2025-brightgreen.svg" alt="ICCAD 2025"/></a>
  <a href="https://arxiv.org/abs/2508.09500"><img src="https://img.shields.io/badge/arXiv-2508.09500-b31b1b.svg" alt="arXiv 2508.09500"/></a>
  <a href="https://arxiv.org/abs/2608.06916"><img src="https://img.shields.io/badge/arXiv-2608.06916-b31b1b.svg" alt="arXiv 2608.06916"/></a>
  <a href="https://github.com/HKUSTGZ-MICS-LYU/MiCo-python/stargazers"><img src="https://img.shields.io/github/stars/HKUSTGZ-MICS-LYU/MiCo-python?style=social" alt="GitHub stars"/></a>
</p>

<p align="center">
<img src="doc/MICO.png" width="40%" height="40%"/>
</p>
<p align="center"> <i>"Train MiCo Models, Explore MiCo Schemes, Deploy on MiCo Hardware"</i></p>


This is the Python codebase for MiCo Framework. 

MiCo is an end-to-end framework that helps you train/explore/deploy mixed precision quantized models.

---

## Pre-requisite

```shell
conda create -n mico_env python=3.10
conda activate mico_env

conda install pygmo
# You can check the file to select which packages to install
pip install -r requirements.txt
```

If you encounter `ModuleNotFoundError` when trying to import local packages here, before you run the code:
```shell
export PYTHONPATH=$PYTHONPATH:.
```

## Getting Start

**To run Mixed Precision Search**:

Check `examples`, run the training code first and use the trained model for MPQ Search.
For example:
```shell
python examples/lenet_mnist.py # Train LeNet on MNIST
python examples/lenet_mnist_search.py # MPQ Search on trained LeNet
```

**General Scripts**:
```shell
# For General Script Usage
python examples/mpq_train.py -h
python examples/mpq_search.py -h
python examples/mpq_gen.py -h
```

**To use the CodeGen**, check the code to change the models/datasets/precisions:
```shell
python MiCoCodeGen.py
# or use model_zoo directly
python examples/mpq_gen.py lenet_mnist --output-dir project --output-name model
```

**To compile the inference code** after generating the model header with the CodeGen:
```shell
git submodule update --init
cd project
make clean
make MAIN=main TARGET=<host, vexii, rocket, spike> OPT=<unroll, simd>
```
**To run the inference on your host machine** after compilation:
```shell
make run-host
```
**To run the inference simulation on the VexiiRiscv** after compilation:

Check the [VexiiRiscv document](https://spinalhdl.github.io/VexiiRiscv-RTD/master/VexiiRiscv/HowToUse/index.html#run-a-simulation), load the elf from `project` to the simulator.

## Supported Models
| Model | Layers | MPQ Search | MPQ Deploy (C) | MPQ Deploy (DNNWeaver) |
| ----- | ------ | ---------- | ---------- | ---------- |
| MLP   | Linear         | Supported | Supported | Supported |
| HARMLP | Linear        | Supported | Supported | Supported |
| LeNet | Linear, Conv2D | Supported | Supported | Supported |
| AlexNet | Linear, Conv2D | Supported | Supported | Supported |
| CmsisCNN | Linear, Conv2D | Supported | Supported | Supported |
| VGG   | Linear, Conv2D | Supported | Supported | Supported |
| ResNet | Linear, BottleNeck (Conv2D) | Supported | Supported | Supported |
| MobileNetV2 | Linear, BottleNeck (Conv2D) | Supported | Supported | Supported |
| SqueezeNet | Linear, Conv2D | Supported | Supported | Supported |
| ShuffleNet | Linear, Conv2D | Supported | Supported | Not Yet |
| LLaMa | Transformers (Linear) | Supported | Supported | Not Yet |
| ViT   | Transformers (Linear) | Supported | Supported | Not Yet |
| HuggingFace Models | Transformers (Linear) | Supported | Not Yet | Not Yet |
| M5    | Linear, Conv1D | Supported | Supported | Not Yet |
| KWSConv1d | Linear, Conv1D | Supported | Supported | Not Yet |
| DS CNN    | Linear, Conv2D | Supported | Supported | Supported |


## Supported Datasets

Currently MiCo includes the following datasets:

+ MNIST
+ Fashion MNIST
+ CIFAR-10
+ CIFAR-100
+ ImageNet *(requires external download)*
+ TinyStories
+ UCI HAR (wearable sensors)
+ SpeechCommands (keyword spotting)
+ WikiText / WikiText-2 / WikiText-103
+ HuggingFace Text Datasets *(W.I.P.)*

*(SpeechCommands requires a few more packages and libraries to install)*

## Main Components
Here are the main components/modules of MiCo.

**Basics**
+ `MiCoUtils`: Utilities for MiCo framework, including layer replacing, exporting, etc..
+ `MiCoModel`: Basic model class of MiCo, offering unified training/testing methods, and the layer-wise bitwidth assignment method.
+ `MiCoQLayers`: Fundamental quantized layer classes for MiCo models and quantization functions.
+ `MiCoEval`: Model evaluation for MiCo models, evaluating accuracy, BOPs, MACs, end-to-end latency results.
+ `MiCoDistill`: Label-free PTQ objectives for MiCoEval and Cactus (teacher KL or feature cosine).
+ `MiCoAnalysis`: Various statistics for quantized models.
+ `MiCoDatasets`: Dataset loaders for all supported datasets.
+ `MiCoLLMEval`: Evaluation utilities for LLM models, including token agreement, generation comparison, and perplexity analysis.
+ `DimTransform`: Dimension transformation utilities for reducing search space in large models.

**Codegen**
+ `MiCoCodeGen`： C code generator for MiCo models, with automatic memory pool optimization.
+ `MiCoGraphGen`: DNN Weaver Op graph generator for MiCo models.
+ `MiCoLLaMaGen`: C code generator for MiCo TinyLLaMa models.
+ `MiCoRegistry`: Registry pattern for extensible PyTorch operation handlers in code generation.

**Searchers**
+ `searchers.MiCoSearcher`: Main MPQ searcher of MiCo framework (Random Forest / XGBoost / Bayesian regressors).
+ `searchers.BayesSearcher`: Bayesian Optimization searcher with Gaussian Process.
+ `searchers.HAQSearcher`: Hardware-Aware Quantization searcher.
+ `searchers.NLPSearcher`: NLP-inspired searcher.
+ `searchers.RegressionSearcher`: Generic regression-based searcher.
+ `searchers.DDPG`: DDPG reinforcement learning based searcher.
+ `searchers.Ensemble`: Ensemble Bayesian optimization models.

**Hardware-Aware**
+ `SimUtils`: Invoke simulations for BitFusion or VexiiRiscv hardware.
+ `MiCoProxy`: Hardware latency proxy models for MiCo, BitFusion, and host targets.

## Folder Structure
+ `examples`: Example scripts for MPQ training/searching.
+ `deploy`: Example scripts for hardware-aware end-to-end MPQ search-deploy flow.
+ `searchers`: Implementations of MPQ searching algorithms.
+ `models`: MPQ models.
+ `profiler`: Scripts for hardware profiling and adaptive sampling (require hardware submodules).
+ `project`: C project templates for MPQ inference on CPUs (require MiCo Library submodule).
+ `benchmark_results`: Profiled hardware kernel datasets for hardware-aware proxy models.
+ `hw`: Hardware-specific implementations (VexiiMico, BitFusion).
+ `tests`: Unit and integration tests.
+ `predict`: Experiment scripts for MPQ prediction and ablation studies.
+ `doc`: Documentation for advanced features and integrations.
+ `TinyStories`: TinyStories dataset utilities and tokenizer.

## Documentation

+ [Chipyard Integration](doc/CHIPYARD_INTEGRATION.md)
+ [Registry Pattern Usage](doc/REGISTRY_USAGE.md)
+ [Memory Optimization](doc/MEMORY_OPTIMIZATION.md)
+ [MiCo Searcher Algorithm](doc/MICO_SEARCHER_ALGORITHM.md)
+ [LLM Evaluation Methods](doc/LLM_EVALUATION.md)
+ [Label-free PTQ with MiCoEval and MiCoSearcher](doc/MPQ_DISTILL.md)
+ [Cactus 4: native Needle 3, Whistle ASR and Mirage vision](doc/CACTUS.md) · [Mixed CQ2/CQ4 search](doc/CACTUS_MPQ.md)
+ [Cactus on VexiiRiscv MiCo: RV32F ELFs, memory checks, Spike and RTL](doc/CACTUS_VEXII.md)
+ [MiCoSoc: Cactus on VPU CFU vs. SIMD, QK cycles and CQ bit-plane tests](doc/CACTUS_CFU.md)
+ [MiCo VPU: query reuse, posted LOADs, scoreboard, chaining and Vivado trade-offs](doc/MICO_VPU.md)

## Publication

Please refer to the paper for details.

```bibtex
@inproceedings{jiang2025mico,
  title={MiCo: End-to-End Mixed Precision Neural Network Co-Exploration Framework for Edge AI},
  author={Jiang, Zijun and Lyu, Yangdi},
  booktitle={Proceedings of 2025 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)},
  pages={1--9},
  year={2025},
  organization={IEEE}
}
```

## Acknowledgement

ucb-bar/Baremetal-NN (For Codegen with Torch FX Interpreter):

https://github.com/ucb-bar/Baremetal-NN

mit-han-lab/haq (For HAQ Searcher Implementation):

https://github.com/mit-han-lab/haq

weiaicunzai/pytorch-cifar100 (For torch models):

https://github.com/weiaicunzai/pytorch-cifar100

karpathy/llama2.c (For LLaMa2 and TinyStories scripts and c codes):

https://github.com/karpathy/llama2.c

## Roadmap

Check our [Roadmap](/../../issues/1) to see what's on the plan!