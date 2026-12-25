# Which Pixels Should Agree?

**Confidence and Local Dimming for Low-Light Semantic Segmentation**  
Deep Learning for Computer Vision · Wang Hao, Ouyang Hao, Wang Fuhai

一个低光照道路场景语义分割项目。我们研究在原图和合成暗图之间，哪些像素的预测值得保持一致。A9 用原图对真实类别的置信度和局部亮度下降幅度给 KL 损失加权。推理时仅需一张 RGB 图片。

## 1. 安装

从仓库根目录（包含 run.py 的位置）运行。建议 Python 3.11，联网下载需要系统命令 curl。下面以 Windows PowerShell 为例。

~~~powershell
conda create -n dlcv_demo python=3.11 pip -y
conda activate dlcv_demo
python -m pip install -r requirements.txt
python run.py test
~~~

安装 NVIDIA GPU 版本时，在安装 requirements.txt **之前**执行下列命令。训练实验使用 PyTorch 2.7.1、CUDA 12.8 和 RTX 5070 Ti Laptop 12 GB。

~~~powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
~~~

没有显卡也能使用 test、demo 和 compare.py。test 包含 6 项单元测试，并从存档混淆矩阵重算主结果，不下载数据，也不重新训练。

## 2. 直接运行模型

GitHub 源码不带模型。组内运行包包含 weights/ 下的 PairCE_seed42.pt、A8_seed42.pt 和 A9_seed42.pt。直接解压组内包，或把其中的 weights/ 复制到克隆的仓库根目录。文件校验值见 [weights.json](configs/weights.json)。没有权重时可按第 4 节从头训练。

~~~powershell
python run.py demo
~~~

首次运行自动下载一张固定的 CamVid 验证图片，检查内容后用 A9 预测。也可用自己的 RGB 街景图离线推理，例如把 street.jpg 放到根目录。

~~~powershell
python run.py demo street.jpg
python src/predict.py street.jpg --group A8 --device cpu
python src/predict.py street.jpg --group PairCE
~~~

在 runs/predictions/ 查看 *_overlay.png 叠加图、*_color.png 伪彩图和 *_ids.png 类别编号。颜色见 [classes.csv](configs/classes.csv)。同名输入和组别会覆盖上次输出。已有本地训练结果时，predict.py 优先使用 runs/ 下对应的 best.pt。

## 3. 复跑论文中的 Dim-60 对照

组内包有三组种子 42 的最佳检查点。首次执行会下载 BDD100K 验证集元数据、60 张照片和标签，并按冻结清单检查哈希。请先阅读 [数据说明](docs/REPRODUCE.md)。

~~~powershell
python src/compare.py --download
~~~

已有缓存时省略 --download。可以追加 --device cpu。该命令只读取 weights/ 内的三份原始检查点，输出到 runs/dim60_seed42_cpu.json 或 runs/dim60_seed42_cuda.json。不会使用本地新训练的权重。

| 模型 | 种子 42 的 Dim-60 mIoU | 论文三种子均值 ± 样本标准差 |
|---|---:|---:|
| PairCE | 46.96% | 46.81 ± 2.48% |
| A8 | 45.10% | 46.98 ± 3.92% |
| A9 | 47.93% | 48.26 ± 2.71% |

不同机器和浮点精度会带来微小变化。本机 CPU 复跑分别为 47.0250%、45.0954%、47.9625%。三种子按未舍入分数计算，A9 比 A8 平均高 1.29 个百分点，2/3 次提升。Dim-60 也包括日间阴影，不能直接推断所有夜景表现。

## 4. 从头训练和完整评价

以下流程独立于组内权重。训练需要 NVIDIA CUDA 和 BF16 支持，运行时会下载数据并在本地生成数 GB 的缓存和模型。不要使用 python -O，实验代码依赖断言检查数据与结果。

~~~powershell
python run.py prepare
python run.py train
python run.py external
python run.py evaluate
~~~

[实验顺序、数据来源、许可与排错](docs/REPRODUCE.md) · [模型代码](src/model.py) · [A9 损失函数](src/paired.py) · [逐种子结果](results/paired/scores.csv) · [配对差值](results/paired/deltas.csv)

![Shared network and paired training](docs/architecture.png)

## 目录

| 位置 | 内容 |
|---|---|
| run.py | 测试、数据准备、训练、评估与演示入口 |
| src/ | A0–A9、PairCE、单图推理、指标和测试 |
| configs/ | 标签颜色、CamVid 文件版本、组内权重校验值 |
| splits/ | 固定样本清单及哈希 |
| results/ | 原始实验的指标与混淆矩阵，只读参考 |
| docs/ | 方法图、复现说明和第三方数据许可 |
| data/、weights/、runs/ | 本地文件，Git 忽略 |

项目使用 Torchvision ResNet-18 编码器，参考 U-Net 和 CBAM，自行实现解码、注意力融合、明暗配对与联合加权实验。详见复现说明。
