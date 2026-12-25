# 数据与实验复现

## 数据获取

下载脚本使用 curl。网络受限时可在本地终端配置 HTTPS_PROXY。遵守数据提供方的使用条款。仓库未包含原始照片和标注。

- [CamVid / SegNet-Tutorial](https://github.com/alexgkendall/SegNet-Tutorial/tree/bb68b64e72cb004b3ed927fee0f5624dd8097498) 的 367/101/233 张训练、验证和测试图，按 Git blob 校验。标签 0–10 有效，11 映射为 255。prepare 还会下载 [Torchvision 预训练参数](https://download.pytorch.org/models/resnet18-f37072fd.pth)，校验 SHA256。
- [Dark Zurich 验证集](https://data.vision.ee.ethz.ch/csakarid/shared/GCMA_UIoU/Dark_Zurich_val_anon.zip) 50 张夜景，放置于 data/night/dz.zip，无需解压。忽略无效区域。
- [BDD100K 分割镜像](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation) 的使用条件见 [BDD100K 许可](BDD100K-LICENSE.rst)。先抽取 240 张开发样本，再从剩余 ID 抽取 240 张。各自按灰度均值排序，后者中最暗的 60 张为 Dim-60。文件按 ID 存放在 data/bdd/。如镜像内容改变，请核对文件来源，不要绕过哈希检查。
- 外部图像缩放至宽 384、高 216，上下各补 36 行黑边。推理后裁掉填充，只报告 road、sidewalk、building 和 sky 四类。其他有效类别作为第五类保留误报和漏报。CamVid 单独计算 11 类 mIoU。

## 主流程

在项目根目录按 README 的顺序执行。每一步失败时先检查首个报错。不要把某次实验的 runs/ 与另一次合并。原始实验结果单独放在 results/，训练过程不会写入那里。

1. prepare 执行 full.py、check.py。下载完整 CamVid 并核对划分、尺寸与初始化。
2. train 运行 formal.py train、repeats.py、extend.py、paired.py。A0 为基线，A1 增加 Gamma，A2 增加 CBAM，A3 结合两者。A4–A6 分别考察固定融合、学习融合和局部亮度限幅。每组每个种子 15 轮。各方法按原图与 γ=2 验证 mIoU 均值选最佳轮次。
3. PairCE、A8、A9 从相同种子的 A3 最佳检查点出发，分别再训练 6 轮，采用 AdamW 和 0.00005 学习率。每批两对原图和暗图，共用空间位置和标签。PairCE 仅双视图交叉熵，A8 增加系数 0.5 的 KL，A9 将 KL 改为加权平均。每个有效像素的权重为 w = 0.05 + c²(0.25 + D)。c 是原图预测对标注类别的概率，D 为 15×15 邻域内平均亮度下降。KL 的原图目标和权重停止梯度。
4. external 下载并核对 Dark Zurich、BDD100K 两批样本。仅用于评价。
5. evaluate 按顺序执行 formal.py test、night.py、transfer.py、summarize.py、audit_expanded.py、a7.py、report_a7.py、eval_paired.py 和 report_pair.py。A7 是冻结 A3 的亮度校正与翻转实验，不参与 A9 训练。最终查看 runs/paired/summary.csv、deltas.csv、scores.png 和 cases.png。

种子 42、43、44 分别保存在 runs/formal、runs/seed43、runs/seed44。重复 train 将检查配置并从 latest.pt 续跑。需要重新训练时，用新的项目副本或先备份 runs/。完整训练完成后可用 python src/predict.py street.jpg --group A9 --seed 43。A7 推理还依赖 evaluate 生成的 runs/a7/reference.json。

## 快速排错

- 缺少 torch 或 torchvision 时，确认运行 python 和安装依赖的解释器一致。使用 python -m pip，建议 Python 3.11。运行 python -c "import torch; print(torch.__version__, torch.cuda.is_available())" 检查 CUDA。
- demo 默认联网获取示例。也可以传入自己的街景图片路径，路径含空格时加引号。模型输出保存在 runs/predictions/。
- 单图推理只支持本项目自己的检查点格式。不要加载来源不明的模型。A9 的新权重和已归档的种子 42 权重不能混作一组进行结果核对。
- 完整流程使用原实验的严格重载和矩阵一致性断言。硬件或软件环境改变时需重新运行完整流程，不能直接混用其他环境生成的中间缓存。

## 相关工作

[ResNet](https://arxiv.org/abs/1512.03385) · [U-Net](https://arxiv.org/abs/1505.04597) · [CBAM](https://arxiv.org/abs/1807.06521) · [ICDA](https://ijcai.org/proceedings/2023/75) · [Cheng 等](https://proceedings.mlr.press/v189/cheng23a.html)

项目贡献是具体的联合权重设计及匹配对照实验。已有研究也使用了亮度配对和一致性学习。
