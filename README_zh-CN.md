# Reliable-OVD-Selector

**Learning to Select: Reliability-Aware Filtering for Open-Vocabulary Object Detection**

[English](README.md) · [方法](docs/method.md) · [资源](docs/model_assets.md) · [复现](docs/reproduction.md)

本项目在冻结开放词汇检测器上执行候选级可靠性感知选择性预测。监督训练的轻量 Support Selector 判断候选框—名称对是否具有充分视觉支持，仅控制接受或拒绝，原始上游分数继续负责排序。

**已提供资源：**仓库附带训练完成的 Selector 和完整的 2,260 词 FAISS 词表；全部已训练参数及词表原文件保持不变，Selector 文件仅去除未公开的成绩元数据，使用主方法无需重新训练 Selector 或重建词表。图片推理还需准备 YOLOv10n 与 CLIP ViT-L/14@336px 权重，见[资源要求](docs/model_assets.md)。项目许可证仍待作者确认。

## 方法

~~~mermaid
flowchart LR
 I[图片] --> U[冻结 YOLO + CLIP + FAISS]
 U --> C[完整候选池]
 C --> E[17维证据]
 E --> S[StandardScaler + LogisticRegression]
 S --> A[支持分数 >= 0.70]
 A --> N[原始分数 / 类别NMS / Top-100]
 G[开发集GT] -. 仅监督 .-> T[Selector训练]
 E -. 开发候选 .-> T
 T -. 学习参数 .-> S
~~~

方法结合候选支持监督、17 维共享证据和选择性输出评价。Selector 不移动框、不改写候选名称、不训练 YOLO/CLIP。完整方法包含监督训练，不能称为 training-free。

主阈值为支持分数 ≥ 0.70；排序保持 objectness × 开放词汇概率，随后执行 IoU 0.60 的类别 NMS 和每图 Top-100。支持分数不自动代表经过校准的正确概率。

历史主协议使用完整候选池和 COCO80 fallback。B5 使用 pre_nms_keep、重评分及类别无关 NMS。保守 M2 映射和 L1/L2 Rescue 为独立条件。[兼容说明](docs/compatibility_notes.md)记录具体差异。

## 安装

要求 Python 3.10+，已测试平台为 Windows Python 3.12。在仓库根目录执行：

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[eval]"
python -m reliable_ovd_selector.cli --help
python -m reliable_ovd_selector.cli doctor
python -m reliable_ovd_selector.cli run main --dry-run
~~~

图片推理先按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)安装匹配的 torch/torchvision，再执行：

~~~powershell
python -m pip install -e ".[vision]"
~~~

Linux 使用 source .venv/bin/activate；本版本未验证 Linux 或多 GPU。requirements.txt 安装基础包，requirements-dev.txt 安装测试与评价工具，两者均不下载模型。

## 数据与模型准备

复制 configs/paths.example.yaml 为 configs/paths.local.yaml，填写 YOLOv10n、CLIP ViT-L-14-336 和图片路径。默认配置已指向 models/Selector.joblib 和 assets/lexicons/lexicon_ViTL14_336_openai/。YAML 相对路径以配置目录为基准，CLI 路径以当前目录为基准。开发和评价协议使用 [COCO 图片与标注](https://cocodataset.org/#download)。

~~~powershell
Copy-Item configs/paths.example.yaml configs/paths.local.yaml
# 根据已准备资源修改 configs/paths.local.yaml。
python -m reliable_ovd_selector.cli check-assets --config configs/paths.local.yaml
~~~

[资源说明](docs/model_assets.md)列出文件名、实测哈希、模型信任要求及可用准备途径。发布版 Selector 及三个原始词表文件均纳入 Git；上游 YOLO/CLIP 权重、数据集和缓存仍由用户另行准备。

## 单图推理与候选导出

将 paths.images 设置为实际图片或目录：

~~~powershell
python -m reliable_ovd_selector.cli predict --config configs/paths.local.yaml --device cuda:0 --output outputs/prediction --visualize
python -m reliable_ovd_selector.cli dump-candidates --config configs/paths.local.yaml --device cuda:0 --output outputs/candidates
~~~

两个命令都不使用 GT，支持普通文件名。predict 输出候选支持分数、最终预测、特征报告及可选可视化；dump-candidates 导出完整冻结候选池。每次使用新的输出目录；--resume 要求参数、输入和包源码一致。

## Selector 与训练

SUPPORTED 为正样本，SEMANTIC_MISMATCH/BACKGROUND 为负样本，UNMAPPED 不参加二分类训练。GT 派生 IoU 与标签不进入 17 维特征矩阵。[特征定义](docs/support_features.md)给出精确顺序和公式。

开发集使用作者设计的 COCO train2017 确定性多标签均衡 20,000 图选样协议，排除评价集 ID 与文件名。仓库保留固定图像 ID 和选样代码。部分均衡目标受数据可用性限制而未达到，不能宣称精确匹配全部目标。选样规则由作者制定，并非 Selector 学习所得。

训练按图像 70%/15%/15% 划分。StandardScaler 与 balanced LogisticRegression 在验证集上从 C=[0.03,0.1,0.3,1,3,10] 选择模型，再以 train+val 重拟合，internal test 保持独立。[选样协议](docs/data_selection_protocol.md) · [训练与推理](docs/selector.md)。

[复现指南](docs/reproduction.md)提供视觉证据、Support Pool、重新训练及新模型加载的完整命令。原始可信模型不会被覆盖。

## 评价与实验

~~~powershell
python -m reliable_ovd_selector.cli list
python -m reliable_ovd_selector.cli show main
python -m reliable_ovd_selector.cli run main --config configs/evaluation.local.yaml --output outputs/main
python -m reliable_ovd_selector.cli results --history outputs/main/metrics.json
~~~

evaluation.local.yaml 的准备方式见复现指南。候选缓存和 GT 必须对应相同图片/类别空间。评价包括 COCO AP、命名可靠性、候选区分/校准与风险—覆盖率。

注册表包含主对照、B5、Rescue 和用户本地跨架构结果读取。数据集项要求明确准备类别映射，不自动转换原生数据集。专用外部检测器运行时及官方 LVIS 评价器不随包提供。ablate 训练六组累计 canonical17 子集；历史消融实际使用 31 维，单独标注。[实验](docs/experiments.md) · [指标](docs/evaluation.md) · [跨架构协议](docs/cross_architecture.md) · [跨数据集协议](docs/cross_dataset.md)。

## 公开范围

论文尚未正式发表，具体论文成绩、历史分数、消融表格、预测统计和内部验证记录暂不公开。评价命令用于计算用户自行运行的结果，仓库不预置基准成绩。

本实现不代表已完成完整论文复现。[兼容说明](docs/compatibility_notes.md)保留尚需核实的协议差异；[检查与范围](docs/verification.md)说明如何验证本地安装。

## 局限

候选质量、标注不完整、背景纹理、语义近邻、小目标和遮挡仍构成限制。历史 fallback 监督、裁剪差异及论文/运行指标不一致影响精确复现。支持分数用于概率解释前需要校准评价。本版本不宣称完成全量 COCO 重生成、全量重训、外部检测器重跑、Linux 或多 GPU 验证。

## 引用与许可

已知论文题名为 **Learning to Select: Reliability-Aware Filtering for Open-Vocabulary Object Detection**。本版本尚无作者确认的完整引用信息与公开论文编号，不填写虚构的 DOI、会议或发表状态。

作者已授权将原始 Selector 和词表纳入仓库；项目许可证仍待确定，见 [LICENSE_STATUS.md](LICENSE_STATUS.md)。YOLOv10/Ultralytics、CLIP/OpenCLIP、FAISS、scikit-learn、COCO 等依赖保留各自许可和使用条款。
