# 面向低资源场景的图谱路径引导与特征校准检索增强推理系统

> Low-Resource KG-Guided & Feature-Calibrated RAG System  
> 《人工智能》期末课程论文系统实现（张宝庆 · 202325310125 · 计算机科学与技术）

## 一、项目简介

针对低资源语言（以斯瓦希里语 Swahili 为代表）在跨语种问答中面临的**词表割裂、特征分布偏态、多跳证据断链及硬负噪声幻觉**难题，本项目融合知识图谱启发式搜索（A* / MCTS）、小样本特征分布校准（FDCU）与对比式语义约束检索增强（CSC-RAG），构建了一套可运行、可消融、可解释的前后端一体化推理系统。

### 核心模块
- **双语对比语义编码器** (`modules/bilingual_encoder.py`)：支持 Swahili 词缀剥离与中文 unigram/bigram 分词，依托 IDF 池化与 InfoNCE 对比损失对齐跨语种空间。
- **小样本特征分布校准模块 FDCU** (`modules/feature_calibrator.py`)：通过符号 Tukey 幂变换（$\beta=0.65$）、四领域收缩先验均值校准与谱截断白化，使高阶偏度降低 **17.4%**，纯稠密检索 Recall@1 提升 **+5.0%**。
- **A* / MCTS 图谱多跳路径搜索** (`modules/kg_path_search.py`)：在 260 实体、308 三元组的四领域双语知识图谱上形式化建模状态空间，较盲目 BFS 分别减少 **36.8% (A\*)** 与 **74.5% (MCTS)** 扩展节点。
- **对比重排与事实验证闭环** (`modules/reranker_verifier.py`)：过滤硬负干扰文档，并在检测到先验外推幻觉时触发 `[HALLUCINATION_ALERT]` 锚定修正。
- **FastAPI 交互式前后端系统** (`app.py`, `static/index.html`)：提供实时推理工作台、SVG 图谱路径可视化、实验消融看板与 16 题抽样人工评估工作台。

## 二、快速运行

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 一键运行对比实验与生成图表
```bash
python run_experiments.py
```
运行后将在 `results/` 生成 `metrics.json`、`human_eval.json` 及 4 张高分辨率对比图表（`fig1`~`fig4`）。

### 3. 启动前后端 Web 系统
```bash
python app.py
```
浏览器访问 `http://127.0.0.1:8000` 即可体验实时推理、模块消融切换、图谱路径渲染及人工评估打分。

### 4. 生成课程论文文档
```bash
python build_thesis.py
```

## 三、主要实验结果（40 道未见 Swahili 测试题）

| 系统配置 | Recall@1 | Recall@3 | 回答准确率 | 事实幻觉率 | FactScore | 平均延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native LLM | 0.0% | 0.0% | 22.5% | 77.5% | 23.50% | 0.00 ms |
| Mono-RAG (BM25) | 5.0% | 35.0% | 20.0% | 80.0% | 21.67% | 1.20 ms |
| CSC-RAG (Baseline) | 52.5% | 72.5% | 67.5% | 27.5% | 70.67% | 7.09 ms |
| **Full System (A\*+FDCU)** | **60.0%** | **90.0%** | **80.0%** | **20.0%** | **80.33%** | **8.46 ms** |

## 四、目录结构
```text
ep6/
├── app.py                     # FastAPI 后端服务
├── run_experiments.py         # 实验评测主入口
├── build_thesis.py            # 课程论文 Word 生成脚本
├── data/
│   ├── low_resource_qa.py     # 低资源双语数据集与 105 篇带噪知识库
│   └── bilingual_kg.py        # 260 实体 / 308 三元组双语领域知识图谱
├── modules/
│   ├── bilingual_encoder.py   # 双语对比语义编码器
│   ├── feature_calibrator.py  # FDCU 特征分布校准模块
│   ├── kg_path_search.py      # BFS / A* / MCTS 多跳路径搜索器
│   ├── reranker_verifier.py   # 对比重排器与事实验证分支
│   ├── generator.py           # 证据锚定与幻觉修正生成器
│   └── pipeline.py            # 统一可消融推理流水线
├── experiments/run_all.py     # 对比、消融、搜索效率与人工评估汇总
├── static/index.html          # 前端交互界面
└── results/                   # 实验 JSON 数据与可视化图表
```
