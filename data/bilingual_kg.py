# -*- coding: utf-8 -*-
"""
bilingual_kg.py
面向低资源跨语种问答的双语领域知识图谱（Bilingual Domain Knowledge Graph）：
- 整合 ep1/ep3 知识图谱表示与 ep5 低资源四领域知识库，构建实体-关系-文档多跳语义网络；
- 包含领域中心节点（Hub）、Swahili/中英概念节点、科学机理中间节点、核心实体节点与文档锚点节点；
- 同时保留表面术语相似的混淆分支（Hard-Negative Distractor Branches），用于检验 A*/MCTS 启发式剪枝能力。
"""

from typing import Dict, List, Set, Tuple


class BilingualKnowledgeGraph:
    """有向带类型双语领域知识图谱"""

    def __init__(self):
        self.adj: Dict[str, List[Tuple[str, str]]] = {}
        self.entity_types: Dict[str, str] = {}
        self.entity_aliases: Dict[str, List[str]] = {}
        self.triples: List[Tuple[str, str, str]] = []

    def add_entity(self, name: str, etype: str, aliases: List[str] = None):
        if name not in self.entity_types:
            self.entity_types[name] = etype
        if name not in self.adj:
            self.adj[name] = []
        if aliases:
            cur = self.entity_aliases.setdefault(name, [])
            for a in aliases:
                if a not in cur:
                    cur.append(a)

    def add_triple(self, head: str, rel: str, tail: str, h_type: str = "Concept", t_type: str = "Concept"):
        self.add_entity(head, h_type)
        self.add_entity(tail, t_type)
        if (rel, tail) not in self.adj[head]:
            self.adj[head].append((rel, tail))
            self.triples.append((head, rel, tail))

    def get_outgoing_edges(self, entity: str) -> List[Tuple[str, str]]:
        return self.adj.get(entity, [])

    def get_entity_type(self, entity: str) -> str:
        return self.entity_types.get(entity, "Concept")

    def stats(self) -> Dict[str, int]:
        return {
            "num_entities": len(self.entity_types),
            "num_triples": len(self.triples),
            "num_doc_nodes": sum(1 for t in self.entity_types.values() if t == "Document"),
        }


# Swahili 查询关键词 -> 图谱起点概念实体映射
SWAHILI_SEED_MAP: Dict[str, str] = {
    "insulini": "胰岛素 (insulini)",
    "sukari": "血糖调节 (sukari)",
    "chuma": "缺铁性贫血 (upungufu wa chuma)",
    "mafua": "流感病毒 (virusi vya mafua)",
    "shinikizo": "高血压 (shinikizo la juu)",
    "kifua kikuu": "肺结核 (kifua kikuu)",
    "malaria": "疟疾 (malaria)",
    "mbu": "蚊媒传播 (mbu)",
    "kingamwili": "抗体免疫 (kingamwili)",
    "kiharusi": "脑卒中 (kiharusi)",
    "pcr": "PCR核酸扩增 (PCR)",
    "chanjo": "新生儿疫苗 (chanjo)",
    "watoto": "新生儿免疫 (watoto wachanga)",
    "layer normalization": "LayerNorm归一化",
    "batch normalization": "BatchNorm对比",
    "positional encoding": "位置编码 (Positional Encoding)",
    "rlhf": "人类反馈强化学习 (RLHF)",
    "bm25": "混合检索 (utafutaji wa mseto)",
    "mseto": "混合检索 (utafutaji wa mseto)",
    "mifano michache": "小样本学习 (kujifunza kwa mifano michache)",
    "cnn": "小样本学习 (kujifunza kwa mifano michache)",
    "softmax": "Softmax温度系数",
    "joto": "Softmax温度系数",
    "mifano migumu": "硬负样本对比学习",
    "upangaji upya": "对比重排 (upangaji upya)",
    "moe": "混合专家架构 (MoE)",
    "uthibitisho": "事实一致性校验 (uthibitisho wa uhalisia)",
    "onnx": "ONNX边缘部署",
    "ukataji miti": "滥伐森林 (ukataji miti)",
    "matone": "滴灌节水 (umwagiliaji wa matone)",
    "kaboni dioksidi": "温室效应CO2 (kaboni dioksidi)",
    "mbuyu": "猴面包树 (mbuyu)",
    "asidi": "海洋酸化 (asidi baharini)",
    "matumbawe": "珊瑚白化 (matumbawe)",
    "mikunde": "豆科固氮 (mikunde)",
    "mikoko": "红树林护岸 (mikoko)",
    "el nino": "厄尔尼诺 (El Nino)",
    "nafaka": "谷物储藏防霉 (kukausha nafaka)",
    "kuvu": "黄曲霉毒素 (sumu ya kuvu)",
    "mmomonyoko": "海岸侵蚀 (mmomonyoko wa Pwani)",
    "paneli": "光伏电池 (paneli za jua)",
    "jotoardhi": "地热发电 (jotoardhi)",
    "cobalt": "三元锂电钴元素 (cobalt NMC)",
    "chuma cha pua": "不锈钢钝化膜 (chuma cha pua)",
    "upepo": "海上风电 (upepo wa baharini)",
    "ccs": "碳捕集与封存 (CCS)",
    "led": "LED电致发光",
    "kumbukumbu ya umbo": "形状记忆合金 (Nitinol)",
    "kichocheo": "催化剂降活化能 (kichocheo)",
    "gridi": "新能源并网稳定性 (gridi ya taifa)",
}


def build_bilingual_domain_kg() -> BilingualKnowledgeGraph:
    """
    构建覆盖医疗健康、人工智能、农业生态、材料能源四大领域的双语多跳推理知识图谱。
    图谱结构遵循“起点概念 -> 领域/中间机理 -> 核心生物/物理机制 -> 文档锚点”，
    并显式注入领域内共享关键词的混淆跳转边，以测试 A*/MCTS 启发式剪枝效果。
    """
    kg = BilingualKnowledgeGraph()

    # 四大领域 Hub 节点（高出度中枢，模拟搜索分支爆炸源）
    domains = ["领域:医疗健康", "领域:人工智能", "领域:农业生态", "领域:材料能源"]
    for d in domains:
        kg.add_entity(d, "DomainHub")

    # (seed_concept, domain_hub, mid_mechanism, core_entity, gold_doc_id, distractor_mid, distractor_doc_id, aliases)
    kg_entries = [
        # --- Medical ---
        ("胰岛素 (insulini)", "领域:医疗健康", "胰岛beta细胞分泌", "激活GLUT4转运体降血糖", "doc_pos_te_01",
         "胰岛alpha细胞胰高血糖素", "doc_hardneg_te_01", ["insulini", "sukari", "GLUT4", "血糖"]),
        ("血糖调节 (sukari)", "领域:医疗健康", "胰岛素受体信号通路", "促进肝糖原合成与葡萄糖摄取", "doc_pos_te_01",
         "糖异生升血糖通路", "doc_hardneg_te_01", ["sukari", "damu", "葡萄糖"]),
        ("缺铁性贫血 (upungufu wa chuma)", "领域:医疗健康", "血红蛋白合成锐减", "面色苍白乏力心悸匙状甲", "doc_pos_te_02",
         "维生素B12缺乏巨幼贫血", "doc_hardneg_te_02", ["chuma", "madini", "乏力", "血红蛋白"]),
        ("流感病毒 (virusi vya mafua)", "领域:医疗健康", "分节段负链RNA基因组", "HA与NA表面抗原漂移与重配", "doc_pos_te_03",
         "麻疹单血清型稳定基因组", "doc_hardneg_te_03", ["mafua", "chanjo", "RNA", "抗原漂移"]),
        ("高血压 (shinikizo la juu)", "领域:医疗健康", "左心室后负荷长期增加", "心肌肥厚心衰与肾小球动脉硬化", "doc_pos_te_04",
         "体位性低血压一过性黑矇", "doc_hardneg_te_04", ["shinikizo", "figo", "moyo", "高血压"]),
        ("肺结核 (kifua kikuu)", "领域:医疗健康", "分枝菌酸厚脂质细胞壁", "清除休眠持留菌需6个月联用防耐药", "doc_pos_te_05",
         "急性链球菌咽峡炎短疗程", "doc_hardneg_te_05", ["kifua kikuu", "miezi sita", "结核"]),
        ("疟疾 (malaria)", "领域:医疗健康", "疟原虫子孢子寄生感染", "雌性按蚊(Anopheles)夜间叮咬传播", "doc_pos_te_06",
         "埃及伊蚊白天传播登革热", "doc_hardneg_te_06", ["malaria", "mbu", "按蚊", "疟原虫"]),
        ("蚊媒传播 (mbu)", "领域:医疗健康", "按蚊唾液腺子孢子注入", "疟原虫血液红细胞周期感染", "doc_pos_te_06",
         "伊蚊虫媒病毒扩散", "doc_hardneg_te_06", ["mbu", "vimelea", "按蚊"]),
        ("抗体免疫 (kingamwili)", "领域:医疗健康", "效应B细胞浆细胞分泌", "Fab段特异性结合抗原中和毒素", "doc_pos_te_07",
         "NK细胞固有免疫非特异裂解", "doc_hardneg_te_07", ["kingamwili", "kinga", "抗体", "浆细胞"]),
        ("脑卒中 (kiharusi)", "领域:医疗健康", "血栓阻塞脑供血动脉", "脑组织缺氧断糖与兴奋性谷氨酸坏死", "doc_pos_te_08",
         "高血压微动脉瘤破裂出血", "doc_hardneg_te_08", ["kiharusi", "ubongo", "mshipa", "脑卒中"]),
        ("PCR核酸扩增 (PCR)", "领域:医疗健康", "特异性引物热循环变性退火", "微量病毒核酸指数扩增数百万倍", "doc_pos_te_09",
         "胶体金试纸15分钟初筛", "doc_hardneg_te_09", ["pcr", "virusi", "核酸", "引物"]),
        ("新生儿疫苗 (chanjo)", "领域:医疗健康", "母源IgG抗体3至6个月衰减", "早接种诱导适应性主动免疫记忆", "doc_pos_te_10",
         "老年胸腺退化免疫衰老", "doc_hardneg_te_10", ["chanjo", "watoto", "IgG", "新生儿"]),
        ("新生儿免疫 (watoto wachanga)", "领域:医疗健康", "胎盘母源IgG水平随月龄下降", "主动免疫记忆构建", "doc_pos_te_10",
         "T细胞多样性随增龄下降", "doc_hardneg_te_10", ["watoto", "kuzaliwa", "主动免疫"]),

        # --- AI & Computing ---
        ("LayerNorm归一化", "领域:人工智能", "单样本隐层特征维度归一化", "摆脱变长序列与小批次统计震荡", "doc_pos_te_11",
         "视觉Transformer沿用BatchNorm震荡", "doc_hardneg_te_11", ["layer", "normalization", "transformer"]),
        ("位置编码 (Positional Encoding)", "领域:人工智能", "自注意力机制具置换不变性", "正余弦与RoPE注入绝对/相对位置信息", "doc_pos_te_12",
         "词嵌入矩阵仅编码语义向量", "doc_hardneg_te_12", ["positional", "encoding", "RoPE", "位置"]),
        ("人类反馈强化学习 (RLHF)", "领域:人工智能", "人工偏好排序训练奖励模型", "PPO策略微调对齐安全与指令意图", "doc_pos_te_13",
         "纯预训练自回归保留原始偏见", "doc_hardneg_te_13", ["rlhf", "maagizo", "usalama", "PPO"]),
        ("混合检索 (utafutaji wa mseto)", "领域:人工智能", "稀疏字面匹配与稠密向量融合", "兼顾专有名词精准命中与跨语种对齐", "doc_pos_te_14",
         "纯BM25词袋受跨语种词表割裂", "doc_hardneg_te_14", ["bm25", "mseto", "vekta", "混合检索"]),
        ("小样本学习 (kujifunza kwa mifano michache)", "领域:人工智能", "CNN极少样本特征右偏长尾漂移", "FDCU均值方差校准与原型修正", "doc_pos_te_15",
         "大规模ImageNet充足标注收敛", "doc_hardneg_te_15", ["chache", "cnn", "校准", "协方差"]),
        ("Softmax温度系数", "领域:人工智能", "温度参数tau调节概率分布熵值", "低温尖锐突出高分项高温平滑保留关系", "doc_pos_te_16",
         "优化器L2权重衰减正则化", "doc_hardneg_te_16", ["softmax", "joto", "概率分布"]),
        ("硬负样本对比学习", "领域:人工智能", "表面词汇重叠但事实错误负例", "迫使重排器判别因果逻辑与数值一致性", "doc_pos_te_17",
         "随机负样本缺乏细粒度主题干扰", "doc_hardneg_te_17", ["mgumu", "upangaji", "重排器"]),
        ("对比重排 (upangaji upya)", "领域:人工智能", "词元延迟交互MaxSim特征", "抑制表面词面陷阱过滤噪声片段", "doc_pos_te_17",
         "随机采样负例仅区分粗粒度主题", "doc_hardneg_te_17", ["upangaji", "kulinganisha", "MaxSim"]),
        ("混合专家架构 (MoE)", "领域:人工智能", "门控路由器稀疏激活Top-K专家", "大参数容量下显著降低激活FLOPs", "doc_pos_te_18",
         "稠密大模型全量参数矩阵乘法", "doc_hardneg_te_18", ["moe", "wataalamu", "稀疏激活"]),
        ("事实一致性校验 (uthibitisho wa uhalisia)", "领域:人工智能", "生成草稿受固有先验外推干扰", "跨语句蕴含与数值核验阻断幻觉并修正", "doc_pos_te_19",
         "流式输出推送仅缩短首字延迟", "doc_hardneg_te_19", ["uthibitisho", "uhalisia", "幻觉", "校验"]),
        ("ONNX边缘部署", "领域:人工智能", "跨框架统一计算图中间表示", "图融合与算子加速适配ARM/NPU边缘端", "doc_pos_te_20",
         "Python Pickle强耦合训练环境", "doc_hardneg_te_20", ["onnx", "pembeni", "边缘"]),

        # --- Agriculture & Ecology ---
        ("滥伐森林 (ukataji miti)", "领域:农业生态", "丧失林冠截留与根系固土护坡", "地表径流骤增引发水土流失与干旱", "doc_pos_te_21",
         "适度生态间伐改善林下透光", "doc_hardneg_te_21", ["ukataji", "miti", "udongo", "水土流失"]),
        ("滴灌节水 (umwagiliaji wa matone)", "领域:农业生态", "低压管道精准输送水肥至根区", "减少棵间蒸发与深层渗漏节水40%~60%", "doc_pos_te_22",
         "大水漫灌地表积水蒸发浪费", "doc_hardneg_te_22", ["matone", "kame", "滴灌", "根区"]),
        ("温室效应CO2 (kaboni dioksidi)", "领域:农业生态", "穿透太阳短波辐射吸收地表长波红外", "阻滞热量散逸引发全球平均气温上升", "doc_pos_te_23",
         "大气氮气N2对称结构不吸收红外", "doc_hardneg_te_23", ["kaboni", "joto", "长波红外", "温室效应"]),
        ("猴面包树 (mbuyu)", "领域:农业生态", "粗大海绵状纤维树干器官特化", "雨季大量储水与旱季落叶减少蒸腾", "doc_pos_te_24",
         "仙人掌针刺退化与CAM肉质茎", "doc_hardneg_te_24", ["mbuyu", "ukame", "海绵状", "落叶"]),
        ("海洋酸化 (asidi baharini)", "领域:农业生态", "海水吸收碳排生成碳酸降低pH", "碳酸根饱和度下降阻碍珊瑚钙化解体", "doc_pos_te_25",
         "表层海温升高驱离虫黄藻热白化", "doc_hardneg_te_25", ["asidi", "matumbawe", "碳酸钙", "珊瑚"]),
        ("豆科固氮 (mikunde)", "领域:农业生态", "豆科根部与根瘤菌互利共生", "固氮酶将大气N2转化为氨态氮培肥土壤", "doc_pos_te_26",
         "十字花科根系分泌有机酸活化磷", "doc_hardneg_te_26", ["mikunde", "rutuba", "根瘤菌", "氮气"]),
        ("红树林护岸 (mikoko)", "领域:农业生态", "密集交错支柱根与呼吸根网络", "消减风暴潮海浪促淤护岸并固定蓝碳", "doc_pos_te_27",
         "淡水芦苇湿地过滤面源氮磷", "doc_hardneg_te_27", ["mikoko", "fukwe", "消浪", "蓝碳"]),
        ("厄尔尼诺 (El Nino)", "领域:农业生态", "赤道东太平洋增暖叠加印度洋正偶极子", "东非短雨季强降雨暴发与洪涝灾害", "doc_pos_te_28",
         "拉尼娜冷相位引发东非多季干旱", "doc_hardneg_te_28", ["el nino", "mvua", "东非", "洪涝"]),
        ("谷物储藏防霉 (kukausha nafaka)", "领域:农业生态", "收获后及时干燥降低含水率", "含水率降至13%以下抑制黄曲霉产毒", "doc_pos_te_29",
         "高浓度CO2气调窒息储粮害虫", "doc_hardneg_te_29", ["nafaka", "kuvu", "13%", "黄曲霉"]),
        ("海岸侵蚀 (mmomonyoko wa Pwani)", "领域:农业生态", "海平面上升与植被破坏及采砂失衡", "海岸退缩引发海水倒灌农田盐渍化", "doc_pos_te_30",
         "山区等高线水平梯田水土保持", "doc_hardneg_te_30", ["mmomonyoko", "mchanga", "海平面", "盐渍化"]),

        # --- Materials & Energy ---
        ("光伏电池 (paneli za jua)", "领域:材料能源", "半导体PN结光生伏特效应", "光子激发电子-空穴对经内建电场分离发电", "doc_pos_te_31",
         "定日镜光热熔融盐蒸汽轮机发电", "doc_hardneg_te_31", ["paneli", "jua", "umeme", "PN结"]),
        ("地热发电 (jotoardhi)", "领域:材料能源", "东非大裂谷地下岩浆高地热梯度", "不受气象昼夜波动提供高容量因子基荷电力", "doc_pos_te_32",
         "风力发电出力随风速三次方波动", "doc_hardneg_te_32", ["jotoardhi", "gridi", "地热", "基荷"]),
        ("三元锂电钴元素 (cobalt NMC)", "领域:材料能源", "稳定三元正极层状晶体结构", "抑制镍锂阳离子混排提升电导率与倍率", "doc_pos_te_33",
         "石墨负极首充形成SEI固体电解质膜", "doc_hardneg_te_33", ["cobalt", "nmc", "betri", "层状"]),
        ("不锈钢钝化膜 (chuma cha pua)", "领域:材料能源", "铬含量高于10.5%迅速表层氧化", "形成致密自修复Cr2O3钝化膜阻隔腐蚀", "doc_pos_te_34",
         "碳钢表面涂覆环氧富锌有机涂层", "doc_hardneg_te_34", ["chuma cha pua", "kutu", "10.5%", "钝化膜"]),
        ("海上风电 (upepo wa baharini)", "领域:材料能源", "海面粗糙度极低且无地形遮挡", "风速高且平稳显著提升年满发利用小时", "doc_pos_te_35",
         "陆上山区峡谷湍流加剧叶片疲劳", "doc_hardneg_te_35", ["upepo", "baharini", "风速", "平稳"]),
        ("碳捕集与封存 (CCS)", "领域:材料能源", "胺溶液化学吸收分离烟气高纯CO2", "高压液化注入深部咸水层或油气藏地质封存", "doc_pos_te_36",
         "碳排放交易配额市场调控政策", "doc_hardneg_te_36", ["ccs", "kaboni", "地质封存", "烟气"]),
        ("LED电致发光", "领域:材料能源", "半导体PN结电子-空穴直接复合发光", "免除白炽灯90%以上钨丝热辐射损耗", "doc_pos_te_37",
         "紧凑型荧光灯含汞低温启辉慢", "doc_hardneg_te_37", ["led", "taa", "电致发光", "90%"]),
        ("形状记忆合金 (Nitinol)", "领域:材料能源", "镍钛合金可逆马氏体热弹性相变", "37度体温下自动膨胀撑开血管支架", "doc_pos_te_38",
         "医用纯钛骨科人工关节静态承力", "doc_hardneg_te_38", ["kumbukumbu ya umbo", "tiba", "马氏体", "支架"]),
        ("催化剂降活化能 (kichocheo)", "领域:材料能源", "提供更低活化能Ea的替代反应路径", "加快正逆反应速率自身质量性质不变", "doc_pos_te_39",
         "升高体系温度增加分子碰撞动能", "doc_hardneg_te_39", ["kichocheo", "kemikali", "活化能", "速率"]),
        ("新能源并网稳定性 (gridi ya taifa)", "领域:材料能源", "风光发电随机波动且逆变器无转动惯量", "高比例并网冲击电网频率与电压稳定", "doc_pos_te_40",
         "特高压直流UHVDC跨区远距离输电", "doc_hardneg_te_40", ["gridi", "jua", "upepo", "转动惯量"]),
    ]

    for (seed, hub, mid, core, pos_doc, dis_mid, dis_doc, aliases) in kg_entries:
        kg.add_entity(seed, "SeedConcept", aliases)
        # 正向多跳路径: Seed -> MidMechanism -> CoreEntity -> GoldDocument
        kg.add_triple(seed, "所属领域", hub, "SeedConcept", "DomainHub")
        kg.add_triple(seed, "涉及机理", mid, "SeedConcept", "Mechanism")
        kg.add_triple(mid, "核心效应", core, "Mechanism", "CoreEntity")
        kg.add_triple(core, "证据锚定", pos_doc, "CoreEntity", "Document")

        # 混淆分支（用于形成搜索树分叉与检验 A*/MCTS 启发式剪枝）
        kg.add_triple(seed, "易混关联", dis_mid, "SeedConcept", "Distractor")
        kg.add_triple(dis_mid, "参考条目", dis_doc, "Distractor", "Document")

        # Hub 反向连通相邻机理节点（制造真实高扇出分支，盲目搜索易扩散）
        kg.add_triple(hub, "包含概念", seed, "DomainHub", "SeedConcept")

    return kg


def extract_query_seed_entities(query: str, kg: BilingualKnowledgeGraph) -> List[str]:
    """从低资源 Swahili/混合查询中抽取图谱起点实体。"""
    q_low = query.lower()
    matched: List[str] = []

    # 1. 按较长关键词优先匹配 SWAHILI_SEED_MAP
    for kw in sorted(SWAHILI_SEED_MAP.keys(), key=len, reverse=True):
        if kw in q_low:
            ent = SWAHILI_SEED_MAP[kw]
            if ent in kg.entity_types and ent not in matched:
                matched.append(ent)

    # 2. 补充别名匹配
    if not matched:
        for ent, aliases in kg.entity_aliases.items():
            for a in aliases:
                if a.lower() in q_low and ent not in matched:
                    matched.append(ent)
                    break

    return matched[:3]
