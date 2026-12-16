# -*- coding: utf-8 -*-
from data.low_resource_qa import (
    BILINGUAL_ANCHOR_PAIRS,
    TRAIN_RAW_ITEMS,
    TEST_RAW_ITEMS,
    BACKGROUND_NOISE_DOCS,
    build_low_resource_rag_dataset,
)
from data.bilingual_kg import build_bilingual_domain_kg, extract_query_seed_entities
