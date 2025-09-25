# GDA-Generative Diversity Assessment IR
GDA Code Repository


## 1. Generate Query Versions

**Description:** Use an LLM (Mistral) to generate specific query versions from a dataset, then arrange them by BERT score.

1. **Generate raw specific query versions**

```bash
python3 -m generate_query_versions.generate_by_llm \
  --dataset-name trecdl19-judged
```

2. **Arrange query versions by BERT score**

```bash
python3 -m generate_query_versions.arrange_queries \
  --dataset-name trecdl19-judged \
  --raw-queries-path ./extended_queries_llm_trecdl19-judged.json
```


***

## 2. Dataset Preparation

**Description:** Prepare MS MARCO passages and document metadata for clustering and downstream tasks.

1. **Make a list of MS MARCO passages**

```bash
python3 -m dataset_prepare.make_passage_list \
  --dataset-name trecdl19-judged
```

2. **Create a mapping from docno to text**

```bash
python3 -m dataset_prepare.create_docno_text_dict \
  --dataset-name trecdl19-judged
```

3. **Generate cluster IDs using agglomerative clustering**

```bash
python3 -m dataset_prepare.make_cluster_log \
  --dataset-name trecdl19-judged
```


***

## 3. Diversity-Oriented Judgment Generation

**Description:** Generate relevance judgments (qrels) based on all original and generated queries using GDA.

```bash
python3 -m generate_qrels_gda.gda \
  --dataset-name trecdl19-judged \
  --lamda 0.5 \
  --threshold 0.7
```


***

## 4. Our Experiments

**Description:** Run BIP and DIP experiments and plot impact graphs.

1. **Run experiments (BIP \& DIP)**

```bash
python3 experiment.py \
  --dataset-name trecdl19-judged
```

2. **Plot impact of number of query variants on α-nDCG**

```bash
python3 impact_variants.py \
  --dataset-name trecdl19-judged
```


***

## 5. Evaluation

**Description:** Evaluate any result file, outputting nDCG@10 and α-nDCG@10 using both original and generated qrels.

```bash
python3 -m evaluation.evaluate \
  --dataset-name trecdl19-judged \
  --result-path ./files/results/LLM_Results/0S/bm25.gpt-4o-mini.dl19.t100.R42-W20.S10.res
```


---

*End of README*
