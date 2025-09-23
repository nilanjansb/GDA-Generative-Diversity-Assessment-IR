import pyterrier as pt
import json
import pandas as pd
import argparse

from utils.utils import save_json,load_json
from generate_qrels_gda.functions import final_sim
from files.all_paths import all_paths
from retrieval.retrieve import load_model

from collections import defaultdict



parser = argparse.ArgumentParser(description="Generate qrels from query results")
parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)
parser.add_argument('--lamda', type=float, default=0.7, help='Lambda value for similarity calculation')
parser.add_argument('--threshold', type=float, default=0.65, help='Threshold for relevance decision')

lamda = parser.parse_args().lamda
thld = parser.parse_args().threshold

dataset_name = parser.parse_args().dataset_name
dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])
docno_to_text = load_json(all_paths[dataset_name]['passage_dict'])

docno_to_id = load_json(all_paths[dataset_name]['cluster']) 

def isRelevant(query, text, lamda=0.7, thld=0.65):
    sim = final_sim(query, text, lamda)
    return 1 if sim > thld else 0

def get_qrels_from_query_result(qid, query, result, lamda, thld):
    qrels_list = []
    R_original = [result.iloc[i]['docno'] for i in range(len(result))]
    R_set = set(R_original)

    for docno in R_set:
        doc_text = docno_to_text[str(docno)]
        label = isRelevant(query, doc_text, lamda, thld)
        qrels_list.append({"qid": str(qid), "iteration": docno_to_id[qid][str(docno)], "docno": str(docno), "label": label})

    qrels_df = pd.DataFrame(qrels_list)
    
    qrels_df = qrels_df[["qid", "iteration", "docno", "label"]]
    return qrels_df


final_qrels_list = []
topics = dataset.get_topics()
qid_to_query = dict(zip(topics['qid'], topics['query']))

queries_json = load_json(all_paths[dataset_name]['specified_queries_llm'])

bm25_10 = load_model(dataset_name, 'BM25', 10)

for qid in qid_to_query.keys():
    pile = queries_json[qid]

    # Main query results and qrels
    R_main = bm25_10.search(pile['query'])
    qrels_main = get_qrels_from_query_result(qid, pile['query'], R_main, lamda, thld)
    R_main['qid'] = qid

    final_labels = defaultdict(int)

    # Mark relevant docs from main qrels
    for _, row in qrels_main.iterrows():
        if row['label'] == 1:
            final_labels[row['docno']] = 1

    # Add 0s for all docs retrieved if not labeled
    for docno in R_main['docno']:
        final_labels[docno] = max(final_labels[docno], 0)

    # Specific queries
    for sub_pile in pile["specific_queries"]:
        R_sub = bm25_10.search(sub_pile['query'])
        qrels_sub = get_qrels_from_query_result(qid, sub_pile['query'], R_sub, lamda, thld)
        R_sub['qid'] = qid

        # Mark relevant docs from sub qrels
        for _, row in qrels_sub.iterrows():
            if row['label'] == 1:
                final_labels[row['docno']] = 1

        # Add 0s for all docs retrieved if not labeled
        for docno in R_sub['docno']:
            final_labels[docno] = max(final_labels[docno], 0)

    # Build qrels for this qid
    for docno, label in final_labels.items():
        final_qrels_list.append({
            "qid": qid,
            "iteration": docno_to_id[qid][str(docno)],
            "docno": docno,
            "label": label
        })

    # break

# Combine into final DataFrame
final_qrels_df = pd.DataFrame(final_qrels_list)

# Optional: sort for readability
final_qrels_df = final_qrels_df.sort_values(by=["qid", "label"], ascending=[True, False]).reset_index(drop=True)

# Save to CSV
final_qrels_df.to_csv(all_paths[dataset_name]['qrels'], index=False)
print(f"Qrels saved to {all_paths[dataset_name]['qrels']}")

