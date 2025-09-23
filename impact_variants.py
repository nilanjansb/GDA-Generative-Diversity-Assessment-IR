import pyterrier as pt
from files.all_paths import all_paths
import sys
from retrieval.retrieve import load_model
from evaluation.evaluate import evaluate
from utils.utils import load_json, build_result
import pandas as pd
from methods.dip import DIP
from methods.bip import BIP
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
import argparse

parser = argparse.ArgumentParser(description="Generate qrels from query results")
parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)
dataset_name = parser.parse_args().dataset_name  

if(dataset_name not in all_paths):
        raise FileNotFoundError(f"Unknown dataset name: {dataset_name}")

dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])
queries = dataset.get_topics()

model = load_model(dataset_name, 'BM25', 10)

queries_json = load_json(all_paths[dataset_name]['specified_queries_llm'])

# delta = 1
results_DIP_map = {
    1 : [], 2 : [], 3 : [],  4 : [], 5 : []
}
# beta = 0.5
results_BIP_map = {
    1 : [], 2 : [], 3 : [],  4 : [], 5 : []
}

cluster_id_dict = load_json(all_paths[dataset_name]['cluster'])

for qid in queries['qid'].unique():
    # For each query.

    pile = queries_json[qid]

    pile['query'] = queries[queries['qid'] == qid].iloc[0]['query']

    R_original = model.search(pile['query'])
    R_original = [R_original.iloc[i]['docno'] for i in range(len(R_original))]
    R_original_set = set(R_original)

    # for docno in R_original_set:
    #     print(cluster_id_dict[str(qid)][str(docno)], end=" ")
    # print()

    R_other = []
    for sub_pile in pile["specific_queries"]:
        R = model.search(sub_pile['query'])
        R = [R.iloc[i]['docno'] for i in range(len(R))]

        Ri = []
        for r in R:
            if r not in R_original_set:
                Ri.append(r)

        # print(len(Ri), end=" ")
        R_other.append(Ri)


    for n in range(1,6):
        final_result_b = BIP(R_original, R_other[:n], 0.5)
        results_BIP_map[n].append(build_result(doc_no_list=final_result_b, qid=qid, query=pile['query']))

    for n in range(1,6):
        final_result_d = DIP(R_original, R_other[:n], 1)
        results_DIP_map[n].append(build_result(doc_no_list=final_result_d, qid=qid, query=pile['query']))


# Prepare results
results = []
qrels_path = all_paths[dataset_name]['qrels']
BIP_avg_alpha_ndcg_thld = []
DIP_avg_alpha_ndcg_thld = []

# Add methods with beta
for m, dfs_list in results_BIP_map.items():
    df = pd.concat(dfs_list, ignore_index=True)
    name = f"BIP-0.5(m={m})"
    res_none = evaluate(dataset_name, df, qrels_path=None)
    res_qrels = evaluate(dataset_name, df, qrels_path="default")
    BIP_avg_alpha_ndcg_thld.append(res_qrels[1])
    results.append((name, res_none, res_qrels))

# Add methods with delta
res_qrels_pq_1, res_qrels_pq_2 = None, None

for m, dfs_list in results_DIP_map.items():
    df = pd.concat(dfs_list, ignore_index=True)
    name = f"DIP-1(m={m})"
    res_none = evaluate(dataset_name, df, qrels_path=None)
    res_qrels = evaluate(dataset_name, df, qrels_path="default")

    if m==2:
        _,res_qrels_pq_2 = evaluate(dataset_name, df, qrels_path="default", perquery=True)
    if m==1:
        _,res_qrels_pq_1 = evaluate(dataset_name, df, qrels_path="default", perquery=True)


    DIP_avg_alpha_ndcg_thld.append(res_qrels[1])
    results.append((name, res_none, res_qrels))

for k in res_qrels_pq_1.keys():
    if(res_qrels_pq_1[k] < res_qrels_pq_2[k]):
        print(f"Query {k} improved from {res_qrels_pq_1[k]} to {res_qrels_pq_2[k]}")


# Pretty print 4 columns
print(f"{'Method':<40} {'nDCG@10(None)':>15} {'nDCG@10(Qrels)':>15} {'alpha-nDCG@10(None)':>20} {'alpha-nDCG@10(Qrels)':>20}")
print("-" * 110)
for name, (ndcg_none, alpha_none), (ndcg_q, alpha_q) in results:
    print(f"{name:<40} {ndcg_none:15.4f} {ndcg_q:15.4f} {alpha_none:20.4f} {alpha_q:20.4f}")

plt.figure(figsize=(8, 5))
plt.plot([1,2,3,4,5], BIP_avg_alpha_ndcg_thld, color='black', marker='o', label='BIP-0.5')
plt.plot([1,2,3,4,5], DIP_avg_alpha_ndcg_thld, color='grey', marker='o', label='DIP-1')
fontsize = 25
plt.xlabel("Number of Query Variants ($m$)", fontsize=fontsize)
plt.ylabel(r"$\alpha$-nDCG@10", fontsize=fontsize)
plt.xticks([round(x, 2) for x in np.arange(1, 6, 1)], fontsize=fontsize)
plt.yticks(np.arange(0.56, 0.621, 0.01), fontsize=fontsize) 
# plt.legend(loc='upper right', fontsize=fontsize)
plt.tight_layout()
plt.savefig(f"impact_variants_{dataset_name}.pdf")

