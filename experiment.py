import pyterrier as pt
from files.all_paths import all_paths
import sys
from retrieval.retrieve import load_model
from evaluation.evaluate import evaluate
from utils.utils import load_json, build_result
import pandas as pd
from methods.dip import DIP
from methods.bip import BIP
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

results_DIP_map = {
    1 : [], 2 : [], 3 : [],  4 : [], 5 : []
}
results_BIP_map = {
  0.1: [], 0.2: [], 0.3: [], 0.4: [],
  0.5: [], 0.6: [], 0.7: [], 0.8: [],
  0.9: [], 1.0: []
}

cluster_id_dict = load_json(all_paths[dataset_name]['cluster'])

for qid in queries['qid'].unique():
    # For each query.

    pile = queries_json[qid]

    pile['query'] = queries[queries['qid'] == qid].iloc[0]['query']

    R_original = model.search(pile['query'])
    R_original = [R_original.iloc[i]['docno'] for i in range(len(R_original))]
    R_original_set = set(R_original)

    # if(len(R_original) < 10):
    #     print("Warning: Less than 10 results for original query")
    #     print("qid: ", qid, end=" ")
    #     print("len R_original: ", len(R_original))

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


    for b in range(1,11):
        final_result_b = BIP(R_original, R_other, b/10)
        results_BIP_map[b/10].append(build_result(doc_no_list=final_result_b, qid=qid, query=pile['query']))

    for d in range(1,6):
        final_result_d = DIP(R_original, R_other, d)
        results_DIP_map[d].append(build_result(doc_no_list=final_result_d, qid=qid, query=pile['query']))

# Prepare results
results = []
qrels_path = all_paths[dataset_name]['qrels']

# Add methods with beta
for beta, dfs_list in results_BIP_map.items():
    df = pd.concat(dfs_list, ignore_index=True)
    df.to_csv(all_paths['results'] + f"/BIP/bip-{beta*10}-{dataset_name}.csv")
    name = f"BIP-(beta={beta})"
    res_none = evaluate(dataset_name, df, qrels_path=None)
    res_qrels = evaluate(dataset_name, df, qrels_path=qrels_path)
    results.append((name, res_none, res_qrels))

# Add methods with delta
for delta, dfs_list in results_DIP_map.items():
    df = pd.concat(dfs_list, ignore_index=True)
    df.to_csv(all_paths['results'] + f"/DIP/dip-{delta}-{dataset_name}.csv")
    name = f"DIP-(delta={delta})"
    res_none = evaluate(dataset_name, df, qrels_path=None)
    res_qrels = evaluate(dataset_name, df, qrels_path=qrels_path)
    results.append((name, res_none, res_qrels))


# Pretty print 4 columns
print(f"{'Method':<40} {'nDCG@10(None)':>15} {'nDCG@10(Qrels)':>15} {'alpha-nDCG@10(None)':>20} {'alpha-nDCG@10(Qrels)':>20}")
print("-" * 110)
for name, (ndcg_none, alpha_none), (ndcg_q, alpha_q) in results:
    print(f"{name:<40} {ndcg_none:15.4f} {ndcg_q:15.4f} {alpha_none:20.4f} {alpha_q:20.4f}")

