import pyterrier as pt
import pandas as pd
from pyterrier.measures import *

import sys
from files.all_paths import all_paths
from utils.utils import load_json
import argparse

def evaluate(dataset_name, result, perquery = False, qrels_path = None, qrels_val = None):
    if(dataset_name not in all_paths):
        raise FileNotFoundError(f"Unknown dataset name: {dataset_name}")
    
    dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])

    if(not isinstance(result, pd.DataFrame)):
        if(result.split('.')[-1] == "res" or "run" in result):
            result = pd.read_csv(result, 
                       delim_whitespace=True, 
                       names=["qid", "iter", "docno", "rank", "score", "run_tag"],
                       dtype={"qid": str, "iter": str, "docno": str, "rank": str, "score" : str})
        elif(result.split('.')[-1] == "csv"):
            result = pd.read_csv(result)
        else:
            raise FileNotFoundError(f"Unknown result file format: {result}")


    qrels = None

    if(qrels_path == None):
        qrels = dataset.get_qrels()
    elif(qrels_path == "default"):
        selected_columns = ["qid", "iteration", "docno", "label"]
        qrels = pd.read_csv(all_paths[dataset_name]['qrels'])
        qrels = qrels[selected_columns].astype({
            "qid": str,
            "iteration": str,
            "docno": str,
            "label": int
        })
    else:
        if(qrels_path.split('.')[-1] == "qrels"):
            qrels = pd.read_csv(all_paths[dataset_name]['qrels'], 
                       sep=' ', 
                       names=["qid", "iteration", "docno", "label"],
                       dtype={"qid": str, "iteration": str, "docno": str, "label": int})
        else:
            selected_columns = ["qid", "iteration", "docno", "label"]
            qrels = pd.read_csv(qrels_path)
            qrels = qrels[selected_columns].astype({
                "qid": str,
                "iteration": str,
                "docno": str,
                "label": int
            })

    if(isinstance(qrels_val, pd.DataFrame)):
        qrels = qrels_val

    cluster_id_dict = load_json(all_paths[dataset_name]['cluster'])

    if 'iter' in qrels.columns:
        qrels.rename(columns={'iter': 'iteration'}, inplace=True)

    for index, row in qrels.iterrows():
        qid = str(row['qid'])
        docno = str(row['docno'])
        
        # Your logic here — example: combine qid and docno as a string
        new_iteration_value = cluster_id_dict[qid][docno]
        
        # Update the iteration column
        qrels.at[index, 'iteration'] = str(new_iteration_value)

    # print(qrels.head(5))
    # qrels.to_csv("bui.csv")

    '''
    nDCG
    '''
    
    topics = dataset.get_topics()

    ndcg = pt.Evaluate(result, qrels, metrics=[ir_measures.nDCG(cutoff=10)], perquery=perquery)

    '''
    Alpha-nDCG
    '''

    alpha = 0.999
    eval = pt.Experiment([result], topics, qrels, [ir_measures.alpha_nDCG(cutoff=10, alpha=alpha)], perquery=perquery)

    if(perquery == False):
        ndcg = ndcg['nDCG@10']
        eval = eval.iloc[0]
        key = [k for k in eval.keys() if "alpha_nDCG" in k][0]
        return ndcg, float(eval[key])
    else:
        f = lambda x: x['nDCG@10']
        ndcg = {k: f(v) for k, v in ndcg.items()}
        alpha_ndcg = dict(zip(eval["qid"], eval["value"]))
        return ndcg, alpha_ndcg
     

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate results using nDCG and Alpha-nDCG")
    parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)
    parser.add_argument('--result-path', type=str, help='Path to the result file to evaluate', required=True)

    args = parser.parse_args()
    dataset_name = args.dataset_name
    result_path = args.result_path


    # result_path = all_paths['results'] + f"/BIP/bip-1.0-{dataset_name}.csv"

    ndcg_ori, avg_alpha_ndcg_ori = evaluate(dataset_name, result_path, qrels_path=None, perquery=False)
    ndcg_gen, avg_alpha_ndcg_gen = evaluate(dataset_name, result_path, qrels_path="default")
    
    # print(f"{ndcg_ori:.4f}".lstrip("0"), "&",
    #   f"{ndcg_gen:.4f}".lstrip("0"), "&",
    #   f"{avg_alpha_ndcg_ori:.4f}".lstrip("0"), "&",
    #   f"{avg_alpha_ndcg_gen:.4f}".lstrip("0"))

    data = {
    "NDCG Original": [f"{ndcg_ori:.4f}".lstrip("0")],
    "NDCG Generated": [f"{ndcg_gen:.4f}".lstrip("0")],
    "Alpha-NDCG Original": [f"{avg_alpha_ndcg_ori:.4f}".lstrip("0")],
    "Alpha-NDCG Generated": [f"{avg_alpha_ndcg_gen:.4f}".lstrip("0")]
    }

    # Create DataFrame
    df = pd.DataFrame(data)

    print(df)

