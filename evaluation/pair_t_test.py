import pyterrier as pt
import pandas as pd
from pyterrier.measures import *
from scipy import stats

from pyndeval import SubtopicQrel, ScoredDoc
import sys
from files.all_paths import all_paths
from utils.utils import load_json
from evaluation.evaluate import evaluate

def pair_t_test(list1, list2):
    t_stat, p_value = stats.ttest_rel(list1, list2, alternative="less")
    return t_stat, p_value

def pair_t_test_result(dataset_name, result1, result2, gen_qrels=False):

    if(not isinstance(result1, pd.DataFrame)):
        if(result1.split('.')[-1] == "res" or "run" in result1):
            result1 = pd.read_csv(result1, 
                       delim_whitespace=True, 
                       names=["qid", "iter", "docno", "rank", "score", "run_tag"],
                       dtype={"qid": str, "iter": str, "docno": str, "rank": str, "score" : str})
        elif(result1.split('.')[-1] == "csv"):
            selected_columns = ["qid", "docno", "rank", "score"]
            result1 = pd.read_csv(result1)
            result1 = result1[selected_columns].astype({
                "qid": str,
                "rank": str,
                "docno": str,
                "score": int
            })
        else:
            raise FileNotFoundError(f"Unknown result file format: {result1}")

    if(not isinstance(result2, pd.DataFrame)):
        if(result2.split('.')[-1] == "res" or "run" in result2):
            result2 = pd.read_csv(result2, 
                       delim_whitespace=True, 
                       names=["qid", "iter", "docno", "rank", "score", "run_tag"],
                       dtype={"qid": str, "iter": str, "docno": str, "rank": str, "score" : str})
        elif(result2.split('.')[-1] == "csv"):
            selected_columns = ["qid", "docno", "rank", "score"]
            result2 = pd.read_csv(result2)
            result2 = result2[selected_columns].astype({
                "qid": str,
                "rank": str,
                "docno": str,
                "score": int
            })
        else:
            raise FileNotFoundError(f"Unknown result file format: {result2}")
        
    qrels_path = None
    if(gen_qrels):
        qrels_path = "default"
    ndcg, alpha_ndcg = evaluate(dataset_name, result1, perquery=True, qrels_path=qrels_path)
    ndcg2, alpha_ndcg2 = evaluate(dataset_name, result2, perquery=True, qrels_path=qrels_path)

    # print(ndcg)
    # print("avg ndcg: ", sum(ndcg.values())/len(ndcg))
    # print(ndcg2)
    # print("avg ndcg2: ", sum(ndcg2.values())/len(ndcg2))

    qids = sorted(list(alpha_ndcg.keys()))
    list1_a_ndcg = [alpha_ndcg[qid] for qid in qids]
    list2_a_ndcg = [alpha_ndcg2[qid] for qid in qids] 

    # avg_a_ndcg_1 = sum(list1_a_ndcg)/len(list1_a_ndcg)
    # avg_a_ndcg_2 = sum(list2_a_ndcg)/len(list2_a_ndcg)

    # if(avg_a_ndcg_1 > avg_a_ndcg_2):
    #     list1_a_ndcg, list2_a_ndcg = list2_a_ndcg, list1_a_ndcg

    _, p_value_andcg = pair_t_test(list2_a_ndcg, list1_a_ndcg)

    list1_ndcg = []
    list2_ndcg = []
    for qid in qids:
        list1_ndcg.append(ndcg[qid])
        list2_ndcg.append(ndcg2[qid])

    _, p_value_ndcg = pair_t_test(list2_ndcg, list1_ndcg)

    return p_value_ndcg, p_value_andcg
    

    