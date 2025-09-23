import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
print("Root Path :", PROJECT_ROOT)

all_paths = {
    "trecdl19-judged" : {
        "index" : os.path.join(PROJECT_ROOT, "files/index/msMarco_index"),
        "dataset" : "irds:msmarco-passage/trec-dl-2019/judged",
        "qrels" : os.path.join(PROJECT_ROOT, "files/gen_qrels/trecdl19-judged.csv"),
        "cluster" : os.path.join(PROJECT_ROOT, "files/cluster/cluster_id_trecdl19-judged.json"),
        "sim_scores" : os.path.join(PROJECT_ROOT, "files/sim_scores/score_2019.json"),
        "passage_list" : os.path.join(PROJECT_ROOT, "files/passage_list/ms_marco_passages.json"),
        "passage_dict" : os.path.join(PROJECT_ROOT, "files/passage_list/docno_to_text_trecdl19-judged.json"),
        "specified_queries_llm" : os.path.join(PROJECT_ROOT, "files/queries_json/specified_queries_llm_2019MSMARCO.json")
    },
    "trecdl20-judged" : {
        "index" : os.path.join(PROJECT_ROOT, "files/index/msMarco_index"),
        "dataset" : "irds:msmarco-passage/trec-dl-2020/judged",
        "qrels" : os.path.join(PROJECT_ROOT, "files/gen_qrels/trecdl20-judged.csv"),
        "sim_scores" : os.path.join(PROJECT_ROOT, "files/sim_scores/score_2020.json"),
        "cluster" : os.path.join(PROJECT_ROOT, "files/cluster/cluster_id_trecdl20-judged.json"),
        "passage_list" : os.path.join(PROJECT_ROOT, "files/passage_list/ms_marco_passages.json"),
        "passage_dict" : os.path.join(PROJECT_ROOT, "files/passage_list/docno_to_text_trecdl20-judged.json"),
        "specified_queries_llm" : os.path.join(PROJECT_ROOT, "files/queries_json/specified_queries_llm_2020MSMARCO.json")
    },
    "results" : os.path.join(PROJECT_ROOT, "files/results")
}