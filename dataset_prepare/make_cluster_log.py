import pandas as pd
import gc
import pyterrier as pt
from files.all_paths import all_paths
import sys
from retrieval.retrieve import load_model
from tqdm import tqdm
from utils.utils import load_json, save_json
from collections import defaultdict
from dataset_prepare.cluster_docs import cluster_docs
import argparse

parser = argparse.ArgumentParser(description="Generate qrels from query results")
parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)


dataset_name = parser.parse_args().dataset_name

if(dataset_name not in all_paths):
    raise FileNotFoundError(f"Unknown dataset name: {dataset_name}")

dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])
queries = dataset.get_topics()
qrels = dataset.get_qrels() 


all_extra_queries_json_paths = [all_paths[dataset_name]['specified_queries_llm']]
all_extra_queries_json_list = [load_json(path) for path in all_extra_queries_json_paths]

model = load_model(dataset_name, 'BM25', 10)
passage_dict = load_json(all_paths[dataset_name]['passage_dict'])

final_data = defaultdict(dict)

for _, row in tqdm(queries.iterrows(), total=len(queries)):
    all_docs_no = set()

    qid = row['qid']
    query = row['query']
    actual_docs = model.search(query)
    actual_docs_no = {actual_docs.iloc[i]['docno'] for i in range(len(actual_docs))}
    all_docs_no = all_docs_no.union(actual_docs_no)

    for json in all_extra_queries_json_list:
          query_list = json[qid]['specific_queries']
          for query in query_list:
                docs = model.search(query['query'])
                docs_no = {docs.iloc[i]['docno'] for i in range(len(docs))}
                all_docs_no = all_docs_no.union(docs_no)

    docnos_for_qid = set(qrels[qrels['qid'] == qid]['docno'])
    all_docs_no = all_docs_no.union(docnos_for_qid)
    
    print(f"Total number of docs for qid : {qid} :", len(all_docs_no))
    data = {'docno': [], 'text':[]}
    for doc_no in all_docs_no:
        data['docno'].append(doc_no)
        data['text'].append(passage_dict[str(doc_no)])

    df = pd.DataFrame(data)

    cluster_nos = cluster_docs(df, 0.92, 'jaccard', 5)

    i = 0
    for _, row2 in df.iterrows():
        final_data[qid][row2['docno']] = int(cluster_nos[i])
        i += 1


save_path = all_paths[dataset_name]['cluster']
save_json(final_data, save_path)




