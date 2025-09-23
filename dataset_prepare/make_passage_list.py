import argparse
import pyterrier as pt
from files.all_paths import all_paths
from utils.utils import load_json, save_json

parser = argparse.ArgumentParser(description="Generate qrels from query results")
parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)


dataset_name = parser.parse_args().dataset_name
if(dataset_name not in all_paths):
    raise FileNotFoundError(f"Unknown dataset name: {dataset_name}")

dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])

all_passages = []
for doc in dataset.get_corpus_iter():
    all_passages.append(doc['text'])
    # break



print(len(all_passages))  # should be ~8.8M

save_path = all_paths[dataset_name]['passage_list']
save_json(all_passages, save_path)
