import json
import pyterrier as pt
from bert_score import score
import argparse
import os

from files.all_paths import all_paths

parser = argparse.ArgumentParser(description="Generate extended queries using Mistral LLM")

def remove_symbols(text):
    # initializing bad_chars_list
    bad_chars = [';',':','!',"*","/","?","'",'"',"-","_",".","%", '(',')','{','}','[',']']
    for i in bad_chars:
        text = text.replace(i, ' ')

    if(text[0].isdigit()):
        text = text[2:]
    return str(text)

def clean(queries):
    # warnings.simplefilter(action='ignore', category=FutureWarning)
    # pd.options.mode.chained_assignment = None  # default='warn'
    print('Cleaning queries in progress ...')
    for i in range(len(queries)):
        queries.loc[i, 'query'] = remove_symbols(queries['query'][i])
    return queries


parser.add_argument('--raw-queries-path', type=str, help='Path to the raw queries json file', required=True )
parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)

raw_queries_path = parser.parse_args().raw_queries_path
with open(raw_queries_path, "r") as file:
    data = json.load(file)

dataset_name = parser.parse_args().dataset_name
dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])
queries = clean(dataset.get_topics())

def bert_score(t1, t2):
    P, R, F1 = score([t1], [t2], lang="en", verbose=False)
    return F1


for qid in queries['qid'].unique():
    query = queries['query'].loc[queries['qid']==qid].values[0]


    specific_queries_list = [
    {
        'qid': str(qid) + str(i).zfill(3),
        'query': remove_symbols(q),
        'bert_score': float(bert_score(query, remove_symbols(q)))
    }
    for i, q in enumerate(data[str(qid)])
    ]
    
    specific_queries_list = sorted(specific_queries_list, key=lambda x: x['bert_score'], reverse=True)
    
    data[str(qid)] = {
        'query': query,
        'specific_queries': specific_queries_list
    }

    break

save_path = all_paths[dataset_name]['specified_queries_llm']
    
with open(save_path, "w") as file:
    json.dump(data, file, indent=4)  # Pretty print with indent

os.remove(raw_queries_path)
