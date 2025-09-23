import requests
from dotenv import load_dotenv
import os
import pyterrier as pt
import argparse

from files.all_paths import all_paths

parser = argparse.ArgumentParser(description="Generate extended queries using Mistral LLM")
load_dotenv()

API_KEY = os.getenv("API_KEY")
url = "https://api.mistral.ai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

def extend(query : str):

    payload = {
        "model": "mistral-large-latest",  # or "mistral-small" / "mixtral"
        "messages": [
                    {"role": "user", 
                    "content": (
                    "You are an expert at generating query variations with contextual specificity. "
                    "I will give you a simple question, and your task is to create 5 variations by adding relevant contexts, "
                    "such as different places, situations, or conditions (5-6 words extra per variation),"
                    "while preserving the original intent. Just print the variant queries in ASCII without any style like bold etc\n\n"
                    f"Query: {query}\n\n"
                    "Output Format:\n"
                    "1. variation 1\n"
                    "2. variation 2\n"
                    "3. variation 3\n"
                    "4. variation 4\n"
                    "5. variation 5"
                )}],
        "temperature": 0.7
    }

    response = requests.post(url, headers=headers, json=payload)

    import re

    def extract_queries(text):
        return re.findall(r"\d+\.\s*(.+)", text)

    queries = extract_queries(response.json()['choices'][0]['message']['content'])
    # print("query : ", query)
    # print(queries)

    return queries

def remove_symbols(text):
    # initializing bad_chars_list
    bad_chars = [';',':','!',"*","/","?","'",'"',"-","_",".","%", '(',')','{','}','[',']']
    for i in bad_chars:
        text = text.replace(i, ' ')
    return str(text)

def clean(queries):
    # warnings.simplefilter(action='ignore', category=FutureWarning)
    # pd.options.mode.chained_assignment = None  # default='warn'
    print('Cleaning queries in progress ...')
    for i in range(len(queries)):
        queries.loc[i, 'query'] = remove_symbols(queries['query'][i])
    return queries

parser.add_argument('--dataset-name', type=str, help='Dataset name to use e.g. trecdl19-judged or trecdl20-judged', required=True)
dataset_name = parser.parse_args().dataset_name

dataset = pt.datasets.get_dataset(all_paths[dataset_name]['dataset'])
queries = clean(dataset.get_topics())

import json, time

llm_extened_queries = {}

for i,qid in enumerate(queries['qid'].unique()):
    query = queries['query'].loc[queries['qid']==qid].values[0]

    print(f"{i}. " + query)

    while(True):
        try:
            list_q = extend(query)
            if(len(list_q) < 5 or list_q[0] == ''):
                time.sleep(1.1)
                continue

            llm_extened_queries[str(qid)] = list_q
            time.sleep(0.1)
            print(list_q)
            break
        except Exception as e:
            print(f"Error, so retrying : {e}")

    # break

with open(f"extended_queries_llm_{dataset_name}.json", "w") as file:
    json.dump(llm_extened_queries, file, indent=4)  # Pretty print with indent

