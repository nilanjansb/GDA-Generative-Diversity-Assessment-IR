import json
from typing import Any
import pandas as pd

def load_json(json_path: str) -> dict:
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, json_path: str, indent: int = 4) -> None:
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def build_result(doc_no_list: list, qid, query):
    final_result = {'qid' : [], 'docno' : [], 'query': [], 'rank': [], 'score': []}
    rank = 0

    for doc_no in doc_no_list:
        final_result['qid'].append(qid)
        final_result['docno'].append(doc_no)
        final_result['query'].append(query)
        final_result['rank'].append(rank)
        final_result['score'].append(120/(1+rank))
        rank += 1

    return pd.DataFrame(final_result)
