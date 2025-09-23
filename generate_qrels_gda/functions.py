import pyterrier as pt
import json

from utils.utils import save_json,load_json
from sentence_transformers import SentenceTransformer, util
import torch
import pandas as pd


device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/msmarco-MiniLM-L-12-v3", device)
Reranker_tfidf = pt.text.scorer(body_attr="text", wmodel="TF_IDF")

def text_similarity(text1, text2):
    text_1_encoded = model.encode(text1, convert_to_tensor=True)
    text_2_encoded = model.encode(text2, convert_to_tensor=True)
    
    similarity = util.pytorch_cos_sim(text_1_encoded, text_2_encoded).tolist()[0][0]
    return similarity

def lex_score(query, text, model):
    df = pd.DataFrame([{
        "qid": "q1",
        "docno": "d1",
        "query": query,
        "text": text
    }])
    scored = model.transform(df)
 
    raw_score = scored.iloc[0]['score']

    normalized_score = raw_score  / (raw_score + 1) if raw_score > 0 else 0.0
    return normalized_score

def final_sim(query, text, lamda=0.7):
    ss = text_similarity(query, text)
    lex = lex_score(query, text, Reranker_tfidf)
    return lamda * ss + (1-lamda) * lex
