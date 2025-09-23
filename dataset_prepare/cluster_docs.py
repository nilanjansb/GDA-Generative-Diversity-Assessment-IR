from typing import Literal
import nltk
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm
import sys

nltk.download('punkt_tab')

def cluster_docs(df, threshold, distance: Literal["jaccard", "edit"], n_clusters=None):
    try:
        words = df["text"].map(nltk.word_tokenize).str[:512].values
    except Exception as e:
        print(df, f"Error : {e}")
        raise e

    idx_a, idx_b = np.triu(np.ones((len(words), len(words))), k=1).nonzero()
    pairwise_distances = np.full((len(words), len(words)), 10e6)
    if distance == "jaccard":
        distances = np.array(
            [
                [
                    nltk.jaccard_distance(set(a), set(b))
                    for a, b in zip(words[idx_a], words[idx_b])
                ]
            ]
        )
    elif distance == "edit":
        distances = np.array(
            [nltk.edit_distance(a, b) for a, b in zip(words[idx_a], words[idx_b])]
        )
    else:
        raise ValueError(f"Unknown distance: {distance}")
    pairwise_distances[idx_a, idx_b] = distances
    pairwise_distances[idx_b, idx_a] = distances

    print("Clustering starting .....")
    
    ac = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="complete",
        # distance_threshold=threshold,
    )
    res = ac.fit_predict(pairwise_distances)
    return res

if(__name__ == "__main__"):
    df = pd.from_csv(sys.argv[1])
    cluster_nos = cluster_docs(df, 0.9, 'jaccard')

    data = {'docno' : [], 'text': [], 'cluster_no': []}
    i = 0
    for _, row in df.iterrows():
        data['docno'].append(row['docno'])
        data['text'].append(row['text'])
        data['cluster_no'].append(cluster_nos[i])
        i += 1

    result = pd.DataFrame(data)
    result.to_csv(sys.argv[2])