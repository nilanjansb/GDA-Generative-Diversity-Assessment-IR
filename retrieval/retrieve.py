import pyterrier as pt
import pandas as pd
from typing import Literal
from files.all_paths import all_paths

# from pyterrier_colbert.indexing import ColBERTIndexer
# from pyterrier_colbert.ranking import ColBERTFactory
# from pyterrier_colbert.ranking import ColBERTPipeline

def load_model(dataset_name, model_name: Literal["BM25", "ColbertV2"], n=100):
    if(dataset_name not in all_paths):
        raise FileNotFoundError(f"Unknown dataset name: {dataset_name}")
    
    index_ref = pt.IndexFactory.of(all_paths[dataset_name]['index'])

    model = None
    if (model_name == "BM25"):
        model = pt.terrier.Retriever(index_ref, wmodel='BM25', num_results=n)
    elif (model_name == "ColbertV2"):
        # factory = ColBERTFactory.from_prebuilt("msmarco-passage")  # prebuilt ColBERT
        # colbert = factory.query_encoder()
        # colbert_retriever = ColBERTPipeline(factory, num_results=n)
        # model = colbert_retriever
        pass
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model

if __name__ == "__main__":
    model = load_model("trecdl19-judged", "ColbertV2", 2)
    query_df = pd.DataFrame([{"qid": "q1", "query": "what is query diversification"}])

    # Retrieve directly
    results = model.transform(query_df)
    print(results)
