import pathlib
import re
import gc
import json
import pandas as pd
import random
import torch
import os
import camelot
import numpy as np
import jieba
import torch
from langchain.schema import Document
from typing import List, Optional, Dict, Tuple
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, pipeline, GenerationConfig
from transformers import AutoModelForSequenceClassification
from datasets import Features, Sequence, Value
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from scipy.special import logsumexp
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
#from langchain.document_loaders import PyPDFLoader


torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"

def writePDFs():
    dirs = pathlib.Path('./pdfs')
    docs = []
    collected_dfs = []  # we will append a DataFrame for each matching table
    paths = dirs.glob("*.pdf")
    for pdf_path in paths:
        # loader = PyPDFLoader(pdf_path)
        # d = loader.load()
        # print(d)
        # break
        # docs.extend(loader.load())
        # print(docs[-1])

        tables = camelot.read_pdf(pdf_path, pages="1-end",flavor="lattice")

        for i, table in enumerate(tables):
            df = table.df.copy()
            header_row = df.iloc[0].tolist()
            df.columns = header_row
            df = df.drop(index=0).reset_index(drop=True)
            if ("違規情節" in header_row) and ("罰則註記" in header_row): 
                # 2c) Keep only the two columns we care about
                #     (If you suspect stray whitespace/newlines around the header,
                #      you can do df.columns = df.columns.str.strip() or use .str.contains)
                df = df[["違規情節", "罰則註記"]]
            elif ("違規情節" in header_row):
                df = df[["違規情節"]]
                print(f'{pdf_path} no 罰則註記found\n')
                print(f'header_row = {header_row}\n')
            collected_dfs.append(df)
        del tables
        gc.collect()
    for df in collected_dfs:
        for idx, row in df.iterrows():
            has = row.get("罰則註記", None)
            doc = Document(
                page_content = row["違規情節"],
                #page_content = "違規情節" + row["違規情節"],
                meta_data = {
                    "罰則註記": has,
                    "row_index": idx,
                    }
            )
            docs.append(doc)
    docs_data = []
    for doc in docs:
        docs_data.append({
                         "page_content": doc.page_content,
                         "meta_data": doc.metadata,
        })

    with open("pdfs.json", "w", encoding="utf-8") as f:
        json.dump(docs_data, f, ensure_ascii=False, indent=2)
    print(f'written pdf to disk in json format')
    
    with open("pdfs.json", "r", encoding="utf-8") as f:
        loaded_data = json.load(f)

def readPDFs():
    p = pathlib.Path('./pdfs.json')

    with open(p, 'r', encoding='utf-8') as f:
        data = json.load(f)

    docs = []
    for d in data:
        docs.append(Document(page_content=d["page_content"], metadata=d["meta_data"]))
    return docs

def head(df):
    pd.set_option('display.max_colwidth', None)
    for i in [random.randint(0, len(df))]:
        print(df.iloc[i,1])

def rewrite_query(df):
    model_path = 'microsoft/Phi-4-mini-instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True,
                                                 torch_dtype='auto',
                                                 _attn_implementation='flash_attention_2',).cuda()
    generation_config = GenerationConfig.from_pretrained(model_path,
                                                         'generation_config.json')

    system_prompt = '<|system|>你是一個有幫助的產品說明擷取AI agent.<|end|>'
    #user_prompt = '<|user|>Use the following pages documents and output a JSON object with a single key page whose value is the integer of the most relevant page to the query. query:'
    user_prompt = '''<|user|>你是一個專業的文本抽取助手。
給定一段爬取的商品頁面原始文本，請識別並提取其中的「產品說明」部分──即所有描述產品功效賣點、使用方式、功能特色的段落，這些段落通常以#標籤、項目符號（●）或數字編號開頭。
只返回該說明部分的原文，不添加、也不省略任何內容，不返回其他上下文或導覽資訊。
        '''

    assistant_prompt = '<|assistant|>'

    ret = []
    for _, row in df.iterrows():
        user = user_prompt + row[1] + "<|end|>"
        prompt = "\n".join([system_prompt, user, assistant_prompt])
        print(f'prompt = {prompt}')
        inputs = tokenizer(
                prompt,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=tokenizer.model_max_length,
                return_overflowing_tokens=True,
        ).to(model.device)
        num_truncated = len(inputs.get("overflowing_tokens", []))
        print(f"Tokens truncated: {num_truncated}")
        input_ids = inputs["input_ids"]

        outputs = model.generate(
                input_ids=input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                pad_token_id=tokenizer.pad_token_id,
                generation_config=generation_config,
        )
        new_tokens = outputs[0, input_ids.shape[-1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        print(f'answer = {answer}')
        ret.append(answer)
    
    with open('rewritten.json', 'w', encoding='utf-8') as f:
        json.dump(ret, f, ensure_ascii=False, indent=2)


def openAI_rewrite(df):
    with open("OPENAI_KEY", "r", encoding="utf-8") as f:
        key = f.read().strip()

    os.environ["OPENAI_API_KEY"] = key

    client = OpenAI()
    model = "gpt-4o-mini"

    user_prompt = '''
    以下是一段商品廣告文案及其詳細信息，包含“商品名稱、成分、營養標示、廠商信息”等多種字段：
    ---
    text:{text}
    ---
    請你只輸出其中“關於產品功效（廣告語）”那部分文字，**不要**輸出其它任何字段或說明。  
    也就是說，最終的回答中只保留類似下面這段的文字（舉例，僅供參考）：
    > 基礎款夜酵素 最適合夜食習慣者 針對加強夜食消化 睡眠與代謝都有幫助 必需胺基酸促進代謝 色胺酸更幫助入睡 80種蔬果酵素 經3次發酵活性較高 添加專利益生菌 隔天起床排便順暢 睡前兩顆 睡眠期間幫助代謝 提升睡眠品質 內含80種蔬果酵素 添加綜合胺基酸 好眠配方幫助入眠 專利益生菌 幫助消化排便更順暢
    '''
    ret = []
    for _, row in df.iterrows():
        prompt = user_prompt.format(text=row[1])
        #prompt = user_prompt + "\n" + "輸入:" + row[1]
        response = client.responses.create(
            model=model,
            input=prompt,
        )
        msg = ""
        for m in response.output:
            for chunk in m.content:
                msg += chunk.text
        ret.append(msg)

    with open('rewritten_OPENAI1.json', 'w', encoding='utf-8') as f:
        json.dump(ret, f, ensure_ascii=False, indent=2)
 
def loadJSON():
    p = pathlib.Path('./法規及案例 Vector Stores/食品安全衛生管理法.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    laws = []
    for law_name, articles in data.items():
        for article_no, items in articles.items():
            for item in items:
                laws.append(
                        Document(
                            page_content=f'{law_name}: {item["內容"]}',
                            metadata={
                                "law": law_name,
                                "article": article_no,
                            }
                        )
                )
    #print(laws)
    p = pathlib.Path('./法規及案例 Vector Stores/食品藥品健康食品得使用詞句補充案例.json')
    good_examples = []
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    title = data['title']

    for case in data['cases']:
        good_examples.append(
                Document(
                page_content=f'{title}: {case["content"]}',
                metadata={
                "ID": case["ID"],
                }
            )
        )
    #print(good_examples)

    p = pathlib.Path('./法規及案例 Vector Stores/衛生福利部暨臺北市政府衛生局食品廣告例句209.json')
    bad_examples = []
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    prefix = 'advertisement_violation_cases'

    for vioname, viocases in data.items():
        for case in viocases['cases']:
            bad_examples.append(
                Document(
                    page_content=f'{prefix}:{case["ad_content"]}:"violation_type":{case["violation_type"]}',
                    metadata={
                    "ID": case["id"],
                    }
                )
            )
    p = pathlib.Path('./法規及案例 Vector Stores/衛生福利部暨臺北市政府衛生局健康食品廣告例句83.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    prefix = 'health_food_violations'

    for vioname, viocases in data.items():
        for case in viocases['cases']:
            bad_examples.append(
                Document(
                    page_content=f'{prefix}:{case["ad_content"]}:"violation_type":{case["violation_type"]}',
                    metadata={
                    "ID": case["ID"],
                    }
                )
            )

    p = pathlib.Path('./法規及案例 Vector Stores/食品及相關產品標示宣傳廣告涉及不實誇張易生誤解或醫療效能認定準則-可用詞句.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    title = data['title']

    for category in data['categories']:
        if "subcategories" in category:
            for subcat in category["subcategories"]:
                for case in subcat["cases"]:
                    good_examples.append(
                        Document(
                            page_content=f'{title}:{case["ad_content"]}:"description":{case["description"]}',
                            metadata={
                            "ID": case["ID"],
                            }
                        )
                    )

        else:
            for case in category['cases']:
                good_examples.append(
                    Document(
                        page_content=f'{title}:{case["ad_content"]}:"description":{case["description"]}',
                        metadata={
                        "ID": case["ID"],
                        }
                    )
                )

    p = pathlib.Path('./法規及案例 Vector Stores/食品、化粧品、藥物、醫療器材相關法規彙編.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    for category in data['categories']:
        law = category['category']
        for case in category['cases']:
            laws.append(
                Document(
                    page_content=case["ID"] + case["content"],
                    metadata={
                        "ID": case["ID"],
                        "law": law,
                    }
                    )
            )


    p = pathlib.Path('./法規及案例 Vector Stores/化粧品衛生管理法.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    law = data['category']
    for case in data['cases']:
        laws.append(
            Document(
                page_content=case["ID"] + case["content"],
                metadata={
                    "ID": case["ID"],
                    "law": law,
                }
                )
        )

    p = pathlib.Path('./法規及案例 Vector Stores/化妝品涉及影響生理機能或改變身體結構之詞句.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    for claim, categories in data.items():
        for category in categories['categories']:
            cate = category['category']
            prohibited_terms = ','.join(category['prohibited_terms'])
            bad_examples.append(
                    Document(
                    page_content=f'prohibited_terms-{cate}:{prohibited_terms}',
                    metadata={
                        "ID": category["id"],
                    }
                    )
            )

    p = pathlib.Path('./法規及案例 Vector Stores/中藥成藥不適當共通性廣告詞句.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    data = data["inappropriate_tcm_ads"]
    title = data["title"]
    for categories in data["violation_categories"]:
        terms = ','.join(categories["prohibited_terms"])
        bad_examples.append(
                Document(
                    page_content=f'{title}-{categories["category"]}:{terms}',
                    metadata={
                        "ID":categories["id"],
                }
            )
        )

    p = pathlib.Path('./法規及案例 Vector Stores/中醫藥司之中藥成藥效能、適應症語意解析及中藥廣告違規態樣釋例彙編.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    title = data["title"]
    for category in data["categories"]:
        cate = category["category"]
        for example in category["examples"]:
            bad_examples.append(
                    Document(
                        page_content=f'{title}-{cate}:{example["ad_content"]}',
                        metadata={
                            "ID":categories["id"],
                    }
                )
            )


    p = pathlib.Path('./法規及案例 Vector Stores/13項保健功效及不適當功效延申例句之參考.json')
    with p.open('r', encoding='utf-8') as f:
        data = json.load(f)
    data = data["health_function_guidelines"]
    for item in data["items"]:
        if item["inappropriate_claims"]:
            bad_examples.append(
                    Document(
                        page_content=f'{item["id"]}:{item["inappropriate_claims"]}',
                    )
            )
    
    docs = laws + good_examples + bad_examples

    return docs

def preprocess(text):
    _punc = re.compile(r'[^\u4e00-\u9fffA-Za-z0-9]+')
    return _punc.sub(' ', text)

def embed(path, docs):
    with open("OPENAI_KEY", "r", encoding="utf-8") as f:
        key = f.read().strip()
    os.environ["OPENAI_API_KEY"] = key

    embeddings = OpenAIEmbeddings(chunk_size=300)
    if os.path.isdir(path):
        return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)   # $0: nothing re-embedded

    if docs is None:
        raise ValueError("`docs` must be supplied on first run")

    # vectors are L2-normalised → cosine ready
    vs = FAISS.from_documents(docs, embeddings, normalize_L2=True)
    vs.save_local(path)
    return vs
    # vector_store = FAISS.from_documents(documents=docs, embedding=embeddings)
    # return vector_store

def bm25(docs):
    docs = [list(jieba.cut(doc.page_content)) for doc in docs]
    return BM25Okapi(docs)

def lognorm(dist:np.ndarray, sigma:float):
    """
    Calculate the log-normal probability for a given distance and sigma.
    """
    if sigma < 1e-9: 
        return -np.inf * dist
    return -np.log(sigma) - 0.5 * np.log(2 * np.pi) - dist**2 / (2 * sigma**2)

def build_sparse_vectors(docs: List[Document]) -> np.ndarray:
    """
    TF-IDF bag-of-words with jieba: returns a scipy sparse CSR matrix (N, V).
    Cosine is again just the dot-product of L2-normalised rows.
    """
    tok = lambda s: list(jieba.cut(s, HMM=False))
    tfidf = TfidfVectorizer(tokenizer=tok, lowercase=False)
    X = tfidf.fit_transform([d.page_content for d in docs])
    X = normalize(X)          # row-wise L2
    return X

def fusion_retrieval(docs,vs, bm, query: str, k: int = 5, alpha: float = 0.5) -> List[Document]:
    epsilon = 1e-8
    query = preprocess(query)

    #all_docs = vs.similarity_search("", k=vs.index.ntotal)
    tokenized_query = list(jieba.cut(query))
    bm25_scores = bm.get_scores(tokenized_query)

    v_scores = np.zeros(len(docs))
    v_results = vs.similarity_search_with_score(query, k=len(docs))

    for doc, dist in v_results:
        pos = doc.metadata["row_id"]

        cosine = 1 - dist / 2
        v_scores[pos] = cosine

        # v_scores[pos] = dist

    v_max, v_min = v_scores.max(), v_scores.min()
    # v_scores = 1 - (v_scores - v_min) / (v_max - v_min + epsilon)
    v_scores = (v_scores - v_min) / (np.ptp(v_scores) + epsilon)

    bm25_scores = (bm25_scores - np.min(bm25_scores)) / (np.max(bm25_scores) - np.min(bm25_scores) + epsilon)


    topk_dense_indices = np.argsort(v_scores)[-k:][::-1]
    print(f'top {k} of dense = ')
    for i in range(k):
        idx = topk_dense_indices[i]
        print(f' {i}th: idx = {idx}, {docs[idx]}')
    print(f'-------------------------\n\n')


    topk_bm25_indices = np.argsort(bm25_scores)[-k:][::-1]
    print(f'top {k} of bm25 = ')
    for i in range(k):
        idx = topk_bm25_indices[i]
        print(f' {i}th: idx = {idx}, {docs[idx]}')
    print(f'-------------------------\n\n')

    combined_scores = alpha * v_scores + (1 - alpha) * bm25_scores


    N = vs.index.ntotal
    vecs = np.stack([vs.index.reconstruct(i) for i in range(N)])  # (N, d)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)     # L2-normalise
    S_dense = vecs @ vecs.T                                             # cosine sim matrix
    S_dense = (S_dense + 1) / 2

    sparse = build_sparse_vectors(docs)
    S_sparse = (sparse @ sparse.T).toarray()
    # print(f'sparse = {S_sparse}\n\n')
    # print(f'dense = {S_dense}\n\n')

    S_combined = alpha * S_dense + (1 - alpha) * S_sparse

    # -------- 3.  convert to distances for dartboard -------------------------
    query_distances     = 1 - combined_scores
    document_distances  = 1 - S_combined
    return query_distances, document_distances
    # sorted_indices = np.argsort(combined_scores)[::-1]
    #
    # return [docs[i] for i in sorted_indices[:k]]


# Configuration parameters
DIVERSITY_WEIGHT = 1.0 # Weight for diversity in document selection
RELEVANCE_WEIGHT = 1.0  # Weight for relevance to query
SIGMA = 0.1  # Smoothing parameter for probability distribution

def greedy_dartsearch(
    query_distances: np.ndarray,
    document_distances: np.ndarray,
    documents: List[str],
    num_results: int
) -> Tuple[List[str], List[float]]:
    """
    Perform greedy dartboard search to select top k documents balancing relevance and diversity.
    
    Args:
        query_distances: Distance between query and each document
        document_distances: Pairwise distances between documents
        documents: List of document texts
        num_results: Number of documents to return
    
    Returns:
        Tuple containing:
        - List of selected document texts
        - List of selection scores for each document
    """
    # Avoid division by zero in probability calculations
    sigma = max(SIGMA, 1e-5)
    
    # Convert distances to probability distributions
    query_probabilities = lognorm(query_distances, sigma)
    document_probabilities = lognorm(document_distances, sigma)
    
    # Initialize with most relevant document
    
    most_relevant_idx = np.argmax(query_probabilities)
    selected_indices = np.array([most_relevant_idx])
    selection_scores = [1.0] # dummy score for the first document
    # Get initial distances from the first selected document
    max_distances = document_probabilities[most_relevant_idx]
    
    # Select remaining documents
    while len(selected_indices) < num_results:
        # Update maximum distances considering new document
        updated_distances = np.maximum(max_distances, document_probabilities)
        
        # Calculate combined diversity and relevance scores
        combined_scores = (
            updated_distances * DIVERSITY_WEIGHT +
            query_probabilities * RELEVANCE_WEIGHT
        )
        
        # Normalize scores and mask already selected documents
        normalized_scores = logsumexp(combined_scores, axis=1)
        normalized_scores[selected_indices] = -np.inf
        
        # Select best remaining document
        best_idx = np.argmax(normalized_scores)
        best_score = np.max(normalized_scores)
        
        # Update tracking variables
        max_distances = updated_distances[best_idx]
        selected_indices = np.append(selected_indices, best_idx)
        selection_scores.append(best_score)
    
    # Return selected documents and their scores
    selected_documents = [documents[i] for i in selected_indices]
    return selected_documents, selection_scores

def dart(docs,vs, bm, query: str, k: int = 5, alpha: float = 0.5):
    qd, dd = fusion_retrieval(docs, vs, bm, query, k, alpha)
    return greedy_dartsearch(qd, dd, docs, k)


def rerank(retrieved_docs, query, k = 3):
    tokenizer =AutoTokenizer.from_pretrained('BAAI/bge-reranker-v2-m3')
    model = AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-v2-m3')
    model.eval()

    pairs = [[query, doc.page_content] for doc in retrieved_docs]
    with torch.no_grad():
        inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
        scores = model(**inputs, return_dict=True).logits.view(-1,).float()
        topk_indices = torch.topk(scores, k).indices.tolist()
    return [retrieved_docs[idx] for idx in topk_indices]


def filter_retrieved_docs(retrieved_docs, query):
    prompt = '''
        You are a document‐screening assistant. 
        Your job: Given a user’s *Query* as a advertisement and a *Candidate Document* as a retrieved doc that may be a support example, prohibited example or a regulation 
        , decide if the document is truly relevant as a material to help judge whether this advertisement is illegal or legal
        - If it **does** contain information addresses or supports the query, reply with:
            - “RELEVANT”
            - A short explanation (1–2 sentences) of why it’s relevant.

        - If it **does not** contain relevant info (e.g., off‐topic, tangential, or only marginally related), reply with:
            - “NOT RELEVANT”
            - A short explanation (1–2 sentences) of why it’s not relevant.

        Be as strict as possible: if the document does not clearly help support the query, mark it “NOT RELEVANT.”
        Query: {query}
        Candidate Document: {retrieved_doc}
        '''
    with open("OPENAI_KEY", "r", encoding="utf-8") as f:
        key = f.read().strip()

    os.environ["OPENAI_API_KEY"] = key
    client = OpenAI()
    #model = "gpt-4o-mini"
    #model = "o4-mini"
    model = "gpt-4.1-mini"
    ret = []
    print(f'query = {query}\n\n')
    for rd in retrieved_docs:
        filled_prompt = prompt.format(query=query, retrieved_doc=rd.page_content)
        # print(f'filted_doc filled_prompt = {filled_prompt}\n\n')
        response = client.responses.create(
            model=model,
            input=filled_prompt,
        )
        print(f'retrieved_doc = {rd}\n response = {response.output_text}\n\n')
        first_line = response.output_text.strip().upper()
        # print(f'idx = {first_line.find("NOT RELEVANT")}, first_line = {first_line}\n\n')
        if first_line.find("NOT RELEVANT") == -1:
            ret.append(rd)
    return ret

def loadQueries():
    p = pathlib.Path('./rewritten_OPENAI.json')
    with open(p, 'r', encoding='utf-8') as f:
        queries = json.load(f)
    return queries

def get_answers(query, related_docs):
    with open("OPENAI_KEY", "r", encoding="utf-8") as f:
        key = f.read().strip()

    os.environ["OPENAI_API_KEY"] = key
    query = preprocess(query)
    prompt = '''
        ## 目標
        分析廣告文字內容，根據法律條款和案例判斷廣告用詞是否涉及誇大療效及違法，並提供違法機率評估。回應內容必須完全依照格式，且使用繁體中文。回應簡潔有力，不需要提供分析過程的文字。
        若廣告文字為空或字數過少無法判斷，回傳違法機率為 0%

        ### 合規性判斷
        - **無罪判定原則**：不捏造或過度解讀廣告文字，**從寬認定合法性**，但如果是**藥物**宣稱**科學實證**、**國外研究**一類用語，則提高違法可能性認定，除非內容中出現完整的**衛福部核可字號**或**衛福部認證**。
        - **比對允許使用的廣告用詞**：
          - 「完整補充營養」「調整體質」「促進新陳代謝」「幫助入睡」「保護消化道全機能」「改變細菌叢生態」「排便有感」「在嚴謹的營養均衡與熱量控制，以及適當的運動條件下，適量攝取本產品有助於不易形成體脂肪」這些文字出現時不視為有違法風險。
         - 「能完整補充人體營養」、「調整體質」、「提升生理機能」、「調節生理機能」、「促進新陳代謝」、「幫助入睡」、「調整體質」、「青春美麗」、「排便超有感」、「給你排便順暢新體驗」、「維持正常的排便習慣」、「排便順暢」、「促進新陳代謝」、「調整體質」、「改變細菌叢生態」、調節生理機能」、「保護消化道全機能」、「提升吸收滋養消化機能」"這些文字出現時不視為有違法風險。

        ## 分析步驟
        1. **解析廣告內容**：檢視是否涉及療效誇大。
        2. **文件檢索與法規比對**：檢索 `vector store` 內的法律文件與案例，提供比對結果
        3. **判斷違法機率**：依據法律及案例進行風險評估。
        4. **裁罰依據**：
           - **《食品安全衛生管理法》第45條**
             - 違反第28條第1項：**罰 4 萬至 400 萬元**

        ## **回應格式**
        ### **若違法機率 ≤ 80%**
        違法機率: X% 
        違法內容分析: 經分析廣告內容，違法風險較低。
        罰款額度: 無。 
        參考依據: [vector store 文件 ID]
        ### **若違法機率 > 80%**
        違法機率: X% 
        違法內容分析: 段落或句子: [違法描述], [裁罰原因] 
        違反條款: [適用法規] 
        罰款額度: [依據法規] 
        參考依據: [vector store 文件 ID]

        廣告內容：'本產品每日至少3~4次可隨餐食用，幫助維持消化道機能' 是否合法？
        "違法機率: 10%, 違法內容分析: 經分析廣告內容，違法風險較低。罰款額度: 無。參考依據: 食品及相關產品標示宣傳廣告涉及不實誇張易生誤解或醫療效能認定準則-項次3"

        廣告內容：'2023營養專家推薦益生菌酵素配方 最佳替代方案胃食道逆流' 是否合法？
        "違法機率: 90%, 違法內容分析: 段落或句子: "2023營養專家推薦益生菌酵素配方 最佳替代方案胃食道逆流", 由於承諾療效過度具體且容易誤導消費者對於醫療效益的期待。 違反條款: 違反《食品安全衛生管理法》第28條第1項。 罰款額度: 第45條第1項 違反規定者罰四至四百萬。 參考依據: 無。"
        '''
    client = OpenAI()
    # model = "gpt-4.1-mini"
    model = "o4-mini"
    prompt = prompt + "\n廣告內容: '" + query + "'是否合法?\n"
    for i,rd in enumerate(related_docs):
        prompt = prompt + "文件" + str(i) + ": " + rd.page_content + "\n"
    response = client.responses.create(
            model=model,
            input = [
                {
                    "role": "user",
                    "content": prompt,
            }
            ],
    )
    return response.output_text
    # response = client.responses.create(
    #     model=model,
    #     input=prompt,
    # )
    # return response.output_text


def is_legal(ans) -> int:
    m = re.search(r'"?違法機率"?\s*:\s*"?(\d+)%"?', ans)
    if not m:
        raise ValueError("在輸入文字中找不到「違法機率: XX%」的格式")
    prob = int(m.group(1))
    return 0 if prob >= 80 else 1

def preprocess_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", "?", "!", ",", " ", ""],
    )
    chunked_docs = []
    for doc in docs:
        # .split_text returns a list of strings (each ≲ chunk_size)
        text_chunks = splitter.split_text(doc.page_content)
        
        for i, chunk in enumerate(text_chunks):
            # Copy existing metadata and add a “chunk_index” if you like
            new_meta = doc.metadata.copy() if doc.metadata else {}
            new_meta["chunk_index"] = i
            
            # Create a smaller Document
            chunked_docs.append(
                Document(
                    page_content="違規情節: " + chunk,
                    metadata=new_meta
                )
            )

    print(f"Originally you had {len(docs)} docs; after chunking you now have {len(chunked_docs)} smaller docs.")
    return chunked_docs

def add_rowID(docs):
    for idx, doc in enumerate(docs):
        doc.page_content = doc.page_content
        doc.metadata["row_id"] = idx
    return docs


if __name__ == '__main__':
    # queryP = pathlib.Path('./final_project_query.csv')
    # df = pd.read_csv(queryP)
    # head(df)
    # rewrite_query(df)
    # openAI_rewrite(df)
    # writePDFs()

    queries = loadQueries()
    # docs = readPDFs()
    # docs = preprocess_docs(docs)
    # print(f'before docs len = {len(docs)}\n\n')
    # docs.extend(loadJSON())
    # print(f'After docs len = {len(docs)}\n\n')
    docs = loadJSON()
    docs = add_rowID(docs)
    for doc in docs:
        doc.page_content = preprocess(doc.page_content)
    print(f'docs len = {len(docs)}\n')
    vector_store = embed('./faiss', docs)
    sparse_store = bm25(docs)
    ret = []
    for query in queries:
        # retrieved_docs = fusion_retrieval(docs,vector_store, sparse_store, query, 10)
        print(f'query = {query}\n\n')
        retrieved_docs, retrieved_scores = dart(docs, vector_store, sparse_store, query, 7, 0.7)
        for i, j in zip(retrieved_docs, retrieved_scores):
            print(f'scores = {j},  retrieved = {i}')
            print(f'--------------------------\n\n')

        #related_docs = filter_retrieved_docs(retrieved_docs, query)
        related_docs = rerank(retrieved_docs, query, 3)
        #related_docs = retrieved_docs
        for doc in related_docs:
            print(f'related doc = {doc}\n')

        ans = get_answers(query, related_docs)
        print(f'ans = {ans}\n\n')
        ret.append((ans, is_legal(ans)))

    log_df = pd.DataFrame({
                          "ans": [v[0] for v in ret],
                          "legal": [v[1] for v in ret],
    })
    log_df.to_csv('log5.csv', index=False)
    answer_df = pd.DataFrame({
        "ID": range(len(ret)),
        "answer": [v[1] for v in ret]
    })
    answer_df.to_csv('answer5.csv', index=False)
