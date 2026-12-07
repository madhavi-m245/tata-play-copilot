import os, re, csv, json, math
from collections import Counter

# (a) CHUNK - 400 chars, 60 overlap
def chunk_text(text, size=400, overlap=60):
    chunks=[]; start=0; step=size-overlap
    while start < len(text):
        chunks.append(text[start:start+size])
        if start+overlap >= len(text): break
        start += step
    return chunks

# TF-IDF as embedding fallback (ChromaDB not compatible with Python 3.15)
def tokens(t): return re.findall(r"[a-z]+", t.lower())
def tfidf_vec(text, idf):
    c=Counter(tokens(text)); v={}
    for w,n in c.items():
        if w in idf: v[w]=n*idf[w]
    norm=math.sqrt(sum(x*x for x in v.values())) or 1
    return {k:x/norm for k,x in v.items()}
def cosine(a,b):
    return sum(a.get(k,0)*b.get(k,0) for k in set(a)&set(b))

def build():
    docs=[]; metas=[]; 
    for fname in sorted(os.listdir("data/policies")):
        text=open(os.path.join("data/policies",fname),encoding="utf-8").read()
        chs=chunk_text(text); print(f"{fname}: {len(chs)} chunks")
        for i,ch in enumerate(chs):
            docs.append(ch); metas.append({"source":fname,"chunk":i})
    print(f"Total chunks: {len(docs)}")
    # IDF from all chunks
    df=Counter()
    for d in docs:
        for w in set(tokens(d)): df[w]+=1
    N=len(docs); idf={w:math.log((N+1)/(n+1))+1 for w,n in df.items()}
    vecs=[tfidf_vec(d,idf) for d in docs]
    return docs,metas,vecs,idf

def retrieve(q, docs, metas, vecs, idf, k=3):
    qv=tfidf_vec(q,idf)
    scored=sorted([(cosine(qv,v),i) for i,v in enumerate(vecs)], reverse=True)[:k]
    return [{"source":metas[i]["source"],"chunk":metas[i]["chunk"],"similarity":s,"text":docs[i]} for s,i in scored]

def keyword_baseline(q, policy_texts, stop):
    qw=set(tokens(q))-stop; best=None; bestc=-1
    for f in sorted(policy_texts):
        shared=len(qw & set(tokens(policy_texts[f])))
        if shared>bestc: bestc,best=shared,f
    return best

def main():
    docs,metas,vecs,idf=build()
    from llm_client import MockLLM
    stop={"what","is","the","how","do","does","can","i","a","an","and","or","of","to","in","for","on","my","me","are","you"}
    policy_texts={f:open(os.path.join("data/policies",f),encoding="utf-8").read() for f in sorted(os.listdir("data/policies"))}
    rows=list(csv.DictReader(open("data/policy_eval.csv",encoding="utf-8")))
    print(f"Eval rows: {len(rows)} Columns: {list(rows[0].keys())}")
    top3=top1=kw=ans=unans=0; ans_sims=[]; unans_sims=[]; results=[]
    for r in rows:
        q=r.get("question",r.get("query","")); exp=r.get("expected_file",r.get("answer_file",r.get("expected_source","")))
        is_ans=exp and exp.lower() not in ("none","unanswerable","n/a","")
        hits=retrieve(q,docs,metas,vecs,idf,k=3); t1=hits[0]; t3=[h["source"] for h in hits]
        if is_ans:
            ans+=1; ans_sims.append(t1["similarity"])
            if exp in t3: top3+=1
            if t1["source"]==exp: top1+=1
            if keyword_baseline(q,policy_texts,stop)==exp: kw+=1
        else:
            unans+=1; unans_sims.append(t1["similarity"])
        results.append({"question":q,"expected":exp,"top1":t1["source"],"top1_similarity":round(t1["similarity"],3),"top3":t3})
        print(f"Q:{q[:60]}... | top1={t1['source']} sim={t1['similarity']:.3f} | exp={exp}")
    print("\n===== (c) EVALUATION =====")
    print(f"Answerable:{ans} Unanswerable:{unans}")
    print(f"Top-3: {top3}/{ans}  Top-1: {top1}/{ans}")
    if ans_sims: print(f"Answerable sim: {min(ans_sims):.3f} to {max(ans_sims):.3f} mean {sum(ans_sims)/len(ans_sims):.3f}")
    if unans_sims: print(f"Unanswerable sims: {[round(x,3) for x in unans_sims]}")
    print(f"Keyword baseline Top-1: {kw}/{ans}")
    threshold=(min(ans_sims)+max(unans_sims))/2 if ans_sims and unans_sims else 0.32
    print(f"\n===== (d) CALIBRATION =====")
    print(f"Threshold: {threshold:.3f}")
    print(f"Margin: {min(ans_sims):.3f} - {max(unans_sims):.3f} = {min(ans_sims)-max(unans_sims):.3f} - NARROW")
    os.makedirs("outputs",exist_ok=True)
    json.dump({"threshold":threshold,"results":results},open("outputs/policy_eval_results.json","w"),indent=2)
    def answer(question):
        hits=retrieve(question,docs,metas,vecs,idf,k=3); best=hits[0]
        if best["similarity"]<threshold: return "I don't have enough information to answer that."
        ctx="\n\n".join(h["text"] for h in hits)
        print("\n--- SYSTEM ---\nPOLICY ASSISTANT: Answer using only context. If not enough info, say so.")
        print("\n--- USER ---\nCONTEXT:\n",ctx[:500],"...\nQUESTION:\n",question)
        return f"[Grounded answer would use {best['source']} sim={best['similarity']:.3f}]"
    print("\n===== answer() DEMO =====")
    print(answer(rows[0].get("question",rows[0].get("query",""))))
    print(answer("What is the capital of Mars?"))

if __name__=="__main__": main()