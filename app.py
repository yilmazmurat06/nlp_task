import streamlit as st
import os
import uuid
import uuid
from src.ner.inference import ResumeNERProcessor
from src.db.vector_store import VectorStore
from src.llm.matcher import JobMatcherLLM
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Özgeçmiş Analiz Sistemi", layout="wide")

@st.cache_resource
def load_models():
    ner_processor = ResumeNERProcessor()
    vector_store = VectorStore()
    llm_matcher = JobMatcherLLM()
    # Mock data for jobs if vector DB is empty
    jobs = vector_store.get_all_jobs()
    if len(jobs["ids"]) == 0:
        vector_store.add_job_posting(
            job_id="job_1", 
            text="Python ve Docker konusunda en az 2 yıl deneyimli, üniversitelerin mühendislik bölümlerinden mezun backend geliştirici aranıyor."
        )
        vector_store.add_job_posting(
            job_id="job_2", 
            text="React ve Node.js bilen, frontend odaklı fullstack geliştirici aranıyor. İngilizce bilmek şarttır."
        )
    return ner_processor, vector_store, llm_matcher

ner_processor, vector_store, llm_matcher = load_models()

st.title("Özgeçmiş Analizi ve İş İlanı Eşleştirme Sistemi")

st.sidebar.header("İş İlanları")
jobs = vector_store.get_all_jobs()
for i, (job_id, doc) in enumerate(zip(jobs["ids"], jobs["documents"])):
    st.sidebar.markdown(f"**İlan {i+1}:** {doc}")

st.header("Özgeçmiş Yükle")
uploaded_file = st.file_uploader("Lütfen bir özgeçmiş (txt) dosyası yükleyin.", type=["txt"])

if uploaded_file is not None:
    text = uploaded_file.read().decode("utf-8")
    st.subheader("Yüklenen Özgeçmiş")
    st.text(text)
    
    st.subheader("NER Analizi (Nitelik Çıkarımı)")
    with st.spinner("NER Modeli çalışıyor..."):
        attributes = ner_processor.extract_attributes(text)
        st.json(attributes)
        
    st.subheader("İş İlanları ile Eşleşme (LLM Değerlendirmesi)")
    if st.button("Uyumluluğu Değerlendir"):
        with st.spinner("LLM uygunluk skorunu hesaplıyor..."):
            resume_id = str(uuid.uuid4())
            vector_store.add_resume(resume_id=resume_id, text=text, metadata=attributes)
            
            jobs = vector_store.get_all_jobs()
            for doc in jobs["documents"]:
                st.markdown(f"**İş İlanı:** {doc}")
                result = llm_matcher.evaluate_match(attributes, doc)
                
                score = result.get('skor', 0)
                st.metric(label="Uygunluk Skoru", value=f"%{score}")
                st.info(f"**Açıklama:** {result.get('aciklama', '')}")
                st.divider()
