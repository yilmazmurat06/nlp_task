from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import os
import json
from dotenv import load_dotenv

load_dotenv()

class JobMatcherLLM:
    def __init__(self):
        # Open source model api via openai compatibility or real OpenAI
        api_key = os.getenv("OPENAI_API_KEY", "dummy-key")
        base_url = os.getenv("LLM_BASE_URL", None)
        model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
        
        if base_url:
            self.llm = ChatOpenAI(api_key=api_key, base_url=base_url, model=model, temperature=0.1)
        else:
            self.llm = ChatOpenAI(api_key=api_key, model=model, temperature=0.1)

        self.prompt_template = PromptTemplate(
            input_variables=["resume_attributes", "job_description"],
            template="""
                Sen bir İnsan Kaynakları asistanısın. Aşağıda bir adayın özgeçmişinden çıkarılan nitelikler (NER çıktıları) ve bir iş ilanı metni verilmiştir.
                Lütfen adayın nitelikleri ile iş ilanının gereksinimlerini karşılaştırarak 0 ile 100 arasında bir uygunluk skoru hesapla.
                Ayrıca bu skorun nedenini kısa bir şekilde açıkla. 
                Çıktıyı sadece JSON formatında ver.

                Özgeçmiş Nitelikleri:
                {resume_attributes}

                İş İlanı:
                {job_description}

                JSON Formatı:
                {{
                    "skor": <0-100 arasi sayi>,
                    "aciklama": "<neden uyumlu veya uyumsuz olduğuna dair kisa aciklama>"
                }}
                """
        )

    def evaluate_match(self, resume_attributes, job_description):
        """
        NER modelinden gelen nitelikler ile is ilanı metnini karşilaştırır.
        """
        try:
            chain = self.prompt_template | self.llm
            result = chain.invoke({
                "resume_attributes": json.dumps(resume_attributes, ensure_ascii=False),
                "job_description": job_description
            })
            
            content = result.content
            # parse json
            parsed_result = json.loads(content)
            return parsed_result
        except Exception as e:
            # Fallback if parse fails or API fails
            print(f"LLM Error: {e}")
            return {"skor": 0, "aciklama": f"Değerlendirme yapılamadı. Hata: {str(e)}"}
