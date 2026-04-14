import time
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_extras.add_vertical_space import add_vertical_space
from PyPDF2 import PdfReader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains.question_answering import load_qa_chain

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

import warnings
from dotenv import load_dotenv
import os
warnings.filterwarnings('ignore')


# -------------- Load environment --------------
load_dotenv()
# hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")  # not used directly here, but keeping for completeness


# -------------- Streamlit base config --------------
def streamlit_config():
    st.set_page_config(page_title='Resume Analyzer AI', layout="wide")

    page_background_color = """
    <style>
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    </style>
    """
    st.markdown(page_background_color, unsafe_allow_html=True)
    st.markdown('<h1 style="text-align: center;">Resume Analyzer AI</h1>', unsafe_allow_html=True)


def init_session_state():
    """Ensure required keys exist exactly once per browser session until refresh."""
    defaults = {
        "pdf": None,               # Uploaded file object
        "groq_api_key": "",        # API key
        "pdf_chunks": None,        # Cached chunks from resume
        "summary_cache": None      # Cached summary text
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# -------------- Resume Analyzer --------------
class resume_analyzer:

    @staticmethod
    def pdf_to_chunks(pdf):
        # read pdf and return list of text chunks
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            # PyPDF2 can return None; guard against it
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_text(text=text)
        return chunks

    @staticmethod
    def groq_llm(groq_api_key, chunks, analyze):
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstores = FAISS.from_texts(chunks, embedding=embeddings)
        docs = vectorstores.similarity_search(query=analyze, k=3)

        llm = ChatGroq(
            model_name="llama-3.1-8b-instant",
            api_key=groq_api_key
        )
        chain = load_qa_chain(llm=llm, chain_type='stuff')
        response = chain.run(input_documents=docs, question=analyze)
        return response

    @staticmethod
    def summary_prompt(query_with_chunks):
        query = f'''Need a detailed summarization of the following resume and a concluding section:

{query_with_chunks}
'''
        return query

    @staticmethod
    def strength_prompt(query_with_chunks):
        query = f'''Provide a detailed analysis of the strengths of the resume below and conclude:

{query_with_chunks}
'''
        return query

    @staticmethod
    def weakness_prompt(query_with_chunks):
        query = f'''Provide a detailed analysis of the weaknesses of the resume below and practical improvements to make it better:

{query_with_chunks}
'''
        return query

    @staticmethod
    def job_title_prompt(query_with_chunks):
        query = f'''List suitable job roles (LinkedIn-style titles) based on the resume below:

{query_with_chunks}
'''
        return query


# -------------- LinkedIn Scraper --------------
class linkedin_scraper:

    @staticmethod
    def webdriver_setup():
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')

        # If you run in environments where chrome path is fixed:
        # options.binary_location = '/usr/bin/chromium'
        # driver = webdriver.Chrome(service=Service('/usr/bin/chromedriver'), options=options)

        # Use webdriver_manager by default for portability
        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
        return driver

    @staticmethod
    def get_userinput():
        add_vertical_space(2)
        with st.form(key='linkedin_scarp'):
            add_vertical_space(1)
            col1, col2, col3 = st.columns([0.5, 0.3, 0.2], gap='medium')
            with col1:
                job_title_input = st.text_input(label='Job Title')
                job_title_input = job_title_input.split(',') if job_title_input else []
            with col2:
                job_location = st.text_input(label='Job Location', value='India')
            with col3:
                job_count = st.number_input(label='Job Count', min_value=1, value=1, step=1)

            add_vertical_space(1)
            submit = st.form_submit_button(label='Submit')
            add_vertical_space(1)
        return job_title_input, job_location, job_count, submit

    @staticmethod
    def build_url(job_title, job_location):
        b = []
        for i in job_title:
            x = i.split()
            y = '%20'.join(x)
            b.append(y)
        job_title_param = '%2C%20'.join(b) if b else ''
        link = (
            f"https://in.linkedin.com/jobs/search?keywords={job_title_param}"
            f"&location={job_location}&locationId=&geoId=102713980&f_TPR=r604800&position=1&pageNum=0"
        )
        return link

    @staticmethod
    def open_link(driver, link):
        while True:
            try:
                driver.get(link)
                driver.implicitly_wait(5)
                time.sleep(3)
                driver.find_element(by=By.CSS_SELECTOR, value='span.switcher-tabs__placeholder-text.m-auto')
                return
            except NoSuchElementException:
                continue

    @staticmethod
    def link_open_scrolldown(driver, link, job_count):
        linkedin_scraper.open_link(driver, link)
        for _ in range(0, job_count):
            body = driver.find_element(by=By.TAG_NAME, value='body')
            body.send_keys(Keys.PAGE_UP)
            try:
                driver.find_element(
                    by=By.CSS_SELECTOR,
                    value="button[data-tracking-control-name='public_jobs_contextual-sign-in-modal_modal_dismiss']>icon>svg"
                ).click()
            except Exception:
                pass
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            driver.implicitly_wait(2)
            try:
                driver.find_element(by=By.CSS_SELECTOR, value="button[aria-label='See more jobs']").click()
                driver.implicitly_wait(5)
            except Exception:
                pass

    @staticmethod
    def job_title_filter(scrap_job_title, user_job_title_input):
        user_input = [i.lower().strip() for i in user_job_title_input]
        scrap_title = [i.lower().strip() for i in [scrap_job_title]]
        confirmation_count = 0
        for i in user_input:
            if all(j in scrap_title[0] for j in i.split()):
                confirmation_count += 1
        return scrap_job_title if confirmation_count > 0 else np.nan

    @staticmethod
    def scrap_company_data(driver, job_title_input, job_location):
        company = driver.find_elements(by=By.CSS_SELECTOR, value='h4[class="base-search-card__subtitle"]')
        company_name = [i.text for i in company]

        location = driver.find_elements(by=By.CSS_SELECTOR, value='span[class="job-search-card__location"]')
        company_location = [i.text for i in location]

        title = driver.find_elements(by=By.CSS_SELECTOR, value='h3[class="base-search-card__title"]')
        job_title = [i.text for i in title]

        url = driver.find_elements(by=By.XPATH, value='//a[contains(@href, "/jobs/")]')
        website_url = [i.get_attribute('href') for i in url]

        df = pd.DataFrame(company_name, columns=['Company Name'])
        df['Job Title'] = pd.DataFrame(job_title)
        df['Location'] = pd.DataFrame(company_location)
        df['Website URL'] = pd.DataFrame(website_url)

        df['Job Title'] = df['Job Title'].apply(lambda x: linkedin_scraper.job_title_filter(x, job_title_input))
        df['Location'] = df['Location'].apply(lambda x: x if job_location.lower() in x.lower() else np.nan)

        df = df.dropna()
        df.reset_index(drop=True, inplace=True)
        return df

    @staticmethod
    def scrap_job_description(driver, df, job_count):
        website_url = df['Website URL'].tolist()
        job_description = []
        description_count = 0

        for i in range(0, len(website_url)):
            try:
                linkedin_scraper.open_link(driver, website_url[i])
                driver.find_element(
                    by=By.CSS_SELECTOR,
                    value='button[data-tracking-control-name="public_jobs_show-more-html-btn"]'
                ).click()
                driver.implicitly_wait(5)
                time.sleep(1)
                description = driver.find_elements(
                    by=By.CSS_SELECTOR,
                    value='div[class="show-more-less-html__markup relative overflow-hidden"]'
                )
                data = [i.text for i in description][0] if description else ''
                if len(data.strip()) > 0 and data not in job_description:
                    job_description.append(data)
                    description_count += 1
                else:
                    job_description.append('Description Not Available')
            except Exception:
                job_description.append('Description Not Available')

            if description_count == job_count:
                break

        df = df.iloc[:len(job_description), :]
        df['Job Description'] = pd.DataFrame(job_description, columns=['Description'])
        df['Job Description'] = df['Job Description'].apply(lambda x: np.nan if x == 'Description Not Available' else x)
        df = df.dropna()
        df.reset_index(drop=True, inplace=True)
        return df

    @staticmethod
    def display_data_userinterface(df_final):
        add_vertical_space(1)
        if len(df_final) > 0:
            for i in range(0, len(df_final)):
                st.markdown(f'<h3 style="color: orange;">Job Posting Details : {i+1}</h3>', unsafe_allow_html=True)
                st.write(f"Company Name : {df_final.iloc[i,0]}")
                st.write(f"Job Title    : {df_final.iloc[i,1]}")
                st.write(f"Location     : {df_final.iloc[i,2]}")
                st.write(f"Website URL  : {df_final.iloc[i,3]}")
                with st.expander(label='Job Desription'):
                    st.write(df_final.iloc[i, 4])
                add_vertical_space(3)
        else:
            st.markdown(
                '<h5 style="text-align: center;color: orange;">No Matching Jobs Found</h5>',
                unsafe_allow_html=True
            )

    @staticmethod
    def main():
        driver = None
        try:
            job_title_input, job_location, job_count, submit = linkedin_scraper.get_userinput()
            add_vertical_space(2)
            if submit:
                if job_title_input != [] and job_location != '':
                    with st.spinner('Chrome Webdriver Setup Initializing...'):
                        driver = linkedin_scraper.webdriver_setup()

                    with st.spinner('Loading More Job Listings...'):
                        link = linkedin_scraper.build_url(job_title_input, job_location)
                        linkedin_scraper.link_open_scrolldown(driver, link, job_count)

                    with st.spinner('Scraping Job Details...'):
                        df = linkedin_scraper.scrap_company_data(driver, job_title_input, job_location)
                        df_final = linkedin_scraper.scrap_job_description(driver, df, job_count)

                    linkedin_scraper.display_data_userinterface(df_final)

                elif job_title_input == []:
                    st.markdown(
                        '<h5 style="text-align: center;color: orange;">Job Title is Empty</h5>',
                        unsafe_allow_html=True
                    )
                elif job_location == '':
                    st.markdown(
                        '<h5 style="text-align: center;color: orange;">Job Location is Empty</h5>',
                        unsafe_allow_html=True
                    )
        except Exception as e:
            add_vertical_space(2)
            st.markdown(f'<h5 style="text-align: center;color: orange;">{e}</h5>', unsafe_allow_html=True)
        finally:
            if driver:
                driver.quit()


# -------------- Helper: ensure inputs exist before running --------------
def require_resume_and_key():
    """Return (ok_bool). If False, show a consistent warning."""
    pdf = st.session_state.get("pdf")
    groq_api_key = st.session_state.get("groq_api_key", "")
    if (pdf is None) or (not groq_api_key.strip()):
        st.warning("Please upload your resume and API key on the **Summary** page first.")
        return False
    return True


# -------------- App Pages --------------
streamlit_config()
init_session_state()
add_vertical_space(2)

with st.sidebar:
    add_vertical_space(4)
    option = option_menu(
        menu_title='',
        options=['Summary', 'Strength', 'Weakness', 'Job Titles', 'Linkedin Jobs'],
        icons=['house-fill', 'database-fill', 'pass-fill', 'list-ul', 'linkedin']
    )


# ===== SUMMARY PAGE =====
if option == 'Summary':
    with st.form(key='Summary'):
        add_vertical_space(1)
        pdf = st.file_uploader(label='Upload Your Resume', type='pdf')
        add_vertical_space(1)
        col1, col2 = st.columns([0.6, 0.4])
        with col1:
            groq_api_key = st.text_input(label='Enter GROQ API Key', type='password', value=st.session_state.groq_api_key)
        add_vertical_space(2)
        submit = st.form_submit_button(label='Submit')

    if submit:
        if pdf is not None and groq_api_key.strip() != "":
            # Persist to session
            st.session_state.pdf = pdf
            st.session_state.groq_api_key = groq_api_key

            # Build chunks once and cache
            with st.spinner('Reading and splitting your resume...'):
                st.session_state.pdf_chunks = resume_analyzer.pdf_to_chunks(pdf)

            # Build summary once and cache
            with st.spinner('Generating summary...'):
                summary_prompt = resume_analyzer.summary_prompt(st.session_state.pdf_chunks)
                st.session_state.summary_cache = resume_analyzer.groq_llm(
                    st.session_state.groq_api_key,
                    st.session_state.pdf_chunks,
                    summary_prompt
                )

            st.success("Saved! You can switch to other pages without re-uploading.")
            st.markdown('<h4 style="color: orange;">Summary:</h4>', unsafe_allow_html=True)
            st.write(st.session_state.summary_cache)

        else:
            st.warning("Please upload resume and enter API key.")

    # If already stored earlier, show a small status and (optionally) the last summary
    if (st.session_state.pdf is not None) and st.session_state.groq_api_key.strip():
        st.info("Resume & API key are already saved in this session. Switch tabs freely.")
        if st.session_state.summary_cache:
            with st.expander("Last Generated Summary"):
                st.write(st.session_state.summary_cache)


# ===== STRENGTH PAGE =====
elif option == 'Strength':
    if require_resume_and_key():
        # Ensure chunks exist
        if st.session_state.pdf_chunks is None:
            with st.spinner('Reading and splitting your resume...'):
                st.session_state.pdf_chunks = resume_analyzer.pdf_to_chunks(st.session_state.pdf)

        # Ensure base summary exists
        if st.session_state.summary_cache is None:
            with st.spinner('Generating base summary...'):
                base_summary_prompt = resume_analyzer.summary_prompt(st.session_state.pdf_chunks)
                st.session_state.summary_cache = resume_analyzer.groq_llm(
                    st.session_state.groq_api_key,
                    st.session_state.pdf_chunks,
                    base_summary_prompt
                )

        with st.spinner('Analyzing strengths...'):
            strength_prompt = resume_analyzer.strength_prompt(st.session_state.summary_cache)
            strength = resume_analyzer.groq_llm(
                st.session_state.groq_api_key,
                st.session_state.pdf_chunks,
                strength_prompt
            )

        st.markdown('<h4 style="color: orange;">Strength:</h4>', unsafe_allow_html=True)
        st.write(strength)


# ===== WEAKNESS PAGE =====
elif option == 'Weakness':
    if require_resume_and_key():
        if st.session_state.pdf_chunks is None:
            with st.spinner('Reading and splitting your resume...'):
                st.session_state.pdf_chunks = resume_analyzer.pdf_to_chunks(st.session_state.pdf)

        if st.session_state.summary_cache is None:
            with st.spinner('Generating base summary...'):
                base_summary_prompt = resume_analyzer.summary_prompt(st.session_state.pdf_chunks)
                st.session_state.summary_cache = resume_analyzer.groq_llm(
                    st.session_state.groq_api_key,
                    st.session_state.pdf_chunks,
                    base_summary_prompt
                )

        with st.spinner('Analyzing weaknesses...'):
            weakness_prompt = resume_analyzer.weakness_prompt(st.session_state.summary_cache)
            weakness = resume_analyzer.groq_llm(
                st.session_state.groq_api_key,
                st.session_state.pdf_chunks,
                weakness_prompt
            )

        st.markdown('<h4 style="color: orange;">Weakness and Suggestions:</h4>', unsafe_allow_html=True)
        st.write(weakness)


# ===== JOB TITLES PAGE =====
elif option == 'Job Titles':
    if require_resume_and_key():
        if st.session_state.pdf_chunks is None:
            with st.spinner('Reading and splitting your resume...'):
                st.session_state.pdf_chunks = resume_analyzer.pdf_to_chunks(st.session_state.pdf)

        if st.session_state.summary_cache is None:
            with st.spinner('Generating base summary...'):
                base_summary_prompt = resume_analyzer.summary_prompt(st.session_state.pdf_chunks)
                st.session_state.summary_cache = resume_analyzer.groq_llm(
                    st.session_state.groq_api_key,
                    st.session_state.pdf_chunks,
                    base_summary_prompt
                )

        with st.spinner('Finding job titles...'):
            job_title_prompt = resume_analyzer.job_title_prompt(st.session_state.summary_cache)
            job_title = resume_analyzer.groq_llm(
                st.session_state.groq_api_key,
                st.session_state.pdf_chunks,
                job_title_prompt
            )

        st.markdown('<h4 style="color: orange;">Job Titles:</h4>', unsafe_allow_html=True)
        st.write(job_title)


# ===== LINKEDIN JOBS PAGE =====
elif option == 'Linkedin Jobs':
    # This tool is independent from resume/key and remains as-is
    linkedin_scraper.main()
