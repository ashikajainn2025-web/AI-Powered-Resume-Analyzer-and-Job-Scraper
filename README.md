# AI Resume Analyzer and LinkedIn Scraper using Generative AI

---

## 🚀 Project Overview

In today’s competitive job market, simply having a resume is not enough — it needs to be optimized, targeted, and aligned with industry expectations. This project addresses that challenge by building an intelligent system that analyzes resumes and provides actionable insights to improve employability.

This application combines **Generative AI, Retrieval-Augmented Generation (RAG), and real-time job data extraction** to create a unified platform for resume enhancement and job discovery. It not only evaluates resumes but also bridges the gap between user profiles and available opportunities by integrating LinkedIn job scraping.

The goal is to transform a static resume into a **dynamic, AI-evaluated career asset**.

---

## 🎯 Problem Statement

Many candidates struggle with:
- Understanding why their resume is not shortlisted  
- Identifying missing skills or keywords  
- Aligning their profile with job requirements  
- Finding relevant job opportunities efficiently  

This project aims to solve these problems by delivering **data-driven and AI-powered feedback**.

---

## 💡 Solution Approach

The system leverages:
- **Large Language Models (LLMs)** for contextual understanding  
- **RAG architecture** to improve accuracy and relevance  
- **Vector similarity search (FAISS)** for intelligent data retrieval  
- **Selenium-based scraping** to fetch real-time job listings  

This combination enables both **deep resume analysis** and **practical job recommendations** in a single workflow.

---

## 🛠️ Tech Stack

### 💻 Core Technologies
- Python  
- NumPy, Pandas  

### 🤖 AI & ML
- Large Language Models (LLM)  
- Retrieval-Augmented Generation (RAG)  
- FAISS (Vector Database)  
- Groq API (LLaMA 3 Model)  

### 🌐 Tools & Frameworks
- Streamlit (Frontend UI)  
- LangChain (LLM orchestration)  
- Selenium (Web scraping)  
- Hugging Face  

---

## ⚙️ Installation

```bash
pip install -r requirements.txt

Running the Application
streamlit run app.py
Open in browser:
http://localhost:8501

## Core Features

### Intelligent Resume Analysis
- Extracts and processes resume content  
- Generates a structured summary  
- Identifies key strengths and missing elements  
- Provides actionable improvement suggestions  
- Recommends relevant job roles  

---

### AI-Powered Insights Engine
- Uses LLMs to understand context, not just keywords  
- Implements RAG for more accurate and relevant responses  
- Produces human-like, personalized feedback  

---

### LinkedIn Job Scraper
- Automates job data extraction using Selenium  
- Fetches:
  - Company names  
  - Job titles  
  - Locations  
  - Job descriptions  
  - Direct application links  
- Helps users quickly discover matching opportunities  

---

### Efficient Data Processing
- Uses FAISS for fast similarity search  
- Converts resume data into vector embeddings  
- Retrieves the most relevant content for analysis  

---

### User Experience
- Clean and minimal UI built with Streamlit  
- Simple resume upload and interaction flow  
- Designed for usability and clarity  

---

## System Workflow
1. User uploads resume  
2. Text is extracted using PDF processing  
3. Content is divided into semantic chunks  
4. Embeddings are generated using vector models  
5. Relevant chunks are retrieved via similarity search  
6. LLM generates insights and recommendations  
7. Job scraper fetches matching opportunities  
8. Results are displayed in an interactive interface  

---

## Future Scope
- Resume scoring and benchmarking system  
- ATS compatibility checker  
- Exportable analysis reports (PDF)  
- Multi-platform job aggregation  
- Personalized career roadmap suggestions  
- UI/UX enhancements for better interaction  

---

## Key Learning Outcomes
- Practical implementation of RAG architecture  
- Integration of LLMs in real-world applications  
- Working with vector databases (FAISS)  
- Building end-to-end AI applications  
- Combining AI with web automation (Selenium)  

---

## Acknowledgment

This project was developed by exploring existing ideas and extending them with additional features, improved structure, and enhanced usability to create a more practical and user-focused solution.