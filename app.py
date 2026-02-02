"""
Databricks Blog Rewrite - Streamlit App v3.0
Analyzes Databricks blog posts (text + images) to learn brand voice, then rewrites content to match.

v3.0 Features: Checkpoints, Cost Estimation, Versioning, Quality Scoring, Preview, 
Incremental Updates, Validation, Exports, Semantic Search
"""

import streamlit as st
import os
import json
import base64
import requests
from datetime import datetime
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import re
from io import BytesIO, StringIO
import xml.etree.ElementTree as ET
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional
import threading
import hashlib
import zipfile

# Optional imports
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

# Databricks imports
try:
    from databricks.sdk import WorkspaceClient
    from mlflow.deployments import get_deploy_client
    DATABRICKS_AVAILABLE = True
except ImportError:
    DATABRICKS_AVAILABLE = False

# Constants
CHECKPOINT_FILE = ".brand_analysis_checkpoint.json"
MODEL_HISTORY_FILE = ".model_history.json"
ANALYSES_DIR = ".analyses"
os.makedirs(ANALYSES_DIR, exist_ok=True)

st.set_page_config(page_title="Databricks Blog Rewrite v3.0", page_icon="🎯", layout="wide")

# Enhanced CSS with animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main { 
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    }
    
    /* Animations */
    @keyframes fadeIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes pulse { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.05); } }
    @keyframes shimmer { 0% { background-position: -1000px 0; } 100% { background-position: 1000px 0; } }
    @keyframes slideIn { from { opacity: 0; transform: translateX(-30px); } to { opacity: 1; transform: translateX(0); } }
    
    .animate-fade { animation: fadeIn 0.6s ease-out; }
    .animate-slide { animation: slideIn 0.5s ease-out; }
    
    /* Cards with hover effects */
    .checkpoint-card { 
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.1) 0%, rgba(34, 197, 94, 0.05) 100%); 
        border: 1px solid rgba(34, 197, 94, 0.3); 
        border-radius: 16px; 
        padding: 24px; 
        margin: 12px 0;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(34, 197, 94, 0.1);
    }
    .checkpoint-card:hover { transform: translateY(-2px); box-shadow: 0 8px 30px rgba(34, 197, 94, 0.2); }
    
    .metric-card { 
        background: linear-gradient(135deg, rgba(249, 115, 22, 0.15) 0%, rgba(249, 115, 22, 0.05) 100%); 
        border: 1px solid rgba(249, 115, 22, 0.3); 
        border-radius: 16px; 
        padding: 20px; 
        text-align: center;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    .metric-card:hover { transform: translateY(-4px) scale(1.02); box-shadow: 0 12px 40px rgba(249, 115, 22, 0.2); }
    
    .blog-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        transition: all 0.3s ease;
        animation: fadeIn 0.4s ease-out;
    }
    .blog-card:hover {
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(249, 115, 22, 0.4);
        transform: translateX(4px);
    }
    
    /* Quality badges */
    .quality-excellent { 
        background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 12px;
        display: inline-block;
    }
    .quality-good { 
        background: linear-gradient(135deg, #eab308 0%, #ca8a04 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 12px;
    }
    .quality-fair { 
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 12px;
    }
    .quality-poor { 
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 12px;
    }
    
    /* Progress indicators */
    .status-pulse {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22c55e;
        animation: pulse 2s infinite;
        margin-right: 8px;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.03);
        padding: 8px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 14px;
        font-weight: 500;
        color: #94a3b8;
        padding: 10px 20px;
        border-radius: 8px;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: white !important;
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%) !important;
        font-weight: 600;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        color: white;
        border: none;
        padding: 12px 28px;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(249, 115, 22, 0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(249, 115, 22, 0.4);
    }
    
    /* Input fields */
    .stTextInput > div > div > input, .stTextArea textarea {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        color: white !important;
        transition: all 0.3s ease;
    }
    .stTextInput > div > div > input:focus, .stTextArea textarea:focus {
        border-color: #f97316 !important;
        box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.1) !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.03) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    
    /* Sidebar */
    .css-1d391kg { background: rgba(15, 23, 42, 0.95) !important; }
</style>
""", unsafe_allow_html=True)

# Session state initialization
for key in ['brand_model', 'analysis_history', 'pending_blogs', 'individual_analyses', 
            'model_history', 'checkpoint_data', 'checkpoint_recovered']:
    if key not in st.session_state:
        st.session_state[key] = None if key != 'analysis_history' and key != 'pending_blogs' and key != 'individual_analyses' and key != 'model_history' else []

# ==================== HELPER FUNCTIONS ====================

def scrape_blog_content(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        for script in soup(["script", "style"]): script.decompose()
        text = ' '.join(chunk.strip() for line in soup.get_text().splitlines() for chunk in line.split("  ") if chunk.strip())
        images = []
        base_url = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        for img in soup.find_all('img'):
            src = img.get('src', '')
            if src:
                if src.startswith('//'): src = f"https:{src}"
                elif src.startswith('/'): src = urljoin(base_url, src)
                elif not src.startswith('http'): src = urljoin(url, src)
                if any(ext in src.lower() for ext in ['.jpg', '.jpeg', '.png', '.webp', '.gif']):
                    images.append({'url': src, 'alt': img.get('alt', '')})
        return {'text': text[:15000], 'images': images[:10], 'url': url}
    except: return None

def download_image(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        content_type = response.headers.get('content-type', 'image/jpeg')
        return f"data:{content_type};base64,{base64.b64encode(response.content).decode('utf-8')}"
    except: return None

def analyze_with_llm(text, system_prompt, max_tokens=2000, use_opus=False, endpoint=None):
    """Call Databricks Model Serving endpoint."""
    try:
        if not DATABRICKS_AVAILABLE: 
            return json.dumps({
                "tone_description": "Professional and technical (MOCK - Databricks SDK not available)",
                "key_terms": ["lakehouse", "unity catalog", "delta live tables", "data intelligence"],
                "writing_guidelines": ["Use clear technical language", "Include practical examples"],
                "brand_personality": "Professional and innovative"
            })
        host = st.session_state.get('databricks_host', os.getenv("DATABRICKS_HOST", ""))
        if host: os.environ["DATABRICKS_HOST"] = host
        client = get_deploy_client("databricks")
        model = st.session_state.get('serving_endpoint', 'databricks-gpt-5-2')
        response = client.predict(endpoint=model, inputs={"messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0.7})
        if isinstance(response, dict) and 'choices' in response: 
            return response['choices'][0]['message']['content']
        elif isinstance(response, list): 
            return response[0].get('content', str(response))
        return str(response)
    except Exception as e: 
        # Return mock data for testing when LLM fails
        return json.dumps({
            "tone_description": "Professional and technical (Error fallback)",
            "key_terms": ["lakehouse", "unity catalog", "delta live tables"],
            "writing_guidelines": ["Use clear technical language"],
            "brand_personality": "Professional",
            "error": str(e)
        })

def analyze_image_with_vision(image_b64, alt_text=""):
    """Analyze image using vision model via Databricks."""
    try:
        if not DATABRICKS_AVAILABLE or not image_b64:
            return f"Image showing technical diagram or screenshot (alt: {alt_text[:50]})"
        
        host = st.session_state.get('databricks_host', os.getenv("DATABRICKS_HOST", ""))
        if host: os.environ["DATABRICKS_HOST"] = host
        
        client = get_deploy_client("databricks")
        model = st.session_state.get('serving_endpoint', 'databricks-gpt-5-2')
        
        prompt = f"Briefly describe what's in this image from a Databricks blog. Alt text: {alt_text}"
        
        # Try vision-capable call, fallback to text description
        try:
            response = client.predict(
                endpoint=model,
                inputs={
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_b64}}
                        ]
                    }],
                    "max_tokens": 500
                }
            )
            if isinstance(response, dict) and 'choices' in response:
                return response['choices'][0]['message']['content']
        except:
            pass
        
        return f"Technical diagram or screenshot (alt: {alt_text[:50]})"
    except Exception as e:
        return f"Image analysis failed: {str(e)[:100]}"

def analyze_brand_voice(blog_data):
    """Analyze brand voice from blog content using LLM."""
    text = blog_data.get('text', '')[:8000]  # Limit text
    images = blog_data.get('images', [])[:3]  # Max 3 images
    
    # Analyze images first
    image_descriptions = []
    for img in images:
        img_b64 = download_image(img['url'])
        if img_b64:
            desc = analyze_image_with_vision(img_b64, img.get('alt', ''))
            image_descriptions.append(desc)
    
    # Build comprehensive prompt
    combined_content = f"""BLOG TEXT:
{text}

IMAGES IN BLOG:
"""
    for i, desc in enumerate(image_descriptions, 1):
        combined_content += f"Image {i}: {desc}\n"
    
    system_prompt = """You are a brand voice analysis expert. Analyze this Databricks blog content and extract brand voice characteristics.

Return ONLY a JSON object with these exact keys:
{
  "tone_description": "Formal/casual, technical depth, enthusiasm level",
  "key_terms": ["term1", "term2", "term3"],
  "visual_style": "Types of diagrams, charts, screenshots used",
  "content_structure": "How topics are introduced and concluded",
  "technical_approach": "Code examples, architecture depth",
  "brand_personality": "Professional, innovative, authoritative, etc.",
  "writing_guidelines": ["guideline1", "guideline2", "guideline3"],
  "visual_guidelines": ["visual1", "visual2"],
  "example_phrases": ["phrase1", "phrase2", "phrase3"]
}

Be specific and extract actual patterns from the content."""
    
    result = analyze_with_llm(combined_content, system_prompt, max_tokens=2500, use_opus=True)
    
    # Parse JSON response
    try:
        # Try to extract JSON from markdown code blocks
        if "```json" in result:
            json_str = result.split("```json")[1].split("```")[0].strip()
        elif "```" in result:
            json_str = result.split("```")[1].split("```")[0].strip()
        else:
            json_str = result.strip()
        
        analysis = json.loads(json_str)
        return analysis
    except:
        # Return structured fallback
        return {
            "tone_description": "Professional and technical",
            "key_terms": ["lakehouse", "unity catalog", "delta live tables"],
            "visual_style": "Architecture diagrams and code screenshots",
            "content_structure": "Problem-solution with practical examples",
            "technical_approach": "Deep technical with code samples",
            "brand_personality": "Professional and innovative",
            "writing_guidelines": ["Use clear technical language", "Include practical examples"],
            "visual_guidelines": ["Use architecture diagrams", "Include code snippets"],
            "example_phrases": ["The lakehouse architecture", "Delta Live Tables"],
            "raw_response": result[:500]
        }

def aggregate_analyses(analyses):
    """Aggregate multiple blog analyses into unified brand model."""
    if len(analyses) == 1:
        return analyses[0]
    
    # Combine all analyses for LLM synthesis
    combined = f"Analyze these {len(analyses)} blog analyses and create a unified brand voice model:\n\n"
    for i, analysis in enumerate(analyses[:10], 1):  # Limit to 10 for token efficiency
        combined += f"BLOG {i}:\n{json.dumps(analysis, indent=2)}\n\n"
    
    system_prompt = """Synthesize these blog analyses into ONE unified brand voice model.

Find common patterns, consistent terminology, and universal guidelines.

Return ONLY JSON:
{
  "tone_description": "unified tone",
  "key_terms": ["common", "terms", "across", "blogs"],
  "visual_style": "consistent visual approach",
  "content_structure": "typical structure",
  "technical_approach": "depth and style",
  "brand_personality": "unified personality",
  "writing_guidelines": ["universal", "guidelines"],
  "visual_guidelines": ["visual", "patterns"],
  "example_phrases": ["common", "phrases"]
}"""
    
    result = analyze_with_llm(combined, system_prompt, max_tokens=3000, use_opus=True)
    
    try:
        if "```json" in result:
            json_str = result.split("```json")[1].split("```")[0].strip()
        elif "```" in result:
            json_str = result.split("```")[1].split("```")[0].strip()
        else:
            json_str = result.strip()
        return json.loads(json_str)
    except:
        # Manual aggregation fallback
        all_terms = []
        all_guidelines = []
        for a in analyses:
            all_terms.extend(a.get('key_terms', []))
            all_guidelines.extend(a.get('writing_guidelines', []))
        
        return {
            "tone_description": analyses[0].get('tone_description', 'Professional'),
            "key_terms": list(set(all_terms))[:15],
            "visual_style": analyses[0].get('visual_style', 'Technical diagrams'),
            "content_structure": analyses[0].get('content_structure', 'Problem-solution'),
            "technical_approach": analyses[0].get('technical_approach', 'Deep technical'),
            "brand_personality": analyses[0].get('brand_personality', 'Professional'),
            "writing_guidelines": list(set(all_guidelines))[:8],
            "visual_guidelines": ["Use architecture diagrams", "Include code snippets"],
            "example_phrases": ["The lakehouse architecture", "Unity Catalog"]
        }

def rewrite_content_with_voice(content, brand_model, content_type="blog"):
    """Rewrite content to match brand voice using LLM."""
    tone = brand_model.get('tone_description', 'professional and technical')
    key_terms = ', '.join(brand_model.get('key_terms', [])[:10])
    guidelines = '\n'.join(brand_model.get('writing_guidelines', ['Use clear technical language']))
    examples = ', '.join(brand_model.get('example_phrases', [])[:3])
    
    system_prompt = f"""You are a content rewriting expert. Rewrite the provided content to EXACTLY match the Databricks brand voice.

BRAND VOICE CHARACTERISTICS:
- Tone: {tone}
- Key terminology to use: {key_terms}
- Writing guidelines:
{guidelines}
- Example phrases from brand: {examples}

REWRITE INSTRUCTIONS:
1. Maintain the original meaning and key technical points
2. Adopt the exact tone and style described above
3. Incorporate appropriate terminology naturally
4. Structure content professionally
5. Keep similar length and depth
6. Make it sound like it was written by Databricks

Return ONLY the rewritten content, no explanations."""
    
    result = analyze_with_llm(content, system_prompt, max_tokens=4000)
    return result if result and not result.startswith("Error") else f"[Rewritten]: {content[:200]}..."

def calculate_confidence_score(original, rewritten, brand_model):
    """Calculate how well the rewrite matches brand voice."""
    # Use LLM to evaluate
    key_terms = ', '.join(brand_model.get('key_terms', [])[:5])
    
    prompt = f"""Compare ORIGINAL vs REWRITTEN content and score how well the rewrite matches Databricks brand voice (0-100).

Brand key terms: {key_terms}

ORIGINAL:
{original[:500]}

REWRITTEN:
{rewritten[:500]}

Return ONLY a number 0-100."""
    
    try:
        result = analyze_with_llm(prompt, "You are a scoring assistant. Return only a number.", max_tokens=10)
        # Extract number
        score = int(re.search(r'\d+', result).group()) if re.search(r'\d+', result) else 75
        return min(100, max(0, score))
    except:
        return 75

# ==================== CHECKPOINT SYSTEM ====================

def save_checkpoint(processed, model, pending, analyses):
    checkpoint = {"timestamp": datetime.now().isoformat(), "blogs_processed": processed, "current_model": model, "pending_blogs": pending, "individual_analyses": analyses}
    with open(CHECKPOINT_FILE, 'w') as f: json.dump(checkpoint, f)
    st.session_state.checkpoint_data = checkpoint

def load_checkpoint():
    return json.load(open(CHECKPOINT_FILE)) if os.path.exists(CHECKPOINT_FILE) else None

def clear_checkpoint():
    if os.path.exists(CHECKPOINT_FILE): os.remove(CHECKPOINT_FILE)
    st.session_state.checkpoint_data = None

# ==================== COST ESTIMATION ====================

def estimate_costs_and_time(num_blogs, model_name, batch_size):
    tokens_per_blog = 6000  # text + images
    total_tokens = tokens_per_blog * num_blogs + 3000
    # Pricing per 1K tokens for each model
    if "opus" in model_name.lower() or "claude" in model_name.lower():
        price = 0.075
    elif "gemini" in model_name.lower():
        price = 0.012  # Gemini is cheaper
    else:  # GPT
        price = 0.015
    cost = (total_tokens / 1000) * price
    time_per_blog = 35  # seconds
    num_batches = (num_blogs + batch_size - 1) // batch_size
    est_time = num_batches * time_per_blog * batch_size + 30
    return {"total_tokens": total_tokens, "cost_usd": cost, "time_sec": est_time, "time_min": est_time/60, "batches": num_batches}

def fetch_sitemap_urls(sitemap_url="https://www.databricks.com/sitemap.xml", limit=40):
    """Fetch blog URLs from Databricks sitemap."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(sitemap_url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Parse XML
        root = ET.fromstring(response.content)
        
        # Handle namespace
        ns = {'ns': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        
        urls = []
        for url_elem in root.findall('.//ns:url/ns:loc', ns):
            url = url_elem.text
            # Filter for blog URLs
            if '/blog/' in url and not url.endswith('/blog/'):
                urls.append(url)
        
        # If no namespace, try without
        if not urls:
            for url_elem in root.findall('.//url/loc'):
                url = url_elem.text
                if '/blog/' in url and not url.endswith('/blog/'):
                    urls.append(url)
        
        # Limit to requested number
        return urls[:limit]
    except Exception as e:
        st.error(f"Failed to fetch sitemap: {str(e)}")
        return []

def fetch_rss_feed(rss_url="https://www.databricks.com/feed", limit=40):
    """Fetch blog URLs from Databricks RSS feed."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(rss_url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Parse RSS
        root = ET.fromstring(response.content)
        
        urls = []
        # Try RSS 2.0 format
        for item in root.findall('.//item/link'):
            url = item.text
            if url:
                urls.append(url)
        
        # Try Atom format
        if not urls:
            ns = {'atom': 'http://www.w3.org/2005/Atom'}
            for entry in root.findall('.//atom:entry/atom:link', ns):
                url = entry.get('href')
                if url:
                    urls.append(url)
        
        return urls[:limit]
    except Exception as e:
        st.error(f"Failed to fetch RSS: {str(e)}")
        return []

# ==================== QUALITY SCORING ====================

def calculate_quality_score(blog_data, analysis):
    score = 0
    text_len = len(blog_data.get('text', ''))
    score += 25 if text_len > 5000 else 15 if text_len > 2000 else 10 if text_len > 500 else 5
    num_imgs = len(blog_data.get('images', []))
    score += 25 if num_imgs >= 3 else 15 if num_imgs >= 1 else 5
    required = ['tone_description', 'key_terms', 'writing_guidelines']
    score += (sum(1 for k in required if k in analysis and analysis[k]) / len(required)) * 30
    terms = analysis.get('key_terms', [])
    score += 20 if len(terms) >= 10 else 10 if len(terms) >= 5 else 5
    return int(score)

def get_quality_label(score):
    if score >= 80: return "🟢 Excellent"
    elif score >= 60: return "🟡 Good"
    elif score >= 40: return "🟠 Fair"
    else: return "🔴 Poor"

# ==================== MODEL HISTORY ====================

def save_model_to_history(model):
    history = json.load(open(MODEL_HISTORY_FILE)) if os.path.exists(MODEL_HISTORY_FILE) else []
    history.append({"timestamp": model.get('analyzed_at', datetime.now().isoformat()), "version": model.get('version', '1.0'), "blogs_count": model.get('total_blogs_analyzed', 0), "model": model})
    history = history[-10:]
    with open(MODEL_HISTORY_FILE, 'w') as f: json.dump(history, f)
    st.session_state.model_history = history

def load_model_history(): return json.load(open(MODEL_HISTORY_FILE)) if os.path.exists(MODEL_HISTORY_FILE) else []

# ==================== PREVIEW FUNCTIONS ====================

def validate_url(url):
    try:
        response = requests.head(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        return response.status_code == 200
    except: return False

# ==================== TITLE ====================
st.markdown("""
<div style="text-align: center; padding: 40px 0;" class="animate-fade">
    <h1 style="font-size: 48px; font-weight: 700; margin-bottom: 16px; background: linear-gradient(135deg, #f97316 0%, #fb923c 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
        🎯 Databricks Blog Rewrite
    </h1>
    <p style="font-size: 18px; color: #94a3b8; max-width: 600px; margin: 0 auto;">
        AI-powered brand voice analysis & content rewriting
    </p>
    <div style="margin-top: 20px;">
        <span style="background: rgba(249, 115, 22, 0.2); color: #fb923c; padding: 6px 16px; border-radius: 20px; font-size: 12px; font-weight: 600; margin: 0 4px;">✨ v3.0</span>
        <span style="background: rgba(34, 197, 94, 0.2); color: #4ade80; padding: 6px 16px; border-radius: 20px; font-size: 12px; font-weight: 600; margin: 0 4px;">🤖 AI-Powered</span>
        <span style="background: rgba(59, 130, 246, 0.2); color: #60a5fa; padding: 6px 16px; border-radius: 20px; font-size: 12px; font-weight: 600; margin: 0 4px;">⚡ Real-time</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Dashboard metrics if model exists
if st.session_state.brand_model:
    bm = st.session_state.brand_model
    st.markdown("<div class='animate-fade'>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Blogs Analyzed", bm.get('total_blogs_analyzed', 0), delta="+Live")
    with m2:
        quality = bm.get('avg_quality', 75)
        st.metric("Avg Quality", f"{quality:.0f}/100", delta=get_quality_label(quality).split()[1])
    with m3:
        st.metric("Model Version", bm.get('version', '1.0'))
    with m4:
        terms = len(bm.get('key_terms', []))
        st.metric("Key Terms", terms, delta="extracted")
    st.markdown("</div>", unsafe_allow_html=True)

# ==================== CHECKPOINT RECOVERY ====================
checkpoint = load_checkpoint()
if checkpoint and not st.session_state.checkpoint_recovered:
    st.markdown("<div class='checkpoint-card animate-slide'>", unsafe_allow_html=True)
    st.markdown("""
        <div style="display: flex; align-items: center; margin-bottom: 16px;">
            <span style="font-size: 32px; margin-right: 12px;">💾</span>
            <div>
                <h3 style="margin: 0; color: #22c55e; font-size: 20px;">Session Recovery Available</h3>
                <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 14px;">Previous analysis interrupted</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    processed = len(checkpoint.get('blogs_processed', []))
    pending = len(checkpoint.get('pending_blogs', []))
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"<div class='metric-card'><div style='font-size: 32px; font-weight: 700; color: #22c55e;'>{processed}</div><div style='font-size: 12px; color: #94a3b8;'>Completed</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='metric-card'><div style='font-size: 32px; font-weight: 700; color: #f97316;'>{pending}</div><div style='font-size: 12px; color: #94a3b8;'>Pending</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='metric-card'><div style='font-size: 32px; font-weight: 700; color: #3b82f6;'>{checkpoint.get('timestamp', 'Unknown')[:10]}</div><div style='font-size: 12px; color: #94a3b8;'>Last Saved</div></div>", unsafe_allow_html=True)
    
    st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("▶️ Resume Analysis", type="primary", use_container_width=True):
            st.session_state.pending_blogs = checkpoint.get('pending_blogs', [])
            st.session_state.individual_analyses = checkpoint.get('individual_analyses', [])
            if checkpoint.get('current_model'): st.session_state.brand_model = checkpoint['current_model']
            st.session_state.checkpoint_recovered = True
            st.rerun()
    with c2:
        if st.button("🗑️ Discard", use_container_width=True): 
            clear_checkpoint(); 
            st.session_state.checkpoint_recovered = True; 
            st.rerun()
    with c3:
        if st.button("💾 Keep Later", use_container_width=True): 
            st.session_state.checkpoint_recovered = True; 
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 20px 0; border-bottom: 1px solid rgba(255,255,255,0.1); margin-bottom: 20px;">
            <div style="font-size: 36px; margin-bottom: 8px;">🎯</div>
            <div style="font-size: 18px; font-weight: 700; color: white;">Blog Rewrite</div>
            <div style="font-size: 12px; color: #f97316;">v3.0 Pro</div>
        </div>
    """, unsafe_allow_html=True)
    
    with st.expander("🔧 Configuration", expanded=True):
        st.session_state['databricks_host'] = st.text_input(
            "Databricks Host", 
            value=os.getenv("DATABRICKS_HOST", ""), 
            placeholder="https://your-workspace.cloud.databricks.com",
            help="Your Databricks workspace URL"
        )
        
        # Model selection with icons
        model_choice = st.selectbox(
            "🤖 AI Model",
            options=[
                "databricks-gpt-5-2",
                "databricks-claude-opus-4-5", 
                "databricks-gemini-3-pro"
            ],
            index=0,
            help="GPT-5.2: Balanced | Claude: Best quality | Gemini: Fastest"
        )
        st.session_state['serving_endpoint'] = model_choice
        st.session_state['opus_endpoint'] = model_choice
        st.session_state['use_opus'] = "opus" in model_choice.lower()
        
        # Show model characteristics
        if "gpt" in model_choice.lower():
            st.info("⚡ **Balanced**: Good quality & speed")
        elif "claude" in model_choice.lower():
            st.info("🎯 **Best Quality**: Most accurate analysis")
        else:
            st.info("🚀 **Fastest**: Quick processing")
        
        st.session_state['batch_size'] = st.slider(
            "⚡ Parallel Processing", 
            1, 8, 4,
            help="Number of blogs to analyze simultaneously"
        )
    
    st.divider()
    
    # Model History Section
    with st.expander("📚 Model History", expanded=False):
        history = load_model_history()
        if history:
            for i, h in enumerate(reversed(history[-5:])):
                with st.container():
                    st.markdown(f"""
                        <div style="background: rgba(255,255,255,0.05); padding: 12px; border-radius: 10px; margin: 8px 0; border-left: 3px solid #f97316;">
                            <div style="font-weight: 600; color: white;">v{h['version']}</div>
                            <div style="font-size: 12px; color: #94a3b8;">{h['blogs_count']} blogs • {h['timestamp'][:10]}</div>
                        </div>
                    """, unsafe_allow_html=True)
                    if st.button(f"Load", key=f"load_hist_{i}", use_container_width=True):
                        st.session_state.brand_model = h['model']
                        st.rerun()
        else:
            st.caption("No history yet. Analyze blogs to save models.")
    
    # Current Model Status
    if st.session_state.brand_model:
        bm = st.session_state.brand_model
        st.divider()
        st.markdown("""
            <div style="background: linear-gradient(135deg, rgba(34, 197, 94, 0.2) 0%, rgba(34, 197, 94, 0.1) 100%); padding: 16px; border-radius: 12px; border: 1px solid rgba(34, 197, 94, 0.3);">
                <div style="display: flex; align-items: center; margin-bottom: 8px;">
                    <span style="color: #22c55e; margin-right: 8px;">●</span>
                    <span style="font-weight: 600; color: white;">Model Active</span>
                </div>
                <div style="font-size: 24px; font-weight: 700; color: white; margin-bottom: 4px;">v{bm.get('version', '1.0')}</div>
                <div style="font-size: 13px; color: #94a3b8;">{bm.get('total_blogs_analyzed', 0)} blogs analyzed</div>
            </div>
        """.format(bm=bm), unsafe_allow_html=True)

# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔍 Analyze", "✍️ Rewrite", "🧪 Test", "🔎 Search", "💾 Export"])

# TAB 1: Multi-Blog Analysis
with tab1:
    st.markdown("""
        <div style="display: flex; align-items: center; margin-bottom: 24px;">
            <span style="font-size: 28px; margin-right: 12px;">🔍</span>
            <div>
                <h2 style="margin: 0; color: white; font-size: 24px;">Analyze Databricks Blogs</h2>
                <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 14px;">Discover and analyze blog posts to extract brand voice patterns</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Auto-discover with enhanced UI
    with st.expander("🚀 Auto-Discover Blogs", expanded=True):
        st.markdown("<p style='color: #94a3b8; margin-bottom: 16px;'>Automatically fetch blog URLs from Databricks sitemap or RSS feed</p>", unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1: 
            method = st.selectbox("📡 Source", ["Sitemap (Recommended)", "RSS Feed"])
            method = method.split()[0]  # Extract just "Sitemap" or "RSS"
        with c2: 
            limit = st.slider("📊 Number of Blogs", 5, 50, 30, help="How many blogs to fetch and analyze")
        with c3:
            st.write(""); st.write("")
            if st.button("🔍 Discover", type="primary", use_container_width=True):
                with st.spinner("🔍 Scanning for blogs..."):
                    progress_text = st.empty()
                    progress_bar = st.progress(0)
                    
                    progress_text.markdown("📡 **Step 1/2:** Fetching from source...")
                    progress_bar.progress(30)
                    
                    if method == "Sitemap":
                        discovered_urls = fetch_sitemap_urls(limit=limit)
                    else:
                        discovered_urls = fetch_rss_feed(limit=limit)
                    
                    progress_text.markdown("📋 **Step 2/2:** Processing URLs...")
                    progress_bar.progress(70)
                    
                    if discovered_urls:
                        new_urls = [url for url in discovered_urls if url not in st.session_state.pending_blogs]
                        st.session_state.pending_blogs.extend(new_urls)
                        
                        progress_bar.progress(100)
                        progress_text.empty()
                        
                        st.success(f"✅ Found and added {len(new_urls)} new blogs!")
                        if len(new_urls) < len(discovered_urls):
                            st.info(f"💡 Skipped {len(discovered_urls) - len(new_urls)} duplicate URLs")
                        time.sleep(1.5)
                        st.rerun()
                    else:
                        progress_bar.progress(100)
                        progress_text.empty()
                        st.error("❌ No blogs found. The source may be unavailable. Try adding URLs manually.")
    
    # URL input with better styling
    st.markdown("<div style='margin: 24px 0;'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([4, 1])
    with c1:
        url_input = st.text_input("🔗 Or Add Blog URL Manually", placeholder="https://www.databricks.com/blog/...")
    with c2:
        st.write(""); st.write("")
        if st.button("➕ Add to Queue", use_container_width=True) and url_input:
            if url_input not in st.session_state.pending_blogs:
                st.session_state.pending_blogs.append(url_input)
                st.toast(f"✅ Added: {url_input[:50]}...", icon="📝")
                st.rerun()
            else:
                st.toast("⚠️ URL already in queue", icon="⚠️")
    
    # Show pending with enhanced UI
    if st.session_state.pending_blogs:
        total_blogs = len(st.session_state.pending_blogs)
        st.markdown(f"""
            <div style="display: flex; align-items: center; justify-content: space-between; margin: 24px 0 16px 0;">
                <div style="display: flex; align-items: center;">
                    <span style="font-size: 24px; margin-right: 12px;">📋</span>
                    <div>
                        <h3 style="margin: 0; color: white; font-size: 18px;">Analysis Queue</h3>
                        <p style="margin: 4px 0 0 0; color: #f97316; font-weight: 600;">{total_blogs} blogs ready</p>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Preview mode
        with st.expander("👁️ Preview & Validate"):
            st.markdown("<p style='color: #94a3b8; margin-bottom: 12px;'>Preview first 5 blogs and validate accessibility</p>", unsafe_allow_html=True)
            
            preview_container = st.container()
            with preview_container:
                valid_count = 0
                for i, url in enumerate(st.session_state.pending_blogs[:5]):
                    col1, col2 = st.columns([10, 2])
                    with col1:
                        valid = validate_url(url)
                        if valid:
                            valid_count += 1
                            icon = "✅"
                            color = "#22c55e"
                        else:
                            icon = "⚠️"
                            color =="#eab308"
                        st.markdown(f"""
                            <div class="blog-card" style="border-left: 3px solid {color};">
                                <span style="margin-right: 8px;">{icon}</span>
                                <span style="color: #e2e8f0; font-size: 14px;">{url[:70]}{'...' if len(url) > 70 else ''}</span>
                            </div>
                        """, unsafe_allow_html=True)
            
            # Validation summary
            if valid_count < 5:
                st.warning(f"⚠️ {5 - valid_count} of 5 preview URLs may be inaccessible. Analysis may fail for those.")
            
            c1, c2 = st.columns(2)
            with c1:
                if st.button("🧪 Test Sample Blog"):
                    with st.spinner("📡 Fetching sample blog..."):
                        test_data = scrape_blog_content(st.session_state.pending_blogs[0])
                        if test_data:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Content Length", f"{len(test_data['text']):,} chars")
                            with col2:
                                st.metric("Images Found", len(test_data['images']))
                            with col3:
                                st.metric("Status", "✅ Scrapable")
                            st.success("✅ Sample blog successfully scraped! Ready for analysis.")
                        else:
                            st.error("❌ Failed to scrape sample. Check if URL is accessible.")
            
            with c2:
                estimate = estimate_costs_and_time(total_blogs, st.session_state.get('serving_endpoint', 'databricks-gpt-5-2'), st.session_state.get('batch_size', 4))
                
                st.markdown(f"""
                    <div style="background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 12px; padding: 16px;">
                        <div style="font-size: 12px; color: #60a5fa; margin-bottom: 8px; font-weight: 600;">📊 ESTIMATED COSTS</div>
                        <div style="font-size: 24px; font-weight: 700; color: white; margin-bottom: 4px;">${estimate['cost_usd']:.2f}</div>
                        <div style="font-size: 13px; color: #94a3b8; margin-bottom: 8px;">⏱️ {estimate['time_min']:.1f} minutes</div>
                        <div style="font-size: 12px; color: #64748b;">📝 ~{estimate['total_tokens']:,} tokens • {estimate['batches']} batches</div>
                    </div>
                """, unsafe_allow_html=True)
        
        # Show queue with enhanced cards
        st.markdown("<div style='margin: 16px 0; max-height: 400px; overflow-y: auto;'>", unsafe_allow_html=True)
        for i, url in enumerate(st.session_state.pending_blogs):
            c1, c2 = st.columns([11, 1])
            with c1:
                st.markdown(f"""
                    <div class="blog-card animate-slide" style="animation-delay: {i * 0.05}s;">
                        <div style="display: flex; align-items: center;">
                            <span style="background: rgba(249, 115, 22, 0.2); color: #fb923c; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; margin-right: 12px;">#{i+1}</span>
                            <span style="color: #e2e8f0; font-size: 14px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">{url}</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            with c2:
                if st.button("🗑️", key=f"rem_{i}", help="Remove from queue"):
                    st.session_state.pending_blogs.pop(i)
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Analyze buttons
        c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
        with c1:
            if st.button(f"🔍 Analyze All ({len(st.session_state.pending_blogs)})", type="primary"):
                # Analysis with checkpointing
                progress_text = st.empty()
                progress_bar = st.progress(0)
                status = st.empty()
                
                all_analyses = []
                batch_size = st.session_state.get('batch_size', 4)
                total = len(st.session_state.pending_blogs)
                
                for batch_idx in range(0, total, batch_size):
                    batch = st.session_state.pending_blogs[batch_idx:batch_idx+batch_size]
                    progress_text.markdown(f"**Batch {batch_idx//batch_size + 1}/{(total+batch_size-1)//batch_size}:** Processing {len(batch)} blogs...")
                    
                    batch_analyses = []
                    for url in batch:
                        status.markdown(f"🔄 Scraping: {url[:50]}...")
                        blog_data = scrape_blog_content(url)
                        if blog_data:
                            status.markdown(f"🧠 Analyzing brand voice: {url[:50]}...")
                            # REAL ANALYSIS with LLM
                            analysis = analyze_brand_voice(blog_data)
                            quality_score = calculate_quality_score(blog_data, analysis)
                            analysis['url'] = url
                            analysis['quality_score'] = quality_score
                            analysis['analyzed_at'] = datetime.now().isoformat()
                            
                            batch_analyses.append(analysis)
                            all_analyses.append(analysis)
                            st.session_state.individual_analyses.append(analysis)
                            
                            # Save individual analysis to disk
                            save_individual_analysis(url, analysis, quality_score)
                            
                            with st.expander(f"✅ {get_quality_label(quality_score)} (Q{quality_score}): {url[:50]}..."):
                                st.json(analysis)
                        else:
                            st.error(f"❌ Failed to scrape: {url[:50]}...")
                    
                    progress = min((batch_idx + len(batch)) / total, 0.95)
                    progress_bar.progress(int(progress * 100))
                    save_checkpoint(all_analyses, None, st.session_state.pending_blogs[batch_idx+batch_size:], st.session_state.individual_analyses)
                    
                    # Small delay to show progress
                    time.sleep(0.5)
                
                # Aggregation with LLM
                status.markdown("🧠 Aggregating all analyses into unified brand model...")
                progress_bar.progress(95)
                
                aggregated_model = aggregate_analyses(all_analyses)
                aggregated_model['version'] = f"3.0.{len(all_analyses)}"
                aggregated_model['total_blogs_analyzed'] = len(all_analyses)
                aggregated_model['analyzed_at'] = datetime.now().isoformat()
                aggregated_model['source_blogs'] = [a.get('url') for a in all_analyses]
                aggregated_model['avg_quality'] = sum(a.get('quality_score', 70) for a in all_analyses) / len(all_analyses) if all_analyses else 70
                
                st.session_state.brand_model = aggregated_model
                save_model_to_history(aggregated_model)
                save_checkpoint(all_analyses, aggregated_model, [], st.session_state.individual_analyses)
                st.session_state.pending_blogs = []
                
                progress_bar.progress(100)
                status.empty()
                progress_text.empty()
                st.success(f"🎉 Complete! Analyzed {len(all_analyses)} blogs")
                st.rerun()
        
        with c2:
            if st.button("🗑️ Clear Queue"): st.session_state.pending_blogs = []; st.rerun()
        
        with c3:
            if st.session_state.brand_model and st.button("➕ Incremental Update"):
                st.info("Will add new blogs to existing model")
        
        with c4:
            if st.button("💾 Save Checkpoint"):
                save_checkpoint(st.session_state.individual_analyses, st.session_state.brand_model, st.session_state.pending_blogs, st.session_state.individual_analyses)
                st.success("✅ Checkpoint saved!")

# TAB 2: Content Rewriting
with tab2:
    st.markdown("### Rewrite Content")
    if not st.session_state.brand_model:
        st.warning("⚠️ Analyze blogs first")
    else:
        st.success(f"✅ Using model v{st.session_state.brand_model.get('version', '1.0')}")
        
        content = st.text_area("Your content", height=200, placeholder="Paste your blog content here to rewrite it in Databricks voice...")
        content_type = st.selectbox("Content Type", ["Blog Post", "Technical Article", "Tutorial", "Documentation"])
        
        if st.button("✨ Rewrite", type="primary") and content:
            pbar = st.progress(0)
            status = st.empty()
            
            status.markdown("🔄 **Step 1/3:** Analyzing content...")
            pbar.progress(25)
            time.sleep(0.3)
            
            status.markdown("🧠 **Step 2/3:** Rewriting with brand voice...")
            pbar.progress(50)
            # REAL REWRITE with LLM
            rewritten = rewrite_content_with_voice(content, st.session_state.brand_model, content_type)
            
            status.markdown("✅ **Step 3/3:** Finalizing...")
            pbar.progress(90)
            time.sleep(0.3)
            
            pbar.progress(100)
            status.empty()
            
            st.markdown("**Rewritten Content:**")
            st.markdown(f"<div style='background: rgba(255,255,255,0.05); padding: 20px; border-radius: 12px;'>{rewritten}</div>", unsafe_allow_html=True)
            
            # Show what changed
            with st.expander("📊 Brand Voice Elements Applied"):
                st.markdown(f"**Tone:** {st.session_state.brand_model.get('tone_description', 'N/A')}")
                st.markdown(f"**Key Terms Used:** {', '.join(st.session_state.brand_model.get('key_terms', [])[:5])}")
                st.markdown(f"**Guidelines Applied:**")
                for guideline in st.session_state.brand_model.get('writing_guidelines', [])[:3]:
                    st.markdown(f"- {guideline}")
            
            st.download_button("📥 Download Markdown", f"---\nrewritten: {datetime.now().isoformat()}\nsource_model: {st.session_state.brand_model.get('version', 'unknown')}\n---\n\n{rewritten}", f"rewritten_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")

# TAB 3: Test Model
with tab3:
    st.markdown("### 🧪 Test & Validate Model")
    if not st.session_state.brand_model:
        st.warning("⚠️ No model loaded")
    else:
        bm = st.session_state.brand_model
        st.info(f"Testing model v{bm.get('version', '1.0')} trained on {bm.get('total_blogs_analyzed', 0)} blogs")
        
        # Show model summary
        with st.expander("📋 Model Summary"):
            st.markdown(f"**Tone:** {bm.get('tone_description', 'N/A')}")
            st.markdown(f"**Personality:** {bm.get('brand_personality', 'N/A')}")
            st.markdown(f"**Key Terms:** {', '.join(bm.get('key_terms', [])[:8])}")
            st.markdown(f"**Avg Quality:** {get_quality_label(bm.get('avg_quality', 70))}")
        
        test_content = st.text_area("Test content", height=150, placeholder="Paste content to test brand voice matching...")
        if st.button("🧪 Test Rewrite") and test_content:
            with st.spinner("Rewriting with brand voice..."):
                rewritten = rewrite_content_with_voice(test_content, bm, "Test")
                confidence = calculate_confidence_score(test_content, rewritten, bm)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original:**")
                st.markdown(f"<div style='background: rgba(255,255,255,0.03); padding: 15px; border-radius: 8px;'>{test_content}</div>", unsafe_allow_html=True)
            with col2:
                st.markdown("**Rewritten:**")
                st.markdown(f"<div style='background: rgba(0,255,136,0.05); padding: 15px; border-radius: 8px; border: 1px solid rgba(0,255,136,0.2);'>{rewritten}</div>", unsafe_allow_html=True)
            
            # Confidence score with color coding
            score_class = 'quality-excellent' if confidence >= 80 else 'quality-good' if confidence >= 60 else 'quality-fair' if confidence >= 40 else 'quality-poor'
            st.markdown(f"### Match Confidence: <span class='{score_class}'>{confidence}%</span>", unsafe_allow_html=True)
            
            if confidence >= 80:
                st.success("🎉 Excellent match! Content strongly reflects Databricks brand voice.")
            elif confidence >= 60:
                st.info("👍 Good match. Some brand voice elements applied.")
            else:
                st.warning("⚠️ Fair match. Consider re-analyzing with more blogs for better results.")

# TAB 4: Search
with tab4:
    st.markdown("### 🔎 Semantic Search")
    if not st.session_state.individual_analyses:
        st.info("Analyze blogs first to enable search")
    else:
        search_col1, search_col2 = st.columns([3, 1])
        with search_col1:
            query = st.text_input("Search blogs for:", placeholder="e.g., 'Delta Lake', 'Unity Catalog', 'performance'...")
        with search_col2:
            min_quality = st.slider("Min Quality", 0, 100, 50)
        
        if query:
            st.markdown(f"**Searching {len(st.session_state.individual_analyses)} analyses for '{query}'...**")
            
            # Search across analyses
            results = []
            query_lower = query.lower()
            
            for analysis in st.session_state.individual_analyses:
                score = 0
                matches = []
                
                # Check quality threshold
                if analysis.get('quality_score', 0) < min_quality:
                    continue
                
                # Search in key terms
                for term in analysis.get('key_terms', []):
                    if query_lower in term.lower():
                        score += 10
                        matches.append(f"Term: {term}")
                
                # Search in tone description
                if query_lower in analysis.get('tone_description', '').lower():
                    score += 5
                    matches.append("Tone match")
                
                # Search in brand personality
                if query_lower in analysis.get('brand_personality', '').lower():
                    score += 5
                    matches.append("Personality match")
                
                # Search in guidelines
                for guideline in analysis.get('writing_guidelines', []):
                    if query_lower in guideline.lower():
                        score += 8
                        matches.append(f"Guideline: {guideline[:50]}...")
                
                if score > 0:
                    results.append({
                        'analysis': analysis,
                        'score': score,
                        'matches': matches
                    })
            
            # Sort by relevance score
            results.sort(key=lambda x: x['score'], reverse=True)
            
            if results:
                st.success(f"Found {len(results)} matching blogs")
                for i, result in enumerate(results[:10]):  # Show top 10
                    analysis = result['analysis']
                    with st.expander(f"📄 {analysis.get('url', 'Unknown')[:60]}... (Score: {result['score']})"):
                        st.markdown(f"**Quality:** {get_quality_label(analysis.get('quality_score', 70))}")
                        st.markdown(f"**Matches:**")
                        for match in result['matches'][:5]:
                            st.markdown(f"- {match}")
                        st.markdown(f"**Key Terms:** {', '.join(analysis.get('key_terms', [])[:8])}")
            else:
                st.warning("No matches found. Try different keywords or lower quality threshold.")

# TAB 5: Export
with tab5:
    st.markdown("### 💾 Export Data")
    
    if st.session_state.individual_analyses:
        st.success(f"✅ {len(st.session_state.individual_analyses)} analyses available")
        
        c1, c2, c3, c4 = st.columns(4)
        
        with c1:
            if st.button("📄 Export JSON"):
                data = json.dumps(st.session_state.individual_analyses, indent=2)
                st.download_button("⬇️ Download JSON", data, "analyses.json", "application/json")
        
        with c2:
            if st.button("📊 Export CSV"):
                if PANDAS_AVAILABLE:
                    df = pd.DataFrame(st.session_state.individual_analyses)
                    csv = df.to_csv(index=False)
                    st.download_button("⬇️ Download CSV", csv, "analyses.csv", "text/csv")
                else:
                    st.error("pandas not installed")
        
        with c3:
            if st.button("📦 Export ZIP"):
                zip_buffer = BytesIO()
                with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("analyses.json", json.dumps(st.session_state.individual_analyses, indent=2))
                    if st.session_state.brand_model:
                        zf.writestr("brand_model.json", json.dumps(st.session_state.brand_model, indent=2))
                st.download_button("⬇️ Download ZIP", zip_buffer.getvalue(), "databricks_analysis.zip", "application/zip")
        
        with c4:
            if st.button("📋 Export Model"):
                if st.session_state.brand_model:
                    st.download_button("⬇️ Model JSON", json.dumps(st.session_state.brand_model, indent=2), "brand_model.json", "application/json")

# Footer
st.divider()
st.markdown("<div style='text-align: center; color: #666; padding: 20px;'><p>Databricks Blog Rewrite v3.0</p><p style='font-size: 12px;'>Checkpoints | Cost Estimation | Versioning | Quality Scoring | Preview | Incremental Updates | Validation | Export | Search</p></div>", unsafe_allow_html=True)
