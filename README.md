# 🎯 Databricks Blog Rewrite v3.0

A powerful Streamlit application that analyzes Databricks blog posts (text + images) to learn their brand voice, then rewrites external content to match Databricks' style, tone, and terminology.

## ✨ Features

### Core Capabilities
- **Multi-Blog Analysis**: Analyze 30+ blogs in parallel for deep brand voice learning
- **Image + Text Analysis**: Uses vision models to analyze blog images for complete context
- **Brand Voice Rewriting**: Transform any content to match Databricks' professional technical style
- **GitHub Integration**: Save/load brand models to/from GitHub for persistence

### v3.0 Improvements
1. **💾 Resume/Checkpoint System** — Never lose progress on long analyses
2. **💰 Cost & Time Estimation** — Know costs before starting ($0.015-0.075 per blog)
3. **📚 Model Versioning** — Track and switch between model versions
4. **⭐ Quality Scoring** — Each blog scored 0-100 for confidence
5. **👁️ Preview Mode** — Test one blog before bulk processing
6. **➕ Incremental Updates** — Add new blogs without reprocessing all
7. **🧪 Validation Tab** — Test model with sample content + confidence scores
8. **📦 Export System** — Export as JSON, CSV, ZIP bundle
9. **🔎 Semantic Search** — Search across all analyzed blog content

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Databricks workspace with Model Serving endpoints
- (Optional) GitHub token for model persistence

### Installation

```bash
# Clone the repository
git clone https://github.com/jiteshsoni/DatabricksBlogRewriteStreamlit.git
cd DatabricksBlogRewriteStreamlit

# Install dependencies
pip install -r requirements.txt

# Run locally
streamlit run app.py
```

### Databricks Deployment

```bash
# Deploy as Databricks App
databricks apps create databricks-blog-rewrite-streamlit

# Or deploy from this repository
databricks apps deploy --source ./
```

## ⚙️ Configuration

### Required Environment Variables
```bash
export DATABRICKS_HOST="https://your-workspace.cloud.databricks.com"
export DATABRICKS_CLIENT_ID="your-service-principal-client-id"
export DATABRICKS_CLIENT_SECRET="your-service-principal-client-secret"
```

### Model Endpoints
Configure in the sidebar:
- **Text Model**: `databricks-meta-llama-3-1-70b-instruct` (or similar)
- **Vision Model**: `databricks-gpt-4o` (for image analysis)
- **Opus Model**: `databricks-claude-3-opus` (optional, for higher quality)

### Optional GitHub Token
For saving/loading brand models:
```bash
export GITHUB_TOKEN="ghp_..."
```

## 📖 Usage Guide

### Step 1: Discover Blogs
1. Go to **🔍 Analyze** tab
2. Expand **🚀 Auto-Discover** section
3. Choose "Sitemap" or "RSS Feed"
4. Set number of blogs (recommend 30-40)
5. Click **🔍 Discover**

### Step 2: Preview & Validate
1. Click **👁️ Preview Mode** to expand
2. Review first 5 blogs to be analyzed
3. Click **🧪 Test One Blog** to validate quality
4. Review cost estimate (~$0.50-2.00 for 30 blogs)

### Step 3: Analyze
1. Click **🔍 Analyze All**
2. Watch progress: batches process in parallel (4 at a time by default)
3. Each blog shows quality score upon completion
4. If interrupted, resume from checkpoint on next launch

### Step 4: Rewrite Content
1. Go to **✍️ Rewrite** tab
2. Paste your content
3. Click **✨ Rewrite**
4. Download as Markdown

### Step 5: Test & Validate
1. Go to **🧪 Test** tab
2. Enter test content
3. See side-by-side comparison
4. Check confidence score

### Step 6: Export Data
1. Go to **💾 Export** tab
2. Choose format: JSON, CSV, ZIP
3. Download complete analysis data

## 📊 Cost Estimates

| Operation | Tokens | Cost (Standard) | Cost (Opus) |
|-----------|--------|-----------------|-------------|
| Single Blog Analysis | ~6,000 | $0.015 | $0.075 |
| 30 Blogs + Aggregation | ~183,000 | $0.45 | $2.25 |
| Content Rewrite | ~3,000 | $0.015 | $0.075 |

**Time Estimates:**
- Single blog: ~35 seconds
- 30 blogs (parallel): ~8-12 minutes

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                        │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐          │
│  │   Analyze   │ │   Rewrite   │ │    Test     │          │
│  └─────────────┘ └─────────────┘ └─────────────┘          │
│  ┌─────────────┐ ┌─────────────┐                           │
│  │   Search    │ │   Export    │                           │
│  └─────────────┘ └─────────────┘                           │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              Databricks Model Serving                        │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐          │
│  │ Text Model  │ │Vision Model │ │ Opus Model  │          │
│  │  (LLaMA)    │ │  (GPT-4V)   │ │   (Claude)  │          │
│  └─────────────┘ └─────────────┘ └─────────────┘          │
└─────────────────────────────────────────────────────────────┘
```

## 🔧 Advanced Features

### Checkpoint System
- Auto-saves after each batch of 4 blogs
- Checkpoint stored in `.brand_analysis_checkpoint.json`
- Recovery dialog appears on app restart if interrupted

### Model Versioning
- Models automatically saved to history (last 10 versions)
- Access via sidebar to switch between versions
- Each version tagged with timestamp and blog count

### Quality Scoring
Blogs scored 0-100 based on:
- Content length (25 pts)
- Image count & quality (25 pts)
- Analysis completeness (30 pts)
- Term richness (20 pts)

### Incremental Updates
Add new blogs without reprocessing:
1. Load existing model
2. Add new blog URLs to queue
3. Click **➕ Incremental Update**
4. New analysis merged into existing model

## 📁 File Structure

```
DatabricksBlogRewriteStreamlit/
├── app.py                 # Main Streamlit application (456 lines)
├── app.yaml               # Databricks App configuration
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🐛 Troubleshooting

### Common Issues

**"Databricks SDK not available"**
- Install: `pip install databricks-sdk mlflow`
- Or check virtual environment

**Images not analyzing**
- Verify vision model endpoint is configured
- Check model supports image input (GPT-4V, Claude 3, etc.)

**Checkpoints not saving**
- Ensure write permissions in app directory
- Check disk space

**High costs**
- Disable Opus model (uses 5x more tokens)
- Reduce batch size if hitting rate limits
- Start with 10 blogs for testing

## 🤝 Contributing

This is a personal project for the Databricks community. Feel free to:
- Fork and customize
- Submit issues for bugs
- Suggest new features

## 📄 License

MIT License - Feel free to use for personal or commercial projects.

## 🙏 Acknowledgments

- Built with ❤️ using Streamlit
- Powered by Databricks Model Serving
- Inspired by the Databricks technical blog team

---

**Version**: 3.0  
**Last Updated**: February 2026  
**Maintainer**: Jitesh Soni
