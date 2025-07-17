---
title: Advanced GAIA Agent
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
# optional, default duration is 8 hours/480 minutes. Max duration is 30 days/43200 minutes.
hf_oauth_expiration_minutes: 480
---

# Advanced GAIA Agent for Level 1 Questions

This is an enhanced AI agent designed to tackle GAIA (General AI Assistant) benchmark questions with sophisticated reasoning capabilities.

## Features

- 🧠 **AI-Powered Reasoning**: Uses OpenAI GPT or Anthropic Claude for intelligent question analysis
- 📁 **Enhanced File Processing**: Handles PDF, DOCX, Excel (.xlsx/.xls), CSV, images, and various text formats
- 🖼️ **Advanced Image Analysis**: Specialized chess position analysis and visual reasoning capabilities
- 🔍 **Web Search**: Real-time information retrieval using SerpAPI
- 🧮 **Mathematical Calculations**: Symbolic math using SymPy
- 🔧 **Multi-Tool Integration**: Combines multiple tools for complex problem solving

## Setup

1. **Clone this space** to your Hugging Face account
2. **Add API keys** by creating a `.env` file (see `.env.example`):
   ```
   OPENAI_API_KEY=your_key_here
   # OR
   ANTHROPIC_API_KEY=your_key_here

   # Optional for web search
   SERPAPI_API_KEY=your_key_here
   ```
3. **Restart the space** after adding keys
4. **Test and iterate** on your agent logic

## Agent Architecture

The `AdvancedGAIAAgent` automatically:
1. Downloads and analyzes task-associated files
2. Detects if web search is needed based on question content
3. Performs calculations when mathematical operations are detected
4. Uses AI reasoning to synthesize information and provide accurate answers
5. Cleans and formats the final answer for submission

## Customization

Modify the `AdvancedGAIAAgent` class in `app.py` to:
- Add new tools and capabilities
- Implement custom reasoning strategies
- Integrate additional AI models or APIs
- Optimize for specific question types

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
