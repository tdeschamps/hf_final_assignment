#!/usr/bin/env python3
"""
Minimal test of basic functionality
"""

import os

def test_basic():
    print("Testing basic imports...")

    try:
        import langchain
        print("✅ langchain imported")
    except ImportError as e:
        print(f"❌ langchain error: {e}")

    try:
        import langgraph
        print("✅ langgraph imported")
    except ImportError as e:
        print(f"❌ langgraph error: {e}")

    try:
        from langchain_openai import ChatOpenAI
        print("✅ langchain_openai imported")
    except ImportError as e:
        print(f"❌ langchain_openai error: {e}")

    try:
        from prompts import GAIA_SYSTEM_PROMPT
        print("✅ prompts imported")
    except ImportError as e:
        print(f"❌ prompts error: {e}")

    print(f"OPENAI_API_KEY set: {bool(os.getenv('OPENAI_API_KEY'))}")

if __name__ == "__main__":
    test_basic()
