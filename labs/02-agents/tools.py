"""
Shared Agent Tools for vLLM Workshop
Common tools used by both Track A and Track B agents.
"""

import ast
import json
import requests
from datetime import datetime, timezone
from typing import Any, Dict, List
from functools import wraps
import re
import time


def tool(description: str):
    """Decorator to mark functions as agent tools"""
    def decorator(func):
        func._tool_description = description
        func._is_tool = True
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                return f"Tool error: {str(e)}"
        
        return wrapper
    return decorator


@tool("Search the web using DuckDuckGo instant answers API. Returns formatted search results.")
def web_search(query: str) -> str:
    """
    Search the web for information using DuckDuckGo instant answers.
    
    Args:
        query: Search query string
        
    Returns:
        Formatted search results with titles, URLs, and snippets
    """
    try:
        # DuckDuckGo instant answer API
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1"
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        results = []
        
        # Abstract (instant answer)
        if data.get("Abstract"):
            results.append(f"📋 Abstract: {data['Abstract']}")
            if data.get("AbstractURL"):
                results.append(f"🔗 Source: {data['AbstractURL']}")
        
        # Definition
        if data.get("Definition"):
            results.append(f"📖 Definition: {data['Definition']}")
            if data.get("DefinitionURL"):
                results.append(f"🔗 Source: {data['DefinitionURL']}")
        
        # Answer (instant calculation/fact)
        if data.get("Answer"):
            results.append(f"💡 Answer: {data['Answer']}")
        
        # Related topics
        topics = data.get("RelatedTopics", [])
        if topics:
            results.append("\n🔍 Related Topics:")
            for i, topic in enumerate(topics[:3], 1):  # Limit to 3
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(f"{i}. {topic['Text'][:150]}...")
                    if topic.get("FirstURL"):
                        results.append(f"   🔗 {topic['FirstURL']}")
        
        if not results:
            return f"No instant answers found for '{query}'. Try a more specific query or check spelling."
        
        return "\n".join(results)
    
    except requests.RequestException as e:
        return f"Web search failed: {str(e)}"
    except Exception as e:
        return f"Search error: {str(e)}"


@tool("Safely calculate mathematical expressions. Supports basic arithmetic, common functions, and constants.")
def calculate(expression: str) -> str:
    """
    Safely evaluate mathematical expressions.
    
    Args:
        expression: Mathematical expression to evaluate
        
    Returns:
        Calculation result or error message
    """
    try:
        # Security: check for dangerous keywords
        dangerous_keywords = ['__import__', 'exec', 'eval', 'open', 'file', 'input', 'raw_input']
        if any(keyword in expression.lower() for keyword in dangerous_keywords):
            return "Error: Expression contains dangerous operations"
        
        # Replace common math functions and constants
        safe_expression = expression.replace('^', '**')  # Handle ^ as power
        safe_expression = re.sub(r'\bpi\b', '3.141592653589793', safe_expression)
        safe_expression = re.sub(r'\be\b', '2.718281828459045', safe_expression)
        
        # Add math functions
        import math
        safe_globals = {
            '__builtins__': {},
            'abs': abs,
            'max': max,
            'min': min,
            'round': round,
            'pow': pow,
            'sqrt': math.sqrt,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'log': math.log,
            'log10': math.log10,
            'exp': math.exp,
            'pi': math.pi,
            'e': math.e,
        }
        
        # Safely evaluate using ast.literal_eval for simple expressions
        # or eval with restricted globals for complex ones
        try:
            # First try literal_eval for simple numeric expressions
            result = ast.literal_eval(safe_expression)
        except (ValueError, SyntaxError):
            # Fall back to eval with safe globals for function calls
            result = eval(safe_expression, safe_globals, {})
        
        # Format result nicely
        if isinstance(result, float):
            if result.is_integer():
                return str(int(result))
            else:
                return f"{result:.6f}".rstrip('0').rstrip('.')
        else:
            return str(result)
    
    except ZeroDivisionError:
        return "Error: Division by zero"
    except OverflowError:
        return "Error: Number too large"
    except Exception as e:
        return f"Calculation error: {str(e)}"


@tool("Get the current date and time in ISO format.")
def get_current_time() -> str:
    """
    Get the current date and time.
    
    Returns:
        Current timestamp in ISO format with timezone
    """
    try:
        now = datetime.now(timezone.utc)
        return now.isoformat()
    except Exception as e:
        return f"Time error: {str(e)}"


@tool("Summarize long text to a specified maximum word count.")
def summarize_text(text: str, max_words: int = 100) -> str:
    """
    Summarize text to a maximum number of words.
    
    Args:
        text: Text to summarize
        max_words: Maximum number of words in summary
        
    Returns:
        Summarized text
    """
    try:
        words = text.split()
        
        if len(words) <= max_words:
            return text
        
        # Simple summarization: take sentences from beginning and end
        sentences = text.split('. ')
        
        if len(sentences) <= 2:
            # Very short text, just truncate
            truncated_words = words[:max_words]
            return ' '.join(truncated_words) + '...'
        
        # Take first and last sentences, fill middle if space allows
        summary_parts = [sentences[0]]
        current_words = len(sentences[0].split())
        
        # Add sentences from the end
        for sentence in reversed(sentences[1:]):
            sentence_words = len(sentence.split())
            if current_words + sentence_words <= max_words - 10:  # Leave some buffer
                summary_parts.append(sentence)
                current_words += sentence_words
            else:
                break
        
        # If we have space and multiple sentences, add ellipsis
        if len(summary_parts) > 1 and current_words < max_words - 5:
            summary = summary_parts[0] + '... ' + summary_parts[-1]
        else:
            summary = summary_parts[0]
        
        # Final word count check
        final_words = summary.split()
        if len(final_words) > max_words:
            summary = ' '.join(final_words[:max_words]) + '...'
        
        return summary
    
    except Exception as e:
        return f"Summarization error: {str(e)}"


@tool("Fetch content from a URL and return the text content (HTML stripped).")
def fetch_url(url: str) -> str:
    """
    Fetch content from a URL and extract text.
    
    Args:
        url: URL to fetch
        
    Returns:
        Text content from the URL (first 2000 characters)
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; Workshop-Agent/1.0)',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        response = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        response.raise_for_status()
        
        content_type = response.headers.get('content-type', '').lower()
        
        if 'text/html' in content_type:
            # Parse HTML and extract text
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Get text content
                text = soup.get_text()
                
                # Clean up whitespace
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk)
                
            except ImportError:
                # Fallback: simple HTML tag removal
                import re
                text = re.sub('<.*?>', '', response.text)
                text = re.sub(r'\s+', ' ', text).strip()
        
        elif 'text/plain' in content_type:
            text = response.text
        
        else:
            return f"Unsupported content type: {content_type}"
        
        # Return first 2000 characters
        if len(text) > 2000:
            text = text[:2000] + "... (truncated)"
        
        return f"Content from {url}:\n\n{text}"
    
    except requests.RequestException as e:
        return f"Failed to fetch {url}: {str(e)}"
    except Exception as e:
        return f"URL fetch error: {str(e)}"


def get_available_tools() -> List[Dict[str, Any]]:
    """Get list of all available tools with their descriptions"""
    tools = []
    
    # Get all functions in this module
    current_module = globals()
    
    for name, func in current_module.items():
        if hasattr(func, '_is_tool') and func._is_tool:
            tools.append({
                'name': name,
                'description': func._tool_description,
                'function': func
            })
    
    return tools


def format_tool_list() -> str:
    """Format available tools as a readable list"""
    tools = get_available_tools()
    
    lines = ["Available Tools:"]
    for i, tool in enumerate(tools, 1):
        lines.append(f"{i}. {tool['name']}: {tool['description']}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Demo the tools
    print("🔧 Agent Tools Demo")
    print("=" * 40)
    
    print("\n1. Web Search:")
    result = web_search("AWS EKS features")
    print(result[:300] + "..." if len(result) > 300 else result)
    
    print("\n2. Calculator:")
    print(f"2^10 = {calculate('2**10')}")
    print(f"sqrt(144) = {calculate('sqrt(144)')}")
    
    print("\n3. Current Time:")
    print(get_current_time())
    
    print("\n4. Text Summarization:")
    long_text = "Amazon Elastic Kubernetes Service (EKS) is a managed Kubernetes service that makes it easy for you to run Kubernetes on AWS and on-premises. Amazon EKS is certified Kubernetes conformant so you can use existing tooling and plugins from partners and the Kubernetes community. Applications running on Amazon EKS are fully compatible with applications running on any standard Kubernetes environment, whether running in on-premises data centers or public clouds."
    print(f"Original ({len(long_text.split())} words): {long_text}")
    print(f"Summary (30 words): {summarize_text(long_text, 30)}")
    
    print(f"\n📋 {format_tool_list()}")