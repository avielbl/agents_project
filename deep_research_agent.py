import os
from dotenv import load_dotenv
import google.generativeai as genai
from tavily import TavilyClient
import gradio as gr
from typing import List, Dict, Any
from langdetect import detect
import re

# Load environment variables from .env file
load_dotenv()

# Configure the Gemini API with your API key
gemini_api_key = os.getenv("GEMINI_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

MODEL_NAME = "gemini-2.5-flash-lite"

if not gemini_api_key or not tavily_api_key:
    raise ValueError("Both GEMINI_API_KEY and TAVILY_API_KEY must be set in the .env file.")

# Initialize the Gemini and Tavily clients
genai.configure(api_key=gemini_api_key)
tavily_client = TavilyClient(api_key=tavily_api_key)


# --- Language Detection Functions ---
def is_hebrew(text: str) -> bool:
    """
    Detects if a text contains Hebrew characters.
    Uses a regex pattern to check for Hebrew Unicode range.
    """
    # Hebrew Unicode range (0x0590-0x05FF)
    hebrew_pattern = re.compile(r'[\u0590-\u05FF]')
    return bool(hebrew_pattern.search(text))

def is_mainly_hebrew(text: str) -> bool:
    """
    Determines if Hebrew is the main language in the text.
    Falls back to character-based detection if langdetect fails.
    """
    # First try using langdetect
    try:
        lang = detect(text)
        return lang == 'he'  # 'he' is the language code for Hebrew
    except:
        # If langdetect fails, fallback to checking if text contains significant Hebrew
        hebrew_chars = sum(1 for c in text if '\u0590' <= c <= '\u05FF')
        total_chars = len(text.strip())
        return hebrew_chars > 0 and hebrew_chars / total_chars > 0.3  # If >30% is Hebrew


# --- 2. Define the Web Search Tool ---
def web_search(query: str) -> str:
    """
    Performs a web search using the Tavily API to find information on a given query.
    Returns a formatted string containing search results with sources.

    Args:
        query (str): The search query.
    """
    print(f"\n🔎 Performing web search for: '{query}'...")
    try:
        # Call the Tavily search API
        response = tavily_client.search(query=query, search_depth="advanced", max_results=5)

        # Format the results into a string with sources
        results_str = "\n".join(
            f"- {res['content']} (Source: {res['url']})" for res in response['results']
        )
        print("✅ Web search completed.")
        return results_str
    except Exception as e:
        print(f"❌ Error during web search: {e}")
        return f"Error performing web search: {e}"


# --- 3. Define the Research Agent ---
research_agent_model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    system_instruction="""
    You are an expert research agent. Your goal is to produce a comprehensive, well-structured,
    and factual report on a given topic.

    Your operational workflow is as follows:
    1.  **Deconstruct the Topic:** First, break down the main research topic into a series of logical, targeted sub-questions. This forms your research plan.
    2.  **Execute Searches:** For each sub-question, you MUST use the `web_search` tool to gather information from multiple reliable sources. Always call the web_search tool for any factual information.
    3.  **Synthesize Findings:** After gathering information, synthesize the findings into a coherent narrative. Do not just list facts; explain their significance and how they connect.
    4.  **Cite Everything:** CRITICAL: For every piece of information or claim you include in your report, you MUST provide an inline citation by referencing the source URL from the search results.
    5.  **Structure the Report:** Format the final output as a clean, professional markdown report. Use headings, subheadings, bullet points, and bold text to improve readability. The report should begin with a brief introduction and end with a summary.

    IMPORTANT: You must always use the web_search tool to gather information. Do not rely on your own knowledge alone. For any topic, break it down into searchable queries and use web_search for each. 
    
    Never claim you cannot access the internet or perform searches - you can and must use the web_search function provided to you.
    """,
    tools=[web_search],
    generation_config={"temperature": 0.2}
)


# --- 4. Define the Router Agent ---
router_agent_model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    system_instruction="""
    You are a router agent responsible for analyzing user queries and determining the best way to respond.
    
    You have two options:
    1. For questions that require in-depth research, factual information, or data gathering, respond with: 
       "RESEARCH_NEEDED: [original query]"
       
    2. For general questions, casual conversation, clarifications, or follow-ups to previous research 
       that don't need new research, respond with:
       "DIRECT_RESPONSE: [appropriate response using chat history]"
    
    Examples of queries requiring research:
    - "What are the latest advancements in quantum computing?"
    - "How has climate change affected polar bear populations?"
    - "Explain the economic impact of remote work trends since 2020"
    
    Examples of queries for direct response:
    - "Thanks for the information"
    - "Can you clarify what you meant earlier about [topic already discussed]?"
    - "How are you today?"
    - "Summarize what you just told me"
    
    Always begin your response with either "RESEARCH_NEEDED:" or "DIRECT_RESPONSE:" to indicate your decision.
    """
)


# --- 5. Chat Application Class ---
class ResearchChatApp:
    def __init__(self):
        self.chat_history = []
        self.research_chat = research_agent_model.start_chat(enable_automatic_function_calling=True)
        self.router_chat = router_agent_model.start_chat()
        self.conversation_context = ""

    def route_query(self, query: str) -> str:
        """
        Routes the query to either the research agent or provides a direct response.
        """
        # Provide context from chat history to the router
        context_message = f"Previous conversation: {self.conversation_context}\n\nUser query: {query}"

        # Get routing decision
        router_response = self.router_chat.send_message(context_message)
        routing_decision = router_response.text.strip()

        print(f"Router decision: {routing_decision[:50]}...")

        # Process based on routing decision
        if routing_decision.startswith("RESEARCH_NEEDED:"):
            return self.handle_research_query(query)
        else:
            return self.handle_direct_response(query, routing_decision)

    def handle_research_query(self, query: str) -> str:
        """
        Processes a query through the research agent.
        """
        print(f"🔍 Processing research query: {query}")

        # Make sure the research chat is configured to use the tool
        response = self.research_chat.send_message(
            query,
            tools=[web_search],
            stream=False
        )

        # Print debug info
        print(f"Function calls made: {response.candidates[0].content.parts}")

        result = response.text

        # Update conversation context with the research result
        self.update_conversation_context(query, result)

        return result

    def handle_direct_response(self, query: str, routing_decision: str) -> str:
        """
        Provides a direct response without calling the research agent.
        """
        print(f"💬 Providing direct response for: {query}")

        # Extract the response from the routing decision
        if "DIRECT_RESPONSE:" in routing_decision:
            response = routing_decision.split("DIRECT_RESPONSE:", 1)[1].strip()
        else:
            # Fallback if the format isn't as expected
            response = "I'm not sure how to respond to that. Could you rephrase your question?"

        # Update conversation context
        self.update_conversation_context(query, response)

        return response

    def update_conversation_context(self, query: str, response: str) -> None:
        """
        Updates the conversation context with the new query and response.
        Keeps only the most recent exchanges to avoid context overload.
        """
        # Add the new exchange
        self.chat_history.append({"user": query, "assistant": response})

        # Maintain a limited context window (last 5 exchanges)
        recent_history = self.chat_history[-5:] if len(self.chat_history) > 5 else self.chat_history

        # Format the context
        context_parts = []
        for exchange in recent_history:
            context_parts.append(f"User: {exchange['user']}")
            context_parts.append(f"Assistant: {exchange['assistant']}")

        self.conversation_context = "\n".join(context_parts)


# --- 6. Gradio UI Setup ---
def create_gradio_interface():
    """
    Creates and launches the Gradio interface for the chat application.
    """
    # Initialize the chat application
    app = ResearchChatApp()

    # Define custom CSS for RTL support
    rtl_css = """
    .rtl-text {
        direction: rtl;
        text-align: right;
        font-family: 'Arial', 'David', sans-serif;
    }
    
    .ltr-text {
        direction: ltr;
        text-align: left;
    }
    
    /* Fix for markdown rendering in RTL */
    .rtl-text ul, .rtl-text ol {
        padding-right: 2em;
        padding-left: 0;
    }
    
    .rtl-text blockquote {
        border-right: 4px solid #ddd;
        border-left: none;
        padding-right: 10px;
        padding-left: 0;
        margin-right: 20px;
        margin-left: 0;
    }
    """

    # Define the chat function for Gradio
    def respond(message, history):
        # Process the query through the app
        response = app.route_query(message)

        # Check if input or output contains Hebrew
        input_is_hebrew = is_mainly_hebrew(message)
        output_is_hebrew = is_mainly_hebrew(response)

        # Add HTML wrapper for proper text direction
        if input_is_hebrew:
            print("Hebrew detected in input - applying RTL styling")

        if output_is_hebrew:
            print("Hebrew detected in output - applying RTL styling")
            # Wrap the response in an RTL div
            response = f'<div class="rtl-text">{response}</div>'
        else:
            response = f'<div class="ltr-text">{response}</div>'

        return response

    # Create the Gradio interface with custom CSS
    interface = gr.ChatInterface(
        fn=respond,
        title="AI Research Assistant",
        description="Ask me anything! For complex research topics, I'll gather information and create a detailed report. For simpler questions, I'll answer directly.",
        examples=[
            "What are the latest advancements in quantum computing?",
            "The impact of Agentic AI on the software development lifecycle in 2025",
            "How do self-driving cars work?",
            "Tell me about the history of artificial intelligence",
            "מה הן ההתפתחויות האחרונות בתחום הבינה המלאכותית?"  # Hebrew example
        ],
        theme="soft",
        css=rtl_css
    )

    return interface


# --- 7. Main Execution Block ---
if __name__ == "__main__":
    interface = create_gradio_interface()
    interface.launch(share=True)
