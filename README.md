# AI Research Assistant

A sophisticated AI research assistant built with Google's Gemini API that can analyze user queries, perform web searches, and generate detailed research reports. The application features a router agent that decides whether to conduct research or provide direct responses, and includes multilingual support with automatic RTL text formatting for Hebrew.

## Features

- **Router Agent**: Analyzes queries to determine if they need in-depth research or can be answered directly
- **Research Agent**: Conducts web searches, synthesizes information, and generates comprehensive reports with citations
- **Web Search Integration**: Uses Tavily API to retrieve up-to-date information
- **Multilingual Support**: Automatically detects Hebrew text and applies right-to-left formatting
- **Conversational Memory**: Maintains chat history to provide context for follow-up questions
- **User-Friendly Interface**: Built with Gradio for an intuitive chat experience

## Prerequisites

- Python 3.8+
- Google Gemini API key
- Tavily API key

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/yourusername/ai-research-assistant.git
   cd ai-research-assistant
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root with your API keys:
   ```
   GEMINI_API_KEY=your_gemini_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```

## Usage

Run the application:
```
python deep_research_agent.py
```

The Gradio interface will launch in your default web browser. You can:
- Ask complex research questions
- Ask for clarification on previous responses
- Ask questions in Hebrew (the interface will automatically adjust to RTL)

## Example Queries

- "What are the latest advancements in quantum computing?"
- "The impact of Agentic AI on the software development lifecycle in 2025"
- "How do self-driving cars work?"
- "Tell me about the history of artificial intelligence"
- "מה הן ההתפתחויות האחרונות בתחום הבינה המלאכותית?" (Hebrew example)

## How It Works

1. When a user submits a query, the **Router Agent** analyzes it along with conversation history
2. If research is needed, the **Research Agent** is activated:
   - It breaks down the topic into sub-questions
   - Performs web searches for each sub-question
   - Synthesizes the information into a comprehensive report with citations
3. For follow-up questions or clarifications, the system provides direct responses without additional research
4. For Hebrew text, the system automatically applies RTL formatting

## License

MIT License

## Acknowledgments

- Google Generative AI for the Gemini models
- Tavily for the search API
- Gradio for the user interface framework
