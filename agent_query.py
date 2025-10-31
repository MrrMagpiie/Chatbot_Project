import sys, warnings, asyncio
from pathlib import Path
import pandas as pd
import logging

from llama_index.core import VectorStoreIndex, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from llama_index.core.tools import QueryEngineTool

# MODIFIED: Correct import for ReActAgent
from llama_index.core.agent.workflow import ReActAgent
from llama_index.experimental.query_engine import PandasQueryEngine

warnings.filterwarnings("ignore", message=".*validate_default.*")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

async def main():
    # --- 1. Settings (LLM and Embed Model) ---
    print("Setting up LLM and Embeddings")
    Settings.llm = Ollama(model="qwen2.5:3b-instruct", request_timeout=600)
    Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/e5-small-v2")


    # --- 2. Load Existing PDF Index (Fast) ---
    print("Connecting to existing vector database")
    try:
        client = chromadb.PersistentClient(path="chroma_db")
        collection = client.get_collection("rag_demo") # Get, don't create
        vstore = ChromaVectorStore(chroma_collection=collection)
        
        # This line loads the index from the existing vector store
        pdf_index = VectorStoreIndex.from_vector_store(vector_store=vstore)
        
    except Exception as e:
        print(f"\nError connecting to ChromaDB: {e}")
        print("\n--- Did you run 'setup_index.py' first? ---")
        sys.exit(1)


    # --- 3. Load CSV Data (Fast) ---
    csv_file = Path("csv_data/Infinity Statistics Initiative.csv")
    if not csv_file.exists():
        print(f"CSV file not found at {csv_file}. Please create it. Exiting.")
        sys.exit()
        
    print(f"Loading CSV: {csv_file}")
    df = pd.read_csv(csv_file)


    # --- 4. Create Tools ---
    print("Creating Query Engines and Tools")

    # Vector Query Engine
    pdf_query_engine = pdf_index.as_query_engine(
        similarity_top_k=4, response_mode="compact"
    )
    pdf_tool = QueryEngineTool.from_defaults(
        query_engine=pdf_query_engine,
        name="pdf_rules_retriever",
        description="Use this tool to answer questions about the game rules, lore, and text from the PDF documents."
    )

    # Pandas Query Engine
    csv_query_engine = PandasQueryEngine(df=df, llm=Settings.llm, verbose=False)
    csv_tool = QueryEngineTool.from_defaults(
        query_engine=csv_query_engine,
        name="csv_stats_calculator",
        description=(
            "Use this tool to answer questions about any of the following statistics Winrate,Won,Played,OP,VP"
            "It can also perform calculations like sum, average, "
            "min, max, etc., on the data."
        )
    )

    # --- 5. Create Agent ---
    print("Creating agent...")
    tools = [pdf_tool, csv_tool]
    agent = ReActAgent(tools=tools, llm=Settings.llm, verbose=False)

    # --- 6. Query the Agent ---
    print("Agent is ready. Ask a question!")


    system_prompt = "Only answer from the provided context. For questions relating to Winrate,Won,Played,OP,and VP use the csv_stats_calculator for all other questions use the pdf_rules_retriever"

    prompts = {}
    prompts['prompt1'] = "What is the name of the game the provided context describes"
    prompts['prompt2'] = "What is the average VP for all factions"
    prompts['prompt3'] = "Which faction has the highest Winrate"
    prompts['prompt4'] = "Based on the rules PDF, what is a 'Face to Face' roll"
    prompts['prompt5'] = 'list the availible factions in the game'

    for prompt_key, prompt_value in prompts.items():
        print(f"\nQuery ({prompt_key}): {prompt_value}")
        response = await agent.run(f'{system_prompt} {prompt_value}') 
        print(f"Agent: {response}")
    
    print("\n--- All prompts processed. ---")
    print(f'Actual VP Average: {df['VP'].mean()}')
    print(f'Actual Highest WinRate: {df.loc[df['Winrate'].idxmax(),'Faction']}')

if __name__ == "__main__":
    asyncio.run(main())