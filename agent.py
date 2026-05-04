import re
import pandas as pd
from typing import Tuple, Optional

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_groq import ChatGroq
from sqlalchemy import create_engine

from db_utils import get_schema_info, run_query, get_table_name


def extract_sql_from_response(response: str) -> Optional[str]:
    """
    Extract the SQL query from the agent's response text.
    Handles markdown code blocks and plain SQL.
    """
    # Try ```sql ... ``` block
    match = re.search(r"```(?:sql)?\s*(SELECT[\s\S]+?)```", response, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Try plain SELECT statement
    match = re.search(r"(SELECT[\s\S]+?;)", response, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Try SELECT without semicolon (till end)
    match = re.search(r"(SELECT[\s\S]+)", response, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return None


def create_agent(engine, groq_api_key: str, model_name: str = "llama3-70b-8192"):
    """
    Create and return a LangChain SQL agent connected to the SQLite engine.
    """
    # LangChain SQLDatabase needs a connection URL; re-wrap engine
    db = SQLDatabase(engine)

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=model_name,
        temperature=0,
    )

    agent_executor = create_sql_agent(
        llm=llm,
        db=db,
        verbose=True,
        agent_type="openai-tools",
        max_iterations=10,
        max_execution_time=60,
        handle_parsing_errors=True,
    )
    return agent_executor


def run_agent(
    engine,
    question: str,
    groq_api_key: str,
    model_name: str = "llama3-70b-8192",
) -> Tuple[str, Optional[str], Optional[pd.DataFrame]]:
    """
    Run the SQL agent for a given question.

    Returns:
        answer      – plain-text answer from the agent
        sql_query   – extracted SQL string (or None)
        result_df   – DataFrame of query results (or None)
    """
    table_name = get_table_name(engine)
    schema = get_schema_info(engine, table_name)

    system_hint = (
        f"You are an expert SQL analyst. The SQLite database has a single table called '{table_name}'.\n"
        f"Schema:\n{schema}\n\n"
        "Always show the SQL query you used. "
        "Return the final answer clearly and concisely."
    )

    full_question = f"{system_hint}\n\nUser question: {question}"

    try:
        agent = create_agent(engine, groq_api_key, model_name)
        response = agent.invoke({"input": full_question})
        answer = response.get("output", str(response))
    except Exception as e:
        return f"Agent error: {str(e)}", None, None

    # Extract SQL from the answer
    sql_query = extract_sql_from_response(answer)

    # Run SQL independently to get a clean DataFrame
    result_df = None
    if sql_query:
        try:
            result_df = run_query(engine, sql_query)
        except Exception:
            # SQL extraction might have been imperfect; ignore
            result_df = None

    return answer, sql_query, result_df
