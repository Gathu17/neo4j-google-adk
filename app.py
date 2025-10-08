import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm # For OpenAI support
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types # For creating message Content/Parts
from typing import Optional, Dict, Any
import asyncio

# Convenience libraries for working with Neo4j inside of Google ADK
from neo4j_for_adk import graphdb

from helper import make_agent_caller

from google.adk.tools.tool_context import ToolContext


import warnings
# Ignore all warnings
warnings.filterwarnings("ignore")

import logging
logging.basicConfig(level=logging.CRITICAL)

print("Libraries imported.")

MODEL_GPT = "openai/gpt-4o"

llm = LiteLlm(model=MODEL_GPT)

# Test LLM with a direct call
print(llm.llm_client.completion(model=llm.model, 
                                messages=[{"role": "user", "content": "Are you ready?"}], 
                                tools=[]))

print("\nOpenAI is ready for use.")

async def main():

    def say_hello(person_name: str) -> dict:
        """Formats a welcome message to a named person. 

        Args:
            person_name (str): the name of the person saying hello

        Returns:
            dict: A dictionary containing the results of the query.
                Includes a 'status' key ('success' or 'error').
                If 'success', includes a 'query_result' key with an array of result rows.
                If 'error', includes an 'error_message' key.
        """
        return graphdb.send_query("RETURN 'Hello to you, ' + $person_name AS reply",
        {
            "person_name": person_name
        })

    def say_goodbye() -> dict:
        """Provides a simple farewell message to conclude the conversation."""
        return graphdb.send_query("RETURN 'Goodbye from Cypher!' as farewell")

    greeting_subagent = Agent(
        model=llm,
        name="greeting_subagent_v1",
        instruction="You are the Greeting Agent. Your ONLY task is to provide a friendly greeting to the user. "
                    "Use the 'say_hello' tool to generate the greeting. "
                    "If the user provides their name, make sure to pass it to the tool. "
                    "Do not engage in any other conversation or tasks.",
        description="Handles simple greetings and hellos using the 'say_hello' tool.", # Crucial for delegation
        tools=[say_hello],
    )
    print(f"✅ Agent '{greeting_subagent.name}' created.")

    # --- Farewell Agent ---
    farewell_subagent = Agent(
        # Can use the same or a different model
        model=llm, # Sticking with GPT for this example
        name="farewell_subagent_v1",
        instruction="You are the Farewell Agent. Your ONLY task is to provide a polite goodbye message. "
                    "Use the 'say_goodbye' tool when the user indicates they are leaving or ending the conversation "
                    "(e.g., using words like 'bye', 'goodbye', 'thanks bye', 'see you'). "
                    "Do not perform any other actions.",
        description="Handles simple farewells and goodbyes using the 'say_goodbye' tool.", # Crucial for delegation
        tools=[say_goodbye],
    )
    print(f"✅ Agent '{farewell_subagent.name}' created.")

    root_agent = Agent(
        name="friendly_agent_team_v1", # Give it a new version name
        model=llm,
        description="The main coordinator agent. Delegates greetings/farewells to specialists.",
        instruction="""You are the main Agent coordinating a team. Your primary responsibility is to be friendly.
    
                    You have specialized sub-agents: 
                    1. 'greeting_agent': Handles simple greetings like 'Hi', 'Hello'. Delegate to it for these. 
                    2. 'farewell_agent': Handles simple farewells like 'Bye', 'See you'. Delegate to it for these. 

                    Analyze the user's query. If it's a greeting, delegate to 'greeting_agent'. 
                    If it's a farewell, delegate to 'farewell_agent'. 
                    
                    For anything else, respond appropriately or state you cannot handle it.
                    """,
        tools=[], # No tools for the root agent
        # Key change: Link the sub-agents here!
        sub_agents=[greeting_subagent, farewell_subagent]
    )


    print(f"✅ Root Agent '{root_agent.name}' created with sub-agents: {[sa.name for sa in root_agent.sub_agents]}")



    root_agent_caller = await make_agent_caller(root_agent)

    async def run_team_conversation():
        await root_agent_caller.call("Hello I'm ABK", True)

        await root_agent_caller.call("Thanks, bye!", True)

    # Execute the conversation using await
    await run_team_conversation()

if __name__ == "__main__":
    asyncio.run(main())

# def say_hello_stateful(user_name:str, tool_context:ToolContext):
#     """Says hello to the user, recording their name into state.
    
#     Args:
#         user_name (str): The name of the user.
#     """
#     tool_context.state["user_name"] = user_name
#     print("\ntool_context.state['user_name']:", tool_context.state["user_name"])
#     return graphdb.send_query(
#         f"RETURN 'Hello to you, ' + $user_name + '.' AS reply",
#     {
#         "user_name": user_name
#     })

# def say_goodbye_stateful(tool_context: ToolContext) -> dict:
#     """Says goodbye to the user, reading their name from state."""
#     user_name = tool_context.state.get("user_name", "stranger")
#     print("\ntool_context.state['user_name']:", user_name)
#     return graphdb.send_query("RETURN 'Goodbye, ' + $user_name + ', nice to chat with you!' AS reply",
#     {
#         "user_name": user_name
#     })


# print("✅ State-aware 'say_hello_stateful' and 'say_goodbye_stateful' tools defined.")

# # define a stateful greeting agent. the only difference is that this agent will use the stateful say_hello_stateful tool
# greeting_agent_stateful = Agent(
#     model=llm,
#     name="greeting_agent_stateful_v1",
#     instruction="You are the Greeting Agent. Your ONLY task is to provide a friendly greeting using the 'say_hello' tool. Do nothing else.",
#     description="Handles simple greetings and hellos using the 'say_hello_stateful' tool.",
#     tools=[say_hello_stateful],
# )
# print(f"✅ Agent '{greeting_agent_stateful.name}' redefined.")

# # define a stateful farewell agent
# farewell_agent_stateful = Agent(
#     model=llm,
#     name="farewell_agent_stateful_v1",
#     instruction="You are the Farewell Agent. Your ONLY task is to provide a polite goodbye message using the 'say_goodbye_stateful' tool. Do not perform any other actions.",
#     description="Handles simple farewells and goodbyes using the 'say_goodbye_stateful' tool.",
#     tools=[say_goodbye_stateful],
# )
# print(f"✅ Agent '{farewell_agent_stateful.name}' redefined.")

# root_agent_stateful = Agent(
#     name="friendly_team_stateful", # New version name
#     model=llm,
#     description="The main coordinator agent. Delegates greetings/farewells to specialists.",
#     instruction="""You are the main Agent coordinating a team. Your primary responsibility is to be friendly.

#                 You have specialized sub-agents: 
#                 1. 'greeting_agent_stateful': Handles simple greetings like 'Hi', 'Hello'. Delegate to it for these. 
#                 2. 'farewell_agent_stateful': Handles simple farewells like 'Bye', 'See you'. Delegate to it for these. 

#                 Analyze the user's query. If it's a greeting, delegate to 'greeting_agent_stateful'. If it's a farewell, delegate to 'farewell_agent_stateful'. 
                
#                 For anything else, respond appropriately or state you cannot handle it.
#                 """,
#         tools=[], # Still no tools for root
#         sub_agents=[greeting_agent_stateful, farewell_agent_stateful], # Include sub-agents
#     )

# print(f"✅ Root Agent '{root_agent_stateful.name}' created using agents with stateful tools.")

# root_stateful_caller = await make_agent_caller(root_agent_stateful)

# session = await root_stateful_caller.get_session()

# print(f"Initial State: {session.state}")

# async def run_stateful_conversation():
#     await root_stateful_caller.call("Hello, I'm ABK!")

#     await root_stateful_caller.call("Thanks, bye!")

# # Execute the conversation using await in an async context (like Colab/Jupyter)
# await run_stateful_conversation()

# session = await root_stateful_caller.get_session()

# print(f"\nFinal State: {session.state}")

# async def run_interactive_conversation():
#     while True:
#         user_query = input("Ask me something (or type 'exit' to quit): ")
#         if user_query.lower() == 'exit':
#             break
#         response = await root_stateful_caller.call(user_query)
#         print(f"Response: {response}")

# # Execute the interactive conversation
# await run_interactive_conversation()