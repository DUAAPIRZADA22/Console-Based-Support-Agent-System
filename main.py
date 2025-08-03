import os
import asyncio
from dotenv import load_dotenv
from agents import (
    Agent,
    Runner,
    RunConfig,
    RunContextWrapper,
    function_tool,
    OpenAIChatCompletionsModel
)
from pydantic import BaseModel

# Load .env variables
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

# Setup the model
model = OpenAIChatCompletionsModel(
    model="gpt-4o",
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Pydantic schema for user context
class user_info(BaseModel):
    name: str
    is_premium: bool
    issue_type: str  # "technical", "billing", or "refund"

# Function tools
@function_tool(name="check_account_status")
async def check_account_status(ctx: RunContextWrapper):
    user = ctx.context
    if user.is_premium:
        return f"{user.name} is a premium user. Handle with priority. 🎖️"
    else:
        return f"{user.name} is a standard user."

@function_tool(name="check_refund_policy")
async def check_refund_policy(ctx: RunContextWrapper):
    return "Refunds are only processed within 7 days of purchase, and only for major issues."

@function_tool(name="triage", return_type=str)
async def triage(ctx: RunContextWrapper):
    user = ctx.context
    if user.issue_type in ["billing", "refund"]:
        return "BillingAgent"
    elif user.issue_type == "technical":
        return "TechnicalAgent"
    else:
        return "GeneralSupportAgent"

# Agents
BillingAgent = Agent(
    name="BillingAgent",
    model=model,
    instructions="You are a billing support expert. Handle all billing-related issues and explain policies clearly.",
    tools=[check_account_status, check_refund_policy]
)

TechnicalAgent = Agent(
    name="TechnicalAgent",
    model=model,
    instructions="You are a tech support engineer. Help with technical issues in a simple, polite way.",
    tools=[check_account_status]
)

GeneralSupportAgent = Agent(
    name="GeneralSupportAgent",
    model=model,
    instructions="You handle all general support questions. Be polite and helpful.",
)

SupportTriageAgent = Agent(
    name="SupportTriageAgent",
    model=model,
    instructions="You decide which support agent should handle a query based on issue_type. Use the triage tool.",
    tools=[triage],
)

# Runner
runner = Runner(
    agents=[
        BillingAgent,
        TechnicalAgent,
        GeneralSupportAgent,
        SupportTriageAgent
    ],
    config=RunConfig(
        enable_handoff=True,
        max_handoff_depth=2,
    )
)

# Console application loop
async def main():
    print("🤖 Welcome to the Console Support Agent System!\n")

    while True:
        try:
            user_name = input("👤 Enter your name: ").strip()
            issue_type = input("🔧 Enter issue type (technical / billing / refund): ").strip().lower()
            premium_input = input("💎 Are you a premium user? (yes / no): ").strip().lower()
            is_premium = premium_input in ["yes", "y"]

            user_data = user_info(
                name=user_name,
                is_premium=is_premium,
                issue_type=issue_type
            )

            user_query = input("📝 What's your question? ").strip()

            result = await runner.run(
                agent_name="SupportTriageAgent",
                input=user_query,
                context=user_data,
            )

            print(f"\n💬 AI Response: {result.output}\n")

            cont = input("🔁 Do you want to ask another question? (yes / no): ").strip().lower()
            if cont not in ["yes", "y"]:
                print("👋 Goodbye!")
                break

        except Exception as e:
            print(f"❌ Error: {e}")
            break

if __name__ == "__main__":
    asyncio.run(main())

 
 
