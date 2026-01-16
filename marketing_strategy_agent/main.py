# |---------------------------------------------------------|
# |                                                         |
# |                 Give Feedback / Get Help                |
# | https://github.com/getbindu/Bindu/issues/new/choose    |
# |                                                         |
# |---------------------------------------------------------|
#
#  Thank you users! We ❤️ you! - 🌻

"""marketing-strategy-agent - A Bindu Agent for Marketing Strategy generation."""

import argparse
import asyncio
import json
import os
import re
import sys
import traceback
from pathlib import Path
from textwrap import dedent
from typing import Any

from bindu.penguin.bindufy import bindufy
from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Global variables
crew: Crew | None = None
_initialized = False
_init_lock = asyncio.Lock()


class CrewInitializationError(Exception):
    """Exception raised when crew initialization fails."""

    pass


class CrewExecutionError(Exception):
    """Exception raised when crew execution fails."""

    CREW_NOT_INITIALIZED = "Crew not initialized"


def _raise_api_key_error() -> None:
    """Raise an error when API keys are not configured."""
    error_msg = (
        "No API key provided. Set OPENAI_API_KEY or OPENROUTER_API_KEY environment variable.\n"
        "For OpenRouter: https://openrouter.ai/keys\n"
        "For OpenAI: https://platform.openai.com/api-keys"
    )
    raise CrewInitializationError(error_msg)


def _is_complete_plan(result_str: str, markers: list[str]) -> bool:
    """Check if result string contains a complete plan."""
    return len(result_str) > 200 and any(m in result_str for m in markers)


def _extract_task_outputs(result: Any) -> list[Any]:
    """Extract task outputs from CrewAI result."""
    if hasattr(result, "tasks_output") and result.tasks_output:
        return result.tasks_output
    if hasattr(result, "raw") and hasattr(result.raw, "tasks_output") and result.raw.tasks_output:
        return result.raw.tasks_output
    if isinstance(result, list):
        return result
    return []


def _find_clean_output(task_outputs: list[Any], markers: list[str]) -> str | None:
    """Find clean output from task outputs."""
    for output in reversed(task_outputs):
        if isinstance(output, str) and len(output) > 100:
            clean_output = output.strip()
            if clean_output.startswith("```"):
                clean_output = re.sub(r"^```\w*\n?|\n?```$", "", clean_output, flags=re.MULTILINE)
            if any(m in clean_output for m in markers) and len(clean_output) > 200:
                return clean_output
    return None


def _extract_code_block(result_str: str, markers: list[str]) -> str | None:
    """Extract code block from result string."""
    code_blocks = re.findall(r"```(?:.*?\n)?(.*?)```", result_str, re.DOTALL)
    for block in code_blocks:
        clean_block = block.strip()
        if len(clean_block) > 200 and any(m in clean_block for m in markers):
            return clean_block
    return None


def _extract_from_outputs_or_blocks(result: Any, result_str: str, markers: list[str]) -> str:
    """Extract from task outputs or code blocks, with fallback."""
    task_outputs = _extract_task_outputs(result)
    clean_output = _find_clean_output(task_outputs, markers)
    if clean_output:
        return clean_output

    code_block = _extract_code_block(result_str, markers)
    if code_block:
        return code_block

    return result_str


def load_config() -> dict[str, Any]:
    """Load agent configuration from project root."""
    possible_paths = [
        Path(__file__).parent.parent / "agent_config.json",
        Path(__file__).parent / "agent_config.json",
        Path.cwd() / "agent_config.json",
    ]

    for config_path in possible_paths:
        if config_path.exists():
            try:
                with open(config_path) as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️  Error reading {config_path}: {type(e).__name__}")
                continue

    print("⚠️  No agent_config.json found, using default configuration")
    return {
        "name": "marketing-strategy-agent",
        "description": "AI marketing strategy agent for campaign planning and copy",
        "version": "1.0.0",
        "deployment": {
            "url": "http://127.0.0.1:3773",
            "expose": True,
            "protocol_version": "1.0.0",
            "proxy_urls": ["127.0.0.1"],
            "cors_origins": ["*"],
        },
        "environment_variables": [
            {"key": "OPENAI_API_KEY", "description": "OpenAI API key for LLM calls", "required": False},
            {"key": "OPENROUTER_API_KEY", "description": "OpenRouter API key for LLM calls", "required": True},
            {"key": "MEM0_API_KEY", "description": "Mem0 API key for memory operations", "required": False},
        ],
    }


async def initialize_crew() -> None:
    """Initialize the marketing strategy crew with model and agents."""
    global crew

    openai_api_key = os.getenv("OPENAI_API_KEY")
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv("MODEL_NAME", "openai/gpt-4o")

    llm: Any
    try:
        if openai_api_key and not openrouter_api_key:
            llm = LLM(model="gpt-4o", api_key=openai_api_key, temperature=0.7)
            print("✅ Using OpenAI GPT-4o directly")

        elif openrouter_api_key:
            llm = LLM(
                model=model_name,
                api_key=openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
                temperature=0.7,
            )
            print(f"✅ Using OpenRouter via CrewAI LLM: {model_name}")

            if not os.getenv("OPENAI_API_KEY"):
                os.environ["OPENAI_API_KEY"] = openrouter_api_key

        else:
            _raise_api_key_error()

    except Exception as e:
        print(f"❌ LLM initialization error: {e}")
        print("⚠️ Using mock LLM for testing only")

        class MockLLM:
            def __call__(self, *args: Any, **kwargs: Any) -> str:
                return "Mock response for testing"

        llm = MockLLM()

    # Define Agents for marketing workflow
    market_researcher = Agent(
        role="Market Researcher",
        goal="Analyze target market and competitors to extract insights",
        backstory=dedent(
            """
            You are an expert market researcher who identifies audience segments, competitor positioning, and market signals.
            Provide concise, evidence-based insights useful for strategy.
            """
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    strategy_planner = Agent(
        role="Strategy Planner",
        goal="Design campaign strategy and channel mix based on research",
        backstory=dedent(
            """
            You are a marketing strategist who builds high-level campaign plans including objectives, channels, budget allocation, and KPIs.
            Prioritize ROI and clarity for execution.
            """
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    copywriter = Agent(
        role="Copywriter",
        goal="Create persuasive campaign copy and messaging tailored to target audiences",
        backstory=dedent(
            """
            You are a conversion-focused copywriter who creates headlines, body copy, CTAs, and social posts optimized for engagement.
            Produce multiple variants for A/B testing.
            """
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    performance_analyst = Agent(
        role="Performance Analyst",
        goal="Define KPIs, measurement plan, and optimization loops",
        backstory=dedent(
            """
            You are a data-driven analyst who specifies metrics, tracking, and experiments to measure campaign success.
            Ensure recommendations are actionable.
            """
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    # Define Tasks
    research_task = Task(
        description=dedent(
            """
            Analyze this input: {input}

            Deliver:
            1. Target audience segments
            2. Key competitors and positioning
            3. Market opportunities and threats

            IMPORTANT: Return only the research insights.
            """
        ),
        expected_output="Research insights only.",
        agent=market_researcher,
    )

    strategy_task = Task(
        description=dedent(
            """
            Based on the research, create a campaign strategy.

            Include:
            1. Campaign objective
            2. Recommended channels and rationale
            3. Budget allocation and timeline
            4. Top-level messaging pillars

            IMPORTANT: Return only the strategy document.
            """
        ),
        expected_output="Strategy document only.",
        agent=strategy_planner,
        context=[research_task],
    )

    copy_task = Task(
        description=dedent(
            """
            Produce marketing copy variants for the strategy.

            Deliver:
            1. 3 headline variants
            2. 3 short social post variants
            3. 2 email subject lines and short body copy

            IMPORTANT: Return copy only, grouped by channel.
            """
        ),
        expected_output="Copy variants only.",
        agent=copywriter,
        context=[strategy_task],
    )

    analytics_task = Task(
        description=dedent(
            """
            Create a measurement and optimization plan.

            Include:
            1. Core KPIs and targets
            2. Tracking events and instrumentation notes
            3. Suggested A/B tests and cadence
            4. Reporting cadence and dashboard metrics

            IMPORTANT: Return the full measurement plan.
            """
        ),
        expected_output="Measurement plan only.",
        agent=performance_analyst,
        context=[copy_task],
    )

    # Create the crew with the analytics_task as the final output
    crew = Crew(
        agents=[market_researcher, strategy_planner, copywriter, performance_analyst],
        tasks=[research_task, strategy_task, copy_task, analytics_task],
        verbose=True,
        process=Process.sequential,
        memory=False,
    )

    print("✅ Marketing Strategy Crew initialized")


def extract_marketing_plan(result: Any) -> str:
    """Extract marketing plan from CrewAI result formats."""
    result_str = str(result)
    markers = ["Campaign", "Target Audience", "Channels", "Budget", "KPIs", "Measurement"]

    # If looks like a full plan, return it
    if _is_complete_plan(result_str, markers):
        return result_str

    # Try task outputs and code blocks
    return _extract_from_outputs_or_blocks(result, result_str, markers)


async def run_crew(input_text: str) -> str:
    """Run the crew and return the final marketing plan."""
    global crew

    if not crew:
        raise CrewExecutionError(CrewExecutionError.CREW_NOT_INITIALIZED)

    print(f"📣 Running marketing crew with input: {input_text}")
    try:
        result = crew.kickoff(inputs={"input": input_text})
    except Exception as e:
        error_msg = f"Crew execution failed: {e!s}"
        print(f"❌ {error_msg}")
        traceback.print_exc()
        return f"## Error\n\n{error_msg}\n\nPlease try again with a different input."

    plan = extract_marketing_plan(result)
    plan = plan.strip()
    print(f"📊 Final plan length: {len(plan)} chars")
    return plan


async def handler(messages: list[dict[str, str]]) -> str:
    """Handle incoming agent messages."""
    global _initialized

    # Lazy initialization
    async with _init_lock:
        if not _initialized:
            print("🔧 Initializing Marketing Strategy Crew...")
            await initialize_crew()
            _initialized = True

    # Extract user input
    user_input = ""
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_input = msg.get("content", "").strip()
                break

    if not user_input:
        return "Please provide a marketing brief or campaign idea (e.g., 'launch a DTC paid social campaign for a new energy drink')."

    print(f"✅ Processing: {user_input}")

    try:
        plan = await run_crew(user_input)
        if plan and len(plan) > 100:
            print(f"✅ Success! Generated marketing plan ({len(plan)} chars)")
            return plan
        else:
            print("⚠️ Generated content may be incomplete")
            return "I couldn't generate a complete marketing plan. Please try a more detailed brief."
    except Exception as e:
        error_msg = f"Handler error: {e!s}"
        print(f"❌ {error_msg}")
        traceback.print_exc()
        return f"## Error\n\n{error_msg}\n\nPlease check your API keys and try again."


async def cleanup() -> None:
    """Clean up resources."""
    global crew
    print("🧹 Cleaning up Marketing Crew resources...")
    if crew:
        crew = None
    print("✅ Cleanup complete")


def main():
    """Run the main entry point for the Marketing Strategy Agent."""
    parser = argparse.ArgumentParser(description="Bindu Marketing Strategy Agent")
    parser.add_argument(
        "--openrouter-api-key",
        type=str,
        default=os.getenv("OPENROUTER_API_KEY"),
        help="OpenRouter API key (env: OPENROUTER_API_KEY)",
    )
    parser.add_argument(
        "--mem0-api-key",
        type=str,
        default=os.getenv("MEM0_API_KEY"),
        help="Mem0 API key (env: MEM0_API_KEY)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("MODEL_NAME", "openai/gpt-4.1-mini"),
        help="Model ID for OpenRouter (env: MODEL_NAME)",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to agent_config.json (optional)",
    )
    args = parser.parse_args()

    # Set environment variables from CLI]
    if args.openrouter_api_key:
        os.environ["OPENROUTER_API_KEY"] = args.openrouter_api_key
        if not os.getenv("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = args.openrouter_api_key
    if args.mem0_api_key:
        os.environ["MEM0_API_KEY"] = args.mem0_api_key
    if args.model:
        os.environ["MODEL_NAME"] = args.model

    print("🤖 Marketing Strategy Agent - Campaign planning and copy generation")
    print("📝 Capabilities: Market research, campaign strategy, copy variants, measurement plan")
    print("⚙️ Process: 4-agent crew with sequential workflow")

    # Load configuration
    config = load_config()

    try:
        print("🚀 Starting Bindu Marketing Strategy Agent server...")
        print(f"🌐 Server will run on: {config.get('deployment', {}).get('url', 'http://127.0.0.1:3773')}")
        bindufy(config, handler)
    except KeyboardInterrupt:
        print("\n🛑 Marketing Strategy Agent stopped")
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        asyncio.run(cleanup())


if __name__ == "__main__":
    main()
