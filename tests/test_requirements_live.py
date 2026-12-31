import asyncio

from app.agents.requirements import RequirementsAnalyst
from app.agents.schemas import AgentInput
from app.providers.registry import load_registry
import pytest

pytestmark = pytest.mark.live

async def main():
    # Load configured providers from .env
    registry = load_registry()

    # Select Gemini
    provider = registry.get("gemini")
    model = registry.model_for("gemini")

    # Create the agent
    analyst = RequirementsAnalyst(
        provider=provider,
        model=model,
    )

    # Give the agent a software request
    request = AgentInput(
        task="""
        Build an Android file manager application.

        Users should be able to browse files, create folders,
        rename files, move files, and delete files.

        The application must work offline.
        """
    )

    # Execute the agent
    result = await analyst.run(request)

    print("\nFINISH REASON:", result.finish_reason)
    print("OUTPUT TOKENS:", result.output_tokens)

    print("\nRAW RESPONSE:")
    print(result.raw_response)

    # Display the result
    print("\nSUCCESS:", result.success)
    print("\nPROVIDER:", result.provider)
    print("MODEL:", result.model)

    if result.success:
        print("\nGENERATED REQUIREMENTS:")
        print(result.artifact.model_dump_json(indent=2))
    else:
        print("\nVALIDATION ERRORS:")
        for error in result.validation_errors:
            print("-", error)


if __name__ == "__main__":
    asyncio.run(main())
