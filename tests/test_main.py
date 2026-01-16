from unittest.mock import AsyncMock, patch

import pytest

from marketing_strategy_agent.main import handler


@pytest.mark.asyncio
async def test_handler_returns_response():
    """Test that handler accepts messages and returns a response."""
    messages = [{"role": "user", "content": "Create a marketing strategy for a new product"}]

    # Mock the run_crew function to return a marketing plan (must be > 100 chars)
    mock_plan = """## Marketing Strategy

    Campaign: Product Launch
    Target Audience: Young professionals aged 25-35
    Channels: Social media, email marketing, content marketing
    Budget: $50,000
    KPIs: CTR >3%, Conversion rate >5%, ROI >300%
    """

    # Mock _initialized to skip initialization and run_crew to return our mock
    with (
        patch("marketing_strategy_agent.main._initialized", True),
        patch("marketing_strategy_agent.main.run_crew", new_callable=AsyncMock, return_value=mock_plan),
    ):
        result = await handler(messages)

    # Verify we get a result back
    assert result is not None
    assert isinstance(result, str)
    assert len(result) > 100
    assert "Marketing Strategy" in result or "Campaign" in result or "Target Audience" in result


@pytest.mark.asyncio
async def test_handler_with_empty_input():
    """Test that handler handles empty input correctly."""
    messages = [{"role": "user", "content": ""}]

    with patch("marketing_strategy_agent.main._initialized", True):
        result = await handler(messages)

    # Should return a helpful message
    assert result is not None
    assert isinstance(result, str)
    assert "marketing brief" in result.lower() or "campaign idea" in result.lower()


@pytest.mark.asyncio
async def test_handler_initialization():
    """Test that handler initializes on first call."""
    messages = [{"role": "user", "content": "Test marketing campaign"}]

    mock_plan = "## Marketing Strategy\n\nCampaign plan for test product"

    # Start with _initialized as False to test initialization path
    with (
        patch("marketing_strategy_agent.main._initialized", False),
        patch("marketing_strategy_agent.main.initialize_crew", new_callable=AsyncMock) as mock_init,
        patch("marketing_strategy_agent.main.run_crew", new_callable=AsyncMock, return_value=mock_plan),
    ):
        result = await handler(messages)

        # Verify initialization was called
        mock_init.assert_called_once()
        assert result is not None
        assert isinstance(result, str)


@pytest.mark.asyncio
async def test_handler_error_handling():
    """Test that handler handles errors gracefully."""
    messages = [{"role": "user", "content": "Create a campaign"}]

    # Mock run_crew to raise an exception
    with (
        patch("marketing_strategy_agent.main._initialized", True),
        patch("marketing_strategy_agent.main.run_crew", new_callable=AsyncMock, side_effect=Exception("Test error")),
    ):
        result = await handler(messages)

        # Should return error message
        assert result is not None
        assert isinstance(result, str)
        assert "error" in result.lower() or "check" in result.lower()
