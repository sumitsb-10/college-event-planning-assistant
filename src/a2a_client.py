import asyncio
import uuid

import httpx
from a2a.client import A2ACardResolver, ClientCallContext, create_client
from a2a.helpers import get_message_text
from a2a.types import Message, Part, Role, SendMessageRequest


SERVER_URL = "http://127.0.0.1:41241"


async def ask_policy_reviewer(text: str) -> str:
    async with httpx.AsyncClient() as http_client:
        resolver = A2ACardResolver(http_client, SERVER_URL)
        card = await resolver.get_agent_card()

    print("Discovered remote agent:", card.name)
    client = await create_client(card)

    message = Message(
        role=Role.ROLE_USER,
        message_id=str(uuid.uuid4()),
        context_id=str(uuid.uuid4()),
        parts=[Part(text=text)],
    )

    try:
        stream = client.send_message(
    SendMessageRequest(message=message),
    context=ClientCallContext(timeout=180),
)

        async for event in stream:
            if event.HasField("message"):
                return get_message_text(event.message, delimiter=" ")

        return "The remote agent returned no text."
    finally:
        await client.close()


if __name__ == "__main__":
    request = input("Enter event details and evidence for policy review: ")
    response = asyncio.run(ask_policy_reviewer(request))
    print("\nRemote A2A policy review:\n")
    print(response)