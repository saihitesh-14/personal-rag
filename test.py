import os                          # lets Python access your system/environment
from dotenv import load_dotenv     # loads your .env file into memory
from anthropic import Anthropic    # the official Anthropic SDK

# This reads your .env file and makes the keys available
# Without this line, Anthropic() won't find your API key
load_dotenv()

# This creates a client that can talk to Claude
# It automatically reads ANTHROPIC_API_KEY from your .env
client = Anthropic()

# This is an actual API call — your code talking to Claude
message = client.messages.create(
    model="claude-haiku-4-5-20251001",  # cheapest Claude model, good for testing
    max_tokens=100,                      # max length of the response
    messages=[
        {
            "role": "user",             # "user" = your message
            "content": "Say hi and confirm my API setup is working."
        }
    ]
)

# Claude's response is in message.content[0].text
# The [0] is because Claude can return multiple content blocks
print(message.content[0].text)