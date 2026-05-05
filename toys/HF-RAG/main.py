import datasets
from langchain_core.documents import Document
from tools import GuestInfoRetrieverTool, WeatherInfoTool, HubStatsTool, EnglishDuckDuckGoSearchTool
from smolagents import LiteLLMModel, CodeAgent

# Load the dataset
guest_dataset = datasets.load_dataset("agents-course/unit3-invitees", split="train")

# Convert dataset entries into Document objects
docs = [
    Document(
        page_content="\n".join([
            f"Name: {guest['name']}",
            f"Relation: {guest['relation']}",
            f"Description: {guest['description']}",
            f"Email: {guest['email']}"
        ]),
        metadata={"name": guest["name"]}
    )
    for guest in guest_dataset
]


search_tool = EnglishDuckDuckGoSearchTool()
hub_stats_tool = HubStatsTool()
weather_info_tool = WeatherInfoTool()
guest_info_tool = GuestInfoRetrieverTool(docs)

# Initialize the LiteLLM model using Ollama qwen3.5
model = LiteLLMModel(
    model_id="ollama/qwen3.5", 
    api_base="http://127.0.0.1:11434",
    temperature=0.3
)

# Create Alfred, our gala agent, with the guest info tool
alfred = CodeAgent(
    tools=[search_tool, hub_stats_tool, guest_info_tool, weather_info_tool], 
    model=model,
    add_base_tools=True,
    max_steps=10
)

# Example query Alfred might receive during the gala
response = alfred.run("My gala guest, Marie Curie, is looking to make aquaintances with Dr. Nikola Tesla. What would be some good conversation starters for them? Also, what's the weather like in Paris today? I want to know if it would be best to host the event outdoors or indoors.")

print("🎩 Alfred's Response:")
print(response)