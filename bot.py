
import asyncio
import os
import typer

from pipecat.frames.frames import EndFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.aggregators.llm_response import LLMUserResponseAggregator
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.audio.vad.silero import SileroVADAnalyzer, VADParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.interruptions.min_words_interruption_strategy import MinWordsInterruptionStrategy

from pipecat_flows.manager import FlowManager
from pipecat_flows.types import FlowsFunctionSchema

# --- 1. DEFINE DYNAMIC FLOW FUNCTIONS AND CALLBACKS ---

nodes = {
    "start_node": {
        "task_messages": [
            {"role": "system", "content": "You are a helpful assistant. Your goal is to have a friendly conversation."},
            {"role": "user", "content": "Hi there!"}
        ],
    },
    "end_conversation_node": {
        "task_messages": [
            {"role": "system", "content": "The conversation is ending. Say goodbye to the user."}
        ]
    }
}

# --- MAIN APPLICATION LOGIC ---
async def main(room_url: str, token: str):
    # --- 2. CONFIGURE THE TRANSPORT WITH SMART ENDPOINTING ---
    transport = DailyTransport(
        room_url,
        token,
        "AdvancedBot",
        params=DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3()
        )
    )

    # --- 3. CONFIGURE THE CORE AI SERVICES ---
    stt = DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        model="nova-2"
    )
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4.1-2025-04-14"
    )
    tts = ElevenLabsTTSService(
        api_key=os.getenv("ELEVEN_API_KEY"),
        voice_id="J5iaaqzR5zn6HFG4jV3b", # Rachel
        model="eleven_turbo_v2"
    )

    # --- 4. INITIALIZE THE PIPELINE AND TASK ---
    user_response_aggregator = LLMUserResponseAggregator()
    pipeline = Pipeline([
        transport.input(),
        stt,
        user_response_aggregator,
        llm,
        tts,
        transport.output()
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            interruption_strategies=[MinWordsInterruptionStrategy(min_words=3)]
        )
    )

    # --- 5. INITIALIZE AND RUN THE FLOW MANAGER ---
    flow_manager = FlowManager(
        task=task,
        llm=llm,
        context_aggregator=user_response_aggregator,
        transport=transport,
    )

    await flow_manager.initialize(initial_node=nodes["start_node"])

    # --- 6. RUN THE PIPELINE ---
    runner = PipelineRunner()
    await runner.run(task)

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    # Check for required environment variables
    if not os.getenv("DAILY_API_KEY") or not os.getenv("DAILY_ROOM_URL"):
        # Fallback to command-line arguments if environment variables are not set
        app = typer.Typer()
        @app.command()
        def run_bot(room_url: str = typer.Option(..., help="URL of the Daily room"), token: str = typer.Option(..., help="Daily meeting token")):
            asyncio.run(main(room_url, token))
        app()
    else:
        # For development, we use the Pipecat Daily REST helper to create a meeting token
        async def create_token_and_run():
            import aiohttp
            from pipecat.transports.daily.utils import DailyRESTHelper
            
            async with aiohttp.ClientSession() as session:
                daily_helper = DailyRESTHelper(
                    daily_api_key=os.getenv("DAILY_API_KEY"),
                    aiohttp_session=session
                )
                
                # Create a meeting token that expires in 1 hour
                meeting_token = await daily_helper.get_token(
                    room_url=os.getenv("DAILY_ROOM_URL"),
                    expiry_time=3600,  # 1 hour
                    owner=True
                )
                
                await main(os.getenv("DAILY_ROOM_URL"), meeting_token)
        
        asyncio.run(create_token_and_run())
