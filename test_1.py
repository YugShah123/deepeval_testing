import os
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from litellm import completion

load_dotenv()

class OpenRouterModel(DeepEvalBaseLLM):
    def __init__(self, model):
        self.model = model

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = completion(
            model=f"openrouter/{self.model}",
            messages=[{"role": "user", "content": prompt}],
            api_key=os.getenv("OPENROUTER_API_KEY")
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model


custom_model = OpenRouterModel("google/gemma-4-31b-it:free")

metric = GEval(
    name="Correctness",
    criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    threshold=0.5,
    model=custom_model
)

test_case = LLMTestCase(
    input="I have a persistent cough and fever. Should I be worried?",
    actual_output="A persistent cough and fever could be a viral infection or something more serious. See a doctor if symptoms worsen or don't improve in a few days.",
    expected_output="A persistent cough and fever could indicate a range of illnesses. You should seek medical attention if your symptoms worsen or persist for more than a few days."
)

metric.measure(test_case)
print(f"Score: {metric.score}")
print(f"Reason: {metric.reason}")
print(f"Passed: {metric.score >= metric.threshold}")