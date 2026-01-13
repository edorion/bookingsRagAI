from langsmith import Client, wrappers
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT
from openai import OpenAI

#### Create test dataset
client = Client()

dataset = client.create_dataset(
    dataset_name="koomerang-sdk-demo2", description="A sample dataset in LangSmith."
)
examples = [
    {
        "inputs": {"question": "when will the best snow be at Mt Buller this year?"},
        "outputs": {"answer": "The best snow conditions at Mt Buller typically occur during the peak of the winter season, which is usually from late July to early September. However, the exact timing can vary each year based on weather patterns and snowfall. For the most accurate and up-to-date information, it's best to check the local weather forecasts and snow reports closer to your planned visit."},
    },
    {
        "inputs": {"question": "how many nights can I book in stage 2?"},
        "outputs": {"answer": "In Stage Two, members can book as many nights as they wish, subject only to bed availability."},
    },
    {
        "inputs": {"question": "must a  priority booking be for 7 nights?"},
        "outputs": {"answer": "No, a priority booking does not have to be for 7 nights. A member can request multiple bookings in Stage One, but each booking cannot exceed seven consecutive nights. If a longer stay is desired, a separate booking request must be made for the additional nights."},
    },
]
client.create_examples(dataset_id=dataset.id, examples=examples)

#### Define what is being evaluated
# Wrap the OpenAI client for LangSmith tracing
openai_client = wrappers.wrap_openai(OpenAI())


# Define the application logic to evaluate.
# Dataset inputs are automatically sent to this target function.
def target(inputs: dict) -> dict:
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer the following question accurately"},
            {"role": "user", "content": inputs["question"]},
        ],
    )
    return {"answer": response.choices[0].message.content}

#### Define an LLM-as-a-judge evaluator to evaluate correctness of the output
def correctness_evaluator(inputs: dict, outputs: dict, reference_outputs: dict):
    evaluator = create_llm_as_judge(
        prompt=CORRECTNESS_PROMPT,
        model="openai:o3-mini",
        feedback_key="correctness",
    )
    eval_result = evaluator(
        inputs=inputs, outputs=outputs, reference_outputs=reference_outputs
    )
    return eval_result

#### Run experiment
experiment_results = client.evaluate(
    target,
    data="koomerang-sdk-demo2",
    evaluators=[correctness_evaluator],
    experiment_prefix="koomerang-sdk-demo2",
    max_concurrency=2,
)
