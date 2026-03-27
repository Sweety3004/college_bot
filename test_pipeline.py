from transformers import pipeline

models = ["google/flan-t5-small"]

print("Testing pipeline initialization...")
try:
    # Try letting it infer the task
    pipe = pipeline(model="google/flan-t5-small")
    print(f"Inferred task: {pipe.task}")
except Exception as e:
    print(f"Error inferring task: {e}")

try:
    # Try text-generation
    pipe = pipeline("text-generation", model="google/flan-t5-small")
    print("Successful with text-generation")
except Exception as e:
    print(f"Error with text-generation: {e}")

try:
    # Try to see all registered tasks programmatically
    from transformers.pipelines import PIPELINE_REGISTRY
    print("Registered tasks in registry:")
    print(list(PIPELINE_REGISTRY.supported_tasks.keys()))
except Exception as e:
    print(f"Error reading registry: {e}")
