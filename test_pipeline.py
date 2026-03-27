try:
    from transformers.pipelines import PIPELINE_REGISTRY
    print("Registered tasks in registry:")
    tasks = list(PIPELINE_REGISTRY.supported_tasks.keys())
    for t in sorted(tasks):
        print(f" - {t}")
except Exception as e:
    print(f"Error reading registry: {e}")
