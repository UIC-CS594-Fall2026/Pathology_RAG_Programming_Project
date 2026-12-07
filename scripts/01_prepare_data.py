"""Step 1: download PathVQA, group rows by unique image, build train descriptions, save test QA JSON."""
import json

from pathrag.data import prepare

if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
