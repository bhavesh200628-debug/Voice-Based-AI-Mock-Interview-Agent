import os
from huggingface_hub import HfApi

def deploy():
    token = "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"
    api = HfApi(token=token)
    
    user = api.whoami()["name"]
    repo_id = f"{user}/Voice-AI-Interview-Agent"
    
    print(f"Creating Hugging Face Space: {repo_id}")
    try:
        api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="gradio")
        print("Space created successfully!")
    except Exception as e:
        print(f"Note: {e}")
        
    print("Uploading project files...")
    api.upload_folder(
        folder_path=".",
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=[".git*", "venv*", ".env", "__pycache__*", "deploy.py"]
    )
    
    print(f"\n✅ Successfully deployed to: https://huggingface.co/spaces/{repo_id}")
    print("⚠️  IMPORTANT: You must go to the Space Settings and add your GROQ_API_KEY as a Secret!")

if __name__ == "__main__":
    deploy()
