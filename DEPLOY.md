# Deploying the app

The app downloads the trained model (about 450 MB) from the GitHub release on first use.
It needs about 2 GB of RAM while running. Do not enter private messages on a public deployment.

## Option A: Streamlit Community Cloud (try first)
1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app**, choose repository `krishitha11/Phishing`, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.11**.
4. Click **Deploy**. The first build takes several minutes.
5. If it stops with "resource limits", use Option B.

## Option B: Hugging Face Spaces (more memory)
1. Make a free account at huggingface.co, then **New Space**. Choose SDK **Docker**, hardware **CPU basic**.
2. Upload these files to the Space: `app.py`, `requirements.txt`, and from the `hf_space` folder `Dockerfile` and `README.md`.
3. The Space builds automatically. When it shows "Running", open the app.
Check Hugging Face's current plan terms for Docker Spaces when you sign up.
