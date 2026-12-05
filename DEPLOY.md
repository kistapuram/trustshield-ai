# Deploying TrustShield AI

## 1. Get a Gemini API key (optional, enables chat and screenshot scanning)
Create one at https://aistudio.google.com/apikey. Put it in `.env` locally, or in the host's
environment settings. Never put it in code or commit it.

## 2. Put the project on GitHub
Run these inside this folder (`Project_Code`):

    git init
    git add .
    git status          # check that no .env, data/*.csv or instance/ files are listed
    git commit -m "TrustShield AI"
    git branch -M main
    git remote add origin https://github.com/<your-username>/trustshield-ai.git
    git push -u origin main

## 3. Deploy on Render
1. Sign in at https://render.com with GitHub.
2. New > Blueprint > choose the repository. `render.yaml` configures the service.
3. Enter `GEMINI_API_KEY`, `ADMIN_EMAIL` and `ADMIN_PASSWORD` (10+ characters) when asked.
   Leave `DATABASE_URL` empty to start.
4. After the build, open the URL Render shows. `/healthz` should report both models as true.

### Things to know about free hosting
- The service sleeps when idle, so the first visit can take about a minute.
- Without `DATABASE_URL`, SQLite lives on temporary disk: accounts and history reset on redeploy or
  restart. For persistence create a free Postgres database (Neon, Supabase or Render) and set the URL.
- Free memory is limited, so the app runs one worker. Check the current plan limits on the host.

## Other hosts
`Dockerfile` listens on port 7860 and works on any container host. `Procfile` covers buildpack hosts.
Set `APP_ENV=production` and `TRUSTSHIELD_SECRET_KEY` everywhere. `APP_ENV=production` requires HTTPS
for sign-in to work, because cookies are marked secure.

## After deploying
- Moderation: sign in with your admin account and open `/admin`.
