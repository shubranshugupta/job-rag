import os
import requests

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

TOKEN = os.environ.get("GITHUB_TOKEN")
API = "https://api.github.com"

def _get_all_repos(username):
    repos = []
    page = 1
    headers = {"Accept": "application/vnd.github+json"}
    
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"

    while True:
        url = f"{API}/users/{username}/repos"
        params = {"type": "owner", "sort": "pushed", "per_page": 100, "page": page}
        response = requests.get(url, headers=headers, params=params, timeout=30)
        
        if response.status_code != 200:
            if response.headers.get("X-RateLimit-Remaining") == "0":
                raise SystemExit("Rate limit hit. Set GITHUB_TOKEN and try again.")
            raise SystemExit(f"GitHub API error {response.status_code}: {response.text[:200]}")
    
        data = response.json()
        if not data:
            break
            
        repos.extend(data)
        page += 1

    repos = [r for r in repos if r["name"].lower()!=username.lower()]
    return repos

def _get_repo_readme(username, repo_name):
    headers = {"Accept": "application/vnd.github.v3.raw"}
    
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"

    url = f"{API}/repos/{username}/{repo_name}/readme"
    response = requests.get(url, headers=headers, timeout=30)
    
    if response.status_code == 200:
        return response.text
    elif response.status_code == 404:
        return None
    else:
        raise SystemExit(f"GitHub API error {response.status_code}: {response.text[:200]}")

    return response.text

def _get_repo_languages(owner, repo_name):
    headers = {"Accept": "application/vnd.github+json"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"

    url = f"{API}/repos/{owner}/{repo_name}/languages"
    response = requests.get(url, headers=headers, timeout=30)
    if response.status_code != 200:
        raise SystemExit(f"GitHub API error {response.status_code}: {response.text[:200]}")

    langs = response.json()
    total = sum(langs.values())
    if total == 0:
        return ""
    parts = sorted(langs.items(), key=lambda kv: kv[1], reverse=True)
    return ", ".join(f"{n} {round(100 * s / total)}%" for n, s in parts if 100 * s / total >= 1)

def _clean_readme(text, max_words=1500):
    if not text:
        return ""
    kept, count = [], 0
    for line in text.splitlines():
        if line.strip().startswith(("[![", "![", "<img", "<p align")) or "shields.io" in line:
            continue
        kept.append(line)
        count += len(line.split())
        if count >= max_words:
            break
    return "\n".join(kept).strip()

def _format_project(repo):
    owner, name = repo["owner"]["login"], repo["name"]
    tech = _get_repo_languages(owner, name)
    readme = _clean_readme(_get_repo_readme(owner, name))
    return "\n".join([
        f"=== PROJECT: {name} ===",
        f"URL: {repo['html_url']}",
        f"Description: {repo['description'] or ''}",
        f"Tech: {tech}",
        f"Topics: {', '.join(repo.get('topics', []))}",
        f"Created: {repo['created_at'][:10]}",
        f"Last pushed: {(repo['pushed_at'] or '')[:10]}",
        f"Stars: {repo['stargazers_count']}",
        "README:",
        readme,
        "=== END PROJECT ===",
    ])

def scrape_github(username, include_forks=False, out_path="data/github/github_projects.txt"):
    all_repos = _get_all_repos(username)
    repos = all_repos if include_forks else [r for r in all_repos if not r["fork"]]
    repos.sort(key=lambda r: r["pushed_at"] or "", reverse=True)

    blocks = []
    for i, repo in enumerate(repos, 1):
        print(f"[{i}/{len(repos)}] {repo['name']}")
        blocks.append(_format_project(repo))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    tmp.replace(out)

    print(f"Wrote {len(repos)} projects ({len(all_repos) - len(repos)} forks skipped) to {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("username")
    parser.add_argument("--include-forks", action="store_true")
    parser.add_argument("--out", default="data/github/github_projects.txt")
    args = parser.parse_args()

    scrape_github(args.username, args.include_forks, args.out)