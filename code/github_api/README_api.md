# GitHub API pull (ORM paper, work plan 3.0a)

`pull_repo.py` saves complete issue and PR histories for one repository: targets, conversation comments, review comments and reviews. It runs on the laptop with no cluster.

You set the token. It is never written to disk. A classic or fine-grained personal access token with public-repository read access is enough.

## Run (PowerShell, from this folder)

Set the token for this terminal session only (type it yourself):

```
$env:GITHUB_TOKEN = Read-Host -AsSecureString "token" | ConvertFrom-SecureString -AsPlainText
```

On Windows PowerShell 5.1 use this instead (the token is visible while you type):

```
$env:GITHUB_TOKEN = Read-Host "token"
```

Pull each repository (one at a time; each run resumes if interrupted):

```
python pull_repo.py pytorch/pytorch ..\..\outputs\github_api --start 2023-09-01 --end 2024-06-30
```

```
python pull_repo.py home-assistant/core ..\..\outputs\github_api --start 2023-09-01 --end 2024-06-30
```

```
python pull_repo.py scikit-learn/scikit-learn ..\..\outputs\github_api --start 2023-09-01 --end 2024-06-30
```

```
python pull_repo.py rust-lang/rust ..\..\outputs\github_api --start 2023-09-01 --end 2024-06-30
```

## Expected cost
At 5,000 requests per hour, a large repository takes about 2–5 hours. Most of that is one request per PR for reviews. The script sleeps through rate-limit resets on its own. Keep the laptop awake.

## Output
`outputs/github_api/<owner>__<repo>/`:
- `targets.csv`
- `comments.csv`
- `review_comments.csv`
- `reviews.csv`
- `checkpoint.json`

Rows can repeat after an interrupted run. The choice-data builder removes duplicates by id.
