"""GitHub REST API client for fetching public issue details and repository file trees."""

import re
from urllib.parse import urlparse

import httpx

from backend.config import Settings, get_settings
from backend.schemas import GitHubComment, GitHubIssueContext, GitHubIssueRef


class GitHubClientError(Exception):
    """User-friendly error raised when GitHub URL parsing or API calls fail."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


_OWNER_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_github_issue_url(url: str) -> GitHubIssueRef:
    """Validate and parse a public GitHub issue URL.

    Rejects non-GitHub URLs, malformed paths, and pull request URLs.
    """
    cleaned = url.strip()
    if not cleaned:
        raise GitHubClientError("Please enter a GitHub issue URL.", status_code=400)

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise GitHubClientError(
            "Invalid URL. Please provide a full GitHub issue URL starting with https://github.com/...",
            status_code=400,
        )

    host = parsed.netloc.lower()
    if host not in {"github.com", "www.github.com"}:
        raise GitHubClientError(
            "Only public github.com issue URLs are supported.",
            status_code=400,
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 3 and parts[2] in {"pull", "pulls"}:
        raise GitHubClientError(
            "Pull request URLs are not supported. Please paste a GitHub issue URL (containing /issues/<number>).",
            status_code=400,
        )

    if len(parts) != 4 or parts[2] != "issues":
        raise GitHubClientError(
            "Invalid GitHub issue URL format. Expected: https://github.com/<owner>/<repo>/issues/<number>",
            status_code=400,
        )

    owner, repo, _, issue_num_str = parts
    if not _OWNER_REPO_PATTERN.match(owner) or not _OWNER_REPO_PATTERN.match(repo):
        raise GitHubClientError(
            "Invalid repository owner or name in the GitHub URL.",
            status_code=400,
        )

    if not issue_num_str.isdigit() or int(issue_num_str) <= 0:
        raise GitHubClientError(
            "Invalid issue number in the GitHub URL.",
            status_code=400,
        )

    issue_number = int(issue_num_str)
    canonical_url = f"https://github.com/{owner}/{repo}/issues/{issue_number}"
    return GitHubIssueRef(
        owner=owner,
        repo=repo,
        issue_number=issue_number,
        html_url=canonical_url,
    )


def _truncate_text(text: str | None, max_chars: int) -> str:
    """Truncate text cleanly to keep local LLM context lightweight."""
    if not text:
        return ""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max_chars - 15].rstrip() + "\n...[truncated]"


class GitHubClient:
    """Async client for GitHub REST API v3."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_client = http_client

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "OpenSource-Copilot-MVP",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.settings.github_token:
            headers["Authorization"] = f"Bearer {self.settings.github_token}"
        return headers

    def _handle_error_response(self, response: httpx.Response, context: str) -> GitHubClientError:
        status = response.status_code
        remaining = response.headers.get("X-RateLimit-Remaining")
        if status == 404:
            return GitHubClientError(
                f"{context} was not found. Check that the repository and issue exist and are public.",
                status_code=404,
            )
        if status == 403 and remaining == "0":
            return GitHubClientError(
                "GitHub API rate limit reached. Wait a bit or set an optional GITHUB_TOKEN in your .env file.",
                status_code=429,
            )
        if status == 429:
            return GitHubClientError(
                "GitHub API rate limit reached. Please wait a few minutes and try again.",
                status_code=429,
            )
        if status in {401, 403}:
            return GitHubClientError(
                f"Access to {context} was denied by GitHub (the repository may be private or token invalid).",
                status_code=403,
            )
        return GitHubClientError(
            f"GitHub API returned an unexpected error (HTTP {status}) while fetching {context}.",
            status_code=502,
        )

    async def _get_json(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: dict[str, str | int] | None = None,
    ) -> httpx.Response:
        url = f"{self.settings.github_api_base_url}{path}"
        try:
            return await client.get(url, headers=self._build_headers(), params=params)
        except httpx.TimeoutException as exc:
            raise GitHubClientError(
                "Request to GitHub timed out. Check your internet connection and try again.",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise GitHubClientError(
                "Could not connect to GitHub API. Check your internet connection.",
                status_code=502,
            ) from exc

    async def fetch_issue_context(self, issue_url: str) -> GitHubIssueContext:
        """Fetch issue details, comments, repository metadata, and file tree."""
        ref = parse_github_issue_url(issue_url)
        warnings: list[str] = []

        if self._external_client is not None:
            return await self._fetch_with_client(self._external_client, ref, warnings)

        async with httpx.AsyncClient(timeout=self.settings.github_timeout_seconds) as client:
            return await self._fetch_with_client(client, ref, warnings)

    async def _fetch_with_client(
        self,
        client: httpx.AsyncClient,
        ref: GitHubIssueRef,
        warnings: list[str],
    ) -> GitHubIssueContext:
        # 1. Fetch core issue data (required)
        issue_resp = await self._get_json(
            client,
            f"/repos/{ref.owner}/{ref.repo}/issues/{ref.issue_number}",
        )
        if issue_resp.status_code != 200:
            raise self._handle_error_response(
                issue_resp,
                f"issue {ref.owner}/{ref.repo}#{ref.issue_number}",
            )

        issue_data = issue_resp.json()
        if "pull_request" in issue_data:
            raise GitHubClientError(
                "This URL points to a pull request, not an issue. Please provide a GitHub issue URL.",
                status_code=400,
            )

        labels = [
            str(label.get("name", "")).strip()
            for label in issue_data.get("labels", [])
            if isinstance(label, dict) and label.get("name")
        ]

        # 2. Fetch repository metadata (optional, used for default branch)
        default_branch: str | None = None
        repo_full_name = f"{ref.owner}/{ref.repo}"
        try:
            repo_resp = await self._get_json(client, f"/repos/{ref.owner}/{ref.repo}")
            if repo_resp.status_code == 200:
                repo_data = repo_resp.json()
                default_branch = repo_data.get("default_branch")
                repo_full_name = repo_data.get("full_name", repo_full_name)
            else:
                warnings.append("Could not retrieve repository metadata; default branch may be unavailable.")
        except GitHubClientError:
            warnings.append("Could not retrieve repository metadata; continuing with issue details.")

        # 3. Fetch issue comments (optional, graceful degradation)
        comments: list[GitHubComment] = []
        if issue_data.get("comments", 0) > 0:
            try:
                comments_resp = await self._get_json(
                    client,
                    f"/repos/{ref.owner}/{ref.repo}/issues/{ref.issue_number}/comments",
                    params={"per_page": self.settings.max_comments},
                )
                if comments_resp.status_code == 200:
                    for item in comments_resp.json()[: self.settings.max_comments]:
                        user = item.get("user") or {}
                        comments.append(
                            GitHubComment(
                                author=str(user.get("login", "unknown")),
                                body=_truncate_text(item.get("body"), self.settings.max_comment_chars),
                                created_at=item.get("created_at"),
                            )
                        )
                else:
                    warnings.append("Issue comments could not be retrieved from GitHub.")
            except GitHubClientError:
                warnings.append("Issue comments could not be retrieved due to a network or API error.")

        # 4. Fetch repository file tree (optional, graceful degradation)
        file_paths: list[str] = []
        tree_truncated = False
        branch_to_fetch = default_branch or "main"
        try:
            tree_resp = await self._get_json(
                client,
                f"/repos/{ref.owner}/{ref.repo}/git/trees/{branch_to_fetch}",
                params={"recursive": "1"},
            )
            if tree_resp.status_code == 200:
                tree_data = tree_resp.json()
                tree_truncated = bool(tree_data.get("truncated", False))
                all_blobs = [
                    str(entry["path"])
                    for entry in tree_data.get("tree", [])
                    if isinstance(entry, dict)
                    and entry.get("type") == "blob"
                    and entry.get("path")
                ]
                if len(all_blobs) > self.settings.max_tree_paths:
                    file_paths = all_blobs[: self.settings.max_tree_paths]
                    tree_truncated = True
                    warnings.append(
                        f"Repository has {len(all_blobs)} files; showing the first {self.settings.max_tree_paths} paths for lightweight analysis."
                    )
                else:
                    file_paths = all_blobs
                if tree_truncated and len(all_blobs) <= self.settings.max_tree_paths:
                    warnings.append("Repository file tree was truncated by GitHub because it is very large.")
            else:
                warnings.append("Repository file tree could not be retrieved; file suggestions may be limited.")
        except GitHubClientError:
            warnings.append("Repository file tree could not be retrieved; file suggestions may be limited.")

        return GitHubIssueContext(
            owner=ref.owner,
            repo=ref.repo,
            repo_full_name=repo_full_name,
            issue_number=ref.issue_number,
            title=str(issue_data.get("title", "Untitled issue")),
            body=_truncate_text(issue_data.get("body"), self.settings.max_issue_body_chars),
            state=str(issue_data.get("state", "unknown")),
            labels=labels,
            html_url=str(issue_data.get("html_url", ref.html_url)),
            default_branch=default_branch,
            comments=comments,
            file_paths=file_paths,
            tree_truncated=tree_truncated,
            warnings=warnings,
        )
