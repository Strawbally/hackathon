# AGENTS.md — AI 코딩 도구 공통 규칙

이 파일은 Claude Code, Copilot, Cursor, Codex 등 모든 AI 도구가 읽는 프로젝트 규칙입니다.
팀원 누구의 AI든 같은 방식으로 코드를 작성하도록 여기에 규칙을 모읍니다.

## 프로젝트
- 해커톤 팀 프로젝트 (4인). 주제: **날씨 예보로 전기차 낮 충전 할인일을 고르는 AI**
- 언어: Python 3.12, 패키지 관리: **uv** (pip 대신 사용)

## 구조
```
data/       # 원본·수집 데이터 (data/README.md). 하위 폴더는 담당자 소유
docs/       # 명세서 (docs/data-collection-spec.md: 데이터 수집 역할 분담)
ev-pilot/   # 독립 재분석 (전날 GFS 예보 + MLP, 2026 봄 17일). @wooo-siiik 소유
scripts/    # 수집·분석 스크립트
results/    # 분석 결과
src/        # 애플리케이션 코드
tests/      # 테스트
```

## 충돌 방지 (중요)
- 데이터 수집 작업은 `docs/data-collection-spec.md`의 "담당과 소유 파일" 표에서 자기 역할의 파일·폴더만 만들고 고친다.
- 공용 파일(`pyproject.toml`, `uv.lock`, `.env.example`, `.gitignore`, `README.md`, `AGENTS.md`, `data/README.md`, `docs/`)과 다른 사람의 파일은 사용자가 직접 요청하지 않으면 고치지 않는다.
- `git add .` 대신 바꾼 파일만 add한다.

## 명령어
- 의존성 설치: `uv sync`
- 패키지 추가: `uv add <패키지>` (개발용: `uv add --dev <패키지>`) — `uv.lock`이 바뀌므로 팀에 먼저 알린다
- 실행: `uv run python <파일>`
- 린트/포맷: `uv run ruff check --fix <바꾼 파일>` / `uv run ruff format <바꾼 파일>` (`.` 전체에 돌리면 남의 파일까지 바뀜)
- 테스트: `uv run pytest`

## 코드 규칙
- 포맷과 린트는 Ruff 설정(pyproject.toml)을 따른다. 커밋 전 pre-commit이 자동 실행된다.
- 함수에는 타입 힌트를 붙인다.
- 비밀 값(API 키 등)은 코드에 쓰지 말고 `.env`에서 읽는다. 새 환경변수는 `.env.example`에도 추가한다.
- `pip install`이나 `requirements.txt` 수정 대신 `uv add`를 사용한다 (pyproject.toml과 uv.lock이 함께 갱신됨).

## Git 규칙
- `main`에 직접 커밋/push 금지. `main`에서 브랜치를 만들어 PR로 병합한다.
- 브랜치 이름: `feat/…`, `fix/…`, `refactor/…`, `docs/…`, `chore/…`
- 커밋 메시지: `타입: 한국어 설명` (예: `feat: 로그인 API 추가`)
- PR은 작게, 하나의 목적만. PR 본문은 `.github/pull_request_template.md`를 채운다.
- 작업 시작 전 `git pull`로 최신 main을 받는다.

## 작업 관리 (이슈 + 칸반)
- 칸반 보드: https://github.com/users/Strawbally/projects/1 (프로젝트 번호 1, 소유자 Strawbally)
  - 상태 칸: `Todo` → `In Progress` → `Done`
- 할 일은 GitHub 이슈로 만든다. 템플릿: `.github/ISSUE_TEMPLATE/feature.md`(라벨 `feature`), `bug.md`(라벨 `bug`)
  - 예: `gh issue create -R Strawbally/hackathon --title "로그인 API" --label feature --assignee @me`
- 작업 시작 시: 이슈에 본인을 assign하고, 보드에서 해당 카드를 `In Progress`로 옮긴다.
  - 보드에 없으면 추가: `gh project item-add 1 --owner Strawbally --url <이슈 URL>`
- 브랜치 이름에 이슈 번호를 넣는다: `feat/12-login-api`
- PR 본문에 `closes #이슈번호`를 적는다 → 병합 시 이슈가 닫히고 카드가 `Done`으로 이동한다.
- 병합: 승인 없이 PR 작성자가 바로 병합할 수 있다 (`main` 직접 push만 금지). 병합 방식은 **Squash and merge** (`gh pr merge <번호> --squash`).
- 보드 조작(gh project)에는 토큰에 `project` 권한이 필요하다. 없으면 사용자에게 `gh auth refresh -h github.com -s project,read:project` 실행을 요청한다.
