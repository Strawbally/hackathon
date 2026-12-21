# AGENTS.md — AI 코딩 도구 공통 규칙

이 파일은 Claude Code, Copilot, Cursor, Codex 등 모든 AI 도구가 읽는 프로젝트 규칙입니다.
팀원 누구의 AI든 같은 방식으로 코드를 작성하도록 여기에 규칙을 모읍니다.

## 프로젝트
- 해커톤 팀 프로젝트 (4인). 주제/구조가 정해지면 아래 "구조" 섹션을 갱신할 것.
- 언어: Python 3.12, 패키지 관리: **uv** (pip 대신 사용)

## 구조
```
src/        # 애플리케이션 코드 (정해지면 갱신)
tests/      # 테스트
```

## 명령어
- 의존성 설치: `uv sync`
- 패키지 추가: `uv add <패키지>` (개발용: `uv add --dev <패키지>`)
- 실행: `uv run python <파일>`
- 린트/포맷: `uv run ruff check --fix .` / `uv run ruff format .`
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
