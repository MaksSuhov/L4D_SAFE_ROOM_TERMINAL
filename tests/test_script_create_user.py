"""Тесты CLI заведения учётных записей: пароль, создание и обновление."""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import pytest

from app.config import get_settings
from app.exceptions import ApplicationError
from app.taxonomy import UserRole
from scripts import create_user
from tests.fakes import (
    FakePasswordHasher,
    FixedClock,
    InMemoryRefreshSessionRepository,
    InMemoryUserRepository,
    build_user,
)

PASSWORD = "correct-horse-battery"


class FakeVectorStore:
    """Хранилище-двойник: создание коллекций и закрытие без сети."""

    instances: list[FakeVectorStore] = []

    def __init__(self, settings: object) -> None:
        self.settings = settings
        self.closed = False
        self.ensured = False
        FakeVectorStore.instances.append(self)

    async def ensure_collections(self) -> None:
        """Пометить коллекции готовыми."""
        self.ensured = True

    async def close(self) -> None:
        """Пометить хранилище закрытым."""
        self.closed = True


class Stack:
    """Собранные двойники, которые тест проверит после вызова."""

    def __init__(self) -> None:
        self.users = InMemoryUserRepository()
        self.sessions = InMemoryRefreshSessionRepository()
        self.hasher = FakePasswordHasher()


@pytest.fixture(autouse=True)
def _reset_stores() -> None:
    """Очистить журнал хранилищ перед каждым тестом."""
    FakeVectorStore.instances.clear()


@pytest.fixture
def stack(monkeypatch: pytest.MonkeyPatch) -> Stack:
    """Подменить инфраструктуру скрипта двойниками в памяти."""
    doubles = Stack()
    monkeypatch.setattr(create_user, "VectorStore", FakeVectorStore)
    monkeypatch.setattr(create_user, "build_user_repository", lambda store: doubles.users)
    monkeypatch.setattr(
        create_user, "build_refresh_session_repository", lambda store: doubles.sessions
    )
    monkeypatch.setattr(create_user, "build_password_hasher", lambda: doubles.hasher)
    monkeypatch.setattr(
        create_user,
        "build_access_token_issuer",
        lambda settings, clock: SimpleNamespace(issue=lambda user: "access"),
    )
    monkeypatch.setattr(
        create_user, "build_refresh_token_factory", lambda: SimpleNamespace(create=lambda: "r")
    )
    monkeypatch.setattr(create_user, "SystemClock", lambda: FixedClock())
    return doubles


class TestParseArgs:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["create_user", "--email", "operator@l4d.dev"])

        arguments = create_user.parse_args()

        assert arguments.email == "operator@l4d.dev"
        assert arguments.role == UserRole.ADMIN.value
        assert arguments.password is None
        assert arguments.force is False

    def test_reads_the_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "create_user",
                "--email",
                "ellis@l4d.dev",
                "--role",
                "member",
                "--name",
                "Эллис",
                "--password",
                PASSWORD,
                "--force",
            ],
        )

        arguments = create_user.parse_args()

        assert arguments.role == UserRole.MEMBER.value
        assert arguments.name == "Эллис"
        assert arguments.force is True


class TestRequestPassword:
    def test_an_explicit_password_is_taken_as_is(self) -> None:
        assert create_user.request_password(PASSWORD) == PASSWORD

    def test_without_a_terminal_it_asks_for_the_argument(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))

        with pytest.raises(ApplicationError, match="--password"):
            create_user.request_password(None)

    def test_a_matching_confirmation_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answers = iter([PASSWORD, PASSWORD])
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr(create_user.getpass, "getpass", lambda prompt: next(answers))

        assert create_user.request_password(None) == PASSWORD

    def test_a_mismatched_confirmation_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answers = iter([PASSWORD, "something-else"])
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr(create_user.getpass, "getpass", lambda prompt: next(answers))

        with pytest.raises(ApplicationError, match="не совпали"):
            create_user.request_password(None)


class TestCreateAccount:
    async def test_a_new_account_is_provisioned(self, stack: Stack) -> None:
        report = await create_user.create_account(
            get_settings(),
            email="Operator@L4D.dev",
            password=PASSWORD,
            role=UserRole.ADMIN,
            display_name="Оператор",
            force=False,
        )

        user = await stack.users.get_by_email("operator@l4d.dev")
        assert user is not None
        assert user.role is UserRole.ADMIN
        assert user.password_hash == f"fake${PASSWORD}"
        assert "operator@l4d.dev" in report
        assert "admin" in report
        assert FakeVectorStore.instances[0].ensured is True
        assert FakeVectorStore.instances[0].closed is True
        assert stack.sessions.sessions == []

    async def test_an_occupied_address_needs_force(self, stack: Stack) -> None:
        await stack.users.create(build_user(email="operator@l4d.dev"))

        with pytest.raises(ApplicationError, match="--force"):
            await create_user.create_account(
                get_settings(),
                email="operator@l4d.dev",
                password=PASSWORD,
                role=UserRole.ADMIN,
                display_name=None,
                force=False,
            )

        assert FakeVectorStore.instances[0].closed is True

    async def test_force_replaces_the_password_and_the_role(self, stack: Stack) -> None:
        await stack.users.create(
            build_user(
                email="operator@l4d.dev",
                password_hash="fake$old-password",
                role=UserRole.MEMBER,
                display_name="Старое имя",
            )
        )

        report = await create_user.create_account(
            get_settings(),
            email="operator@l4d.dev",
            password=PASSWORD,
            role=UserRole.ADMIN,
            display_name="  Новое имя  ",
            force=True,
        )

        user = await stack.users.get_by_email("operator@l4d.dev")
        assert user is not None
        assert user.password_hash == f"fake${PASSWORD}"
        assert user.role is UserRole.ADMIN
        assert user.display_name == "Новое имя"
        assert "обновлена" in report

    async def test_force_without_a_name_keeps_the_old_one(self, stack: Stack) -> None:
        await stack.users.create(
            build_user(email="operator@l4d.dev", display_name="Старое имя")
        )

        await create_user.create_account(
            get_settings(),
            email="operator@l4d.dev",
            password=PASSWORD,
            role=UserRole.MEMBER,
            display_name=None,
            force=True,
        )

        user = await stack.users.get_by_email("operator@l4d.dev")
        assert user is not None
        assert user.display_name == "Старое имя"


class TestResetAccount:
    async def test_it_updates_the_hash_the_role_and_the_name(self, stack: Stack) -> None:
        user = build_user(email="operator@l4d.dev", role=UserRole.MEMBER)

        await create_user.reset_account(
            user,
            users=stack.users,
            hasher=stack.hasher,
            password=PASSWORD,
            role=UserRole.ADMIN,
            display_name="  Оператор  ",
        )

        assert user.password_hash == f"fake${PASSWORD}"
        assert user.role is UserRole.ADMIN
        assert user.display_name == "Оператор"
        assert await stack.users.get_by_email("operator@l4d.dev") is user


class TestMain:
    def test_a_short_address_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(create_user, "parse_args", lambda: build_arguments(email=" a "))

        with pytest.raises(SystemExit, match="слишком короткий"):
            create_user.main()

    def test_a_missing_signing_secret_stops_the_script(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = get_settings().model_copy(update={"auth_jwt_secret": ""})
        monkeypatch.setattr(create_user, "parse_args", build_arguments_callable)
        monkeypatch.setattr(create_user, "get_settings", lambda: settings)

        with pytest.raises(SystemExit, match="AUTH_JWT_SECRET"):
            create_user.main()

    def test_a_provisioned_account_is_reported(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        async def fake_create(settings: object, **kwargs: object) -> str:
            return "Учётная запись operator@l4d.dev заведена: роль admin."

        monkeypatch.setattr(create_user, "parse_args", build_arguments_callable)
        monkeypatch.setattr(create_user, "request_password", lambda explicit: PASSWORD)
        monkeypatch.setattr(create_user, "create_account", fake_create)

        create_user.main()

        assert "заведена" in capsys.readouterr().out

    def test_an_application_error_becomes_a_system_exit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def failing(settings: object, **kwargs: object) -> str:
            raise ApplicationError("Адрес уже занят.")

        monkeypatch.setattr(create_user, "parse_args", build_arguments_callable)
        monkeypatch.setattr(create_user, "request_password", lambda explicit: PASSWORD)
        monkeypatch.setattr(create_user, "create_account", failing)

        with pytest.raises(SystemExit, match="уже занят"):
            create_user.main()


def build_arguments(email: str = "operator@l4d.dev") -> argparse.Namespace:
    """Собрать аргументы командной строки без разбора ``sys.argv``."""
    return argparse.Namespace(
        email=email,
        role=UserRole.ADMIN.value,
        name=None,
        password=PASSWORD,
        force=False,
    )


def build_arguments_callable() -> argparse.Namespace:
    """Вернуть аргументы в виде, который подходит ``monkeypatch``."""
    return build_arguments()
