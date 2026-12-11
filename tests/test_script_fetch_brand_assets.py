"""Тесты сборки брендовой графики: чистые преобразования и CLI."""

from __future__ import annotations

import builtins
import io
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import httpx
import pytest
from PIL import Image, ImageDraw

from scripts import fetch_brand_assets as assets


def png_bytes(image: Image.Image) -> bytes:
    """Сериализовать изображение в PNG-байты для подмены загрузки."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render_with_figure() -> Image.Image:
    """Нарисовать прозрачный рендер с непрозрачной фигурой внутри."""
    image = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((30, 20, 70, 180), fill=(200, 50, 50, 255))
    return image


def logo_with_splatter() -> Image.Image:
    """Нарисовать логотип с крупной кляксой и отдельной каплей."""
    image = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 20, 20), fill=(255, 0, 0, 255))
    draw.rectangle((30, 14, 31, 15), fill=(255, 0, 0, 255))
    draw.rectangle((70, 70, 71, 71), fill=(255, 0, 0, 255))
    return image


class FakeResponse:
    """Ответ HTTP-клиента без сети."""

    def __init__(
        self,
        *,
        payload: object = None,
        content: bytes = b"",
        error: Exception | None = None,
    ) -> None:
        self._payload = payload
        self.content = content
        self._error = error

    def raise_for_status(self) -> None:
        """Поднять заранее заданную ошибку или ничего не делать."""
        if self._error is not None:
            raise self._error

    def json(self) -> object:
        """Вернуть заранее заданный JSON."""
        return self._payload


class FakeHttpClient:
    """Клиент, отвечающий на любой запрос одним и тем же ответом."""

    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.urls: list[str] = []

    def get(self, url: str) -> FakeResponse:
        """Запомнить URL и отдать ответ."""
        self.urls.append(url)
        return self.response


class TestWikiImageUrl:
    def test_finds_the_direct_cdn_url(self) -> None:
        payload = {
            "query": {
                "pages": {
                    "1": {"title": "File:Bill 1.png"},
                    "2": {"imageinfo": [{"url": "https://cdn.test/bill.png"}]},
                }
            }
        }
        client = FakeHttpClient(FakeResponse(payload=payload))

        url = assets._wiki_image_url(  # noqa: SLF001 - unit under test
            cast(httpx.Client, client), "Bill 1.png"
        )

        assert url == "https://cdn.test/bill.png"
        assert "titles=File%3ABill+1.png" in client.urls[0]

    def test_a_missing_file_is_an_asset_error(self) -> None:
        client = FakeHttpClient(FakeResponse(payload={"query": {"pages": {}}}))

        with pytest.raises(assets.AssetError, match="no file named"):
            assets._wiki_image_url(  # noqa: SLF001 - unit under test
                cast(httpx.Client, client), "Absent.png"
            )

    def test_an_http_failure_propagates(self) -> None:
        client = FakeHttpClient(FakeResponse(error=httpx.HTTPError("boom")))

        with pytest.raises(httpx.HTTPError):
            assets._wiki_image_url(  # noqa: SLF001 - unit under test
                cast(httpx.Client, client), "Bill 1.png"
            )


class TestDownload:
    def test_returns_the_bitmap_bytes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(assets, "_wiki_image_url", lambda client, name: "https://cdn.test/a")
        client = FakeHttpClient(FakeResponse(content=b"PNG"))

        assert assets.download(cast(httpx.Client, client), "A.png") == b"PNG"
        assert client.urls == ["https://cdn.test/a"]


class TestCropAvatar:
    def test_cuts_a_square_portrait(self) -> None:
        source = assets.AvatarSource("Билл", "bill", "Bill 1.png", 0.5)

        avatar = assets.crop_avatar(render_with_figure(), source, size=64)

        assert avatar.size == (64, 64)
        assert avatar.mode == "RGBA"

    def test_an_empty_render_is_an_asset_error(self) -> None:
        source = assets.AvatarSource("Билл", "bill", "Bill 1.png", 0.5)

        with pytest.raises(assets.AssetError, match="is empty"):
            assets.crop_avatar(Image.new("RGBA", (10, 10), (0, 0, 0, 0)), source)

    def test_transparency_is_laid_over_black(self) -> None:
        image = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        covered = assets._opaque_cover(image)  # noqa: SLF001 - unit under test

        assert covered.mode == "RGBA"
        assert covered.getpixel((0, 0)) == (0, 0, 0, 0)


class TestTrimBackground:
    def test_cuts_the_watermark_strip(self) -> None:
        wallpaper = Image.new("RGB", (200, 1200), (10, 20, 30))

        backdrop = assets.trim_background(wallpaper)

        assert backdrop.size == (200, assets.BACKGROUND_HEIGHT)

    def test_a_short_image_is_kept_whole(self) -> None:
        wallpaper = Image.new("RGB", (20, 50), (10, 20, 30))

        assert assets.trim_background(wallpaper).size == (20, 50)


class TestBloodComponents:
    def test_groups_adjacent_pixels_and_sorts_by_size(self) -> None:
        image = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((4, 4, 6, 4), fill=(255, 0, 0, 255))
        draw.point((15, 15), fill=(255, 0, 0, 255))

        components = assets._blood_components(image)  # noqa: SLF001 - unit under test

        assert [len(component) for component in components] == [3, 1]

    def test_green_and_blue_wash_out_of_the_mask(self) -> None:
        image = Image.new("RGBA", (5, 5), (255, 255, 255, 255))

        assert assets._blood_components(image) == []  # noqa: SLF001 - unit under test


class TestCropMark:
    def test_keeps_the_splatter_and_its_droplets(self) -> None:
        badge = assets.crop_mark(logo_with_splatter(), size=32)

        assert badge.size == (32, 32)
        assert badge.mode == "RGBA"

    def test_a_logo_without_red_ink_is_an_asset_error(self) -> None:
        with pytest.raises(assets.AssetError, match="no red ink"):
            assets.crop_mark(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))


class TestRasteriseSvg:
    def test_prefers_cairosvg_when_installed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rendered = png_bytes(Image.new("RGBA", (4, 4), (255, 0, 0, 255)))
        module = ModuleType("cairosvg")
        module.svg2png = lambda bytestring: rendered  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cairosvg", module)

        image = assets.rasterise_svg(b"<svg/>")

        assert image.size == (4, 4)

    def test_falls_back_to_rsvg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rendered = png_bytes(Image.new("RGBA", (5, 5), (0, 255, 0, 255)))
        block_cairosvg(monkeypatch)
        monkeypatch.setattr(
            assets.shutil,
            "which",
            lambda name: "/opt/rsvg-convert" if name == "rsvg-convert" else None,
        )
        monkeypatch.setattr(
            assets.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(stdout=rendered),
        )

        assert assets.rasterise_svg(b"<svg/>").size == (5, 5)

    def test_falls_back_to_sips(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rendered = png_bytes(Image.new("RGBA", (6, 6), (0, 0, 255, 255)))
        block_cairosvg(monkeypatch)
        monkeypatch.setattr(
            assets.shutil,
            "which",
            lambda name: "/usr/bin/sips" if name == "sips" else None,
        )

        def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
            if argv[0] == "sips":
                Path(argv[-1]).write_bytes(rendered)
            return SimpleNamespace(stdout=rendered)

        monkeypatch.setattr(assets.subprocess, "run", fake_run)

        assert assets.rasterise_svg(b"<svg/>").size == (6, 6)

    def test_no_renderer_is_an_asset_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        block_cairosvg(monkeypatch)
        monkeypatch.setattr(assets.shutil, "which", lambda name: None)

        with pytest.raises(assets.AssetError, match="no SVG renderer"):
            assets.rasterise_svg(b"<svg/>")


class TestWrite:
    def test_creates_the_directory_and_reports_the_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(assets, "REPOSITORY_ROOT", tmp_path)
        path = tmp_path / "nested" / "avatar.png"

        assets._write(Image.new("RGBA", (2, 2)), path)  # noqa: SLF001 - unit under test

        assert path.is_file()
        assert "nested/avatar.png  2x2" in capsys.readouterr().out


class TestBuilders:
    def test_builds_one_avatar_per_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = assets.AvatarSource("Билл", "bill", "Bill 1.png", 0.5)
        monkeypatch.setattr(assets, "AVATARS", (source,))
        monkeypatch.setattr(assets, "REPOSITORY_ROOT", tmp_path)
        monkeypatch.setattr(assets, "AVATAR_DIR", tmp_path / "avatars")
        monkeypatch.setattr(
            assets, "download", lambda client, name: png_bytes(render_with_figure())
        )

        assets.build_avatars(client=object())  # type: ignore[arg-type]

        assert (tmp_path / "avatars" / "bill.png").is_file()

    def test_builds_the_background(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wallpaper = Image.new("RGB", (100, 1200), (10, 20, 30))
        monkeypatch.setattr(assets, "REPOSITORY_ROOT", tmp_path)
        monkeypatch.setattr(assets, "BACKGROUND_PATH", tmp_path / "backgrounds" / "specials.jpg")
        monkeypatch.setattr(assets, "download", lambda client, name: png_bytes(wallpaper))

        assets.build_background(client=object())  # type: ignore[arg-type]

        with Image.open(tmp_path / "backgrounds" / "specials.jpg") as saved:
            assert saved.size == (100, assets.BACKGROUND_HEIGHT)

    def test_builds_the_mark(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(assets, "REPOSITORY_ROOT", tmp_path)
        monkeypatch.setattr(assets, "MARK_PATH", tmp_path / "brand" / "l4d-mark.png")
        monkeypatch.setattr(assets, "download", lambda client, name: b"<svg/>")
        monkeypatch.setattr(assets, "rasterise_svg", lambda data: logo_with_splatter())

        assets.build_mark(client=object())  # type: ignore[arg-type]

        assert (tmp_path / "brand" / "l4d-mark.png").is_file()


class TestMain:
    def test_builds_the_selected_group(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        calls: list[str] = []
        patch_builders(monkeypatch, calls)

        assert assets.main(["--only", "avatars"]) == 0
        assert calls == ["avatars"]
        assert "done" in capsys.readouterr().out

    def test_builds_every_group_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        patch_builders(monkeypatch, calls)

        assert assets.main([]) == 0
        assert set(calls) == {"avatars", "background", "mark"}

    def test_an_asset_error_is_reported(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def failing(client: object) -> None:
            raise assets.AssetError("wiki is down")

        patch_builders(monkeypatch, [], failure=failing)

        assert assets.main(["--only", "avatars"]) == 1
        assert "asset build failed" in capsys.readouterr().err

    def test_an_http_error_is_reported(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def failing(client: object) -> None:
            raise httpx.HTTPError("network is down")

        patch_builders(monkeypatch, [], failure=failing)

        assert assets.main(["--only", "avatars"]) == 1
        assert "asset build failed" in capsys.readouterr().err

    def test_a_missing_pillow_is_reported(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def failing() -> None:
            raise assets.AssetError("Pillow is required")

        monkeypatch.setattr(assets, "_ensure_pillow", failing)

        assert assets.main(["--only", "avatars"]) == 1
        assert "Pillow is required" in capsys.readouterr().err


def block_cairosvg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Заставить ``rasterise_svg`` считать, что cairosvg не установлен."""
    real_import = builtins.__import__

    def blocked(*args: object, **kwargs: object) -> object:
        if args and args[0] == "cairosvg":
            raise ModuleNotFoundError("No module named 'cairosvg'")
        return real_import(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", blocked)


def patch_builders(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[str],
    *,
    failure: object = None,
) -> None:
    """Подменить группы сборки записывающими двойниками."""

    def builder(name: str) -> object:
        def run(client: object) -> None:
            if callable(failure):
                failure(client)
            calls.append(name)

        return run

    monkeypatch.setattr(assets, "_ensure_pillow", lambda: None)
    monkeypatch.setattr(
        assets,
        "BUILDERS",
        {
            "avatars": builder("avatars"),
            "background": builder("background"),
            "mark": builder("mark"),
        },
    )
