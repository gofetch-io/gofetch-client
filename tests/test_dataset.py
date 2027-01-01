"""Tests for DatasetClient and AsyncDatasetClient."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from gofetch import ListPage
from gofetch.dataset import AsyncDatasetClient, DatasetClient


def _page(results: list[dict], *, offset: int, total: int, limit: int = 100) -> dict:
    return {"total": total, "offset": offset, "limit": limit, "count": len(results), "results": results}


def _serve(total: int, hidden: set[int]):
    """Page the way the results API does: slice the raw rows, then leave the hidden ones out."""

    def get(path: str, params: dict) -> dict:
        offset, limit = params["offset"], params["limit"]
        rows = [{"a": i} for i in range(total)[offset : offset + limit] if i not in hidden]
        return _page(rows, offset=offset, total=total, limit=limit)

    return get


hidden_rows = pytest.mark.parametrize(
    "hidden",
    [{5}, set(range(100)), set(range(100, 200)), {210}, set(range(200, 300))],
    ids=["one_on_first_page", "first_page", "middle_page", "one_on_last_page", "last_page"],
)


class TestListItems:

    def test_returns_page_that_is_still_a_list(self) -> None:
        http = MagicMock()
        http.get.return_value = _page([{"a": 1}, {"a": 2}], offset=0, total=2)

        page = DatasetClient(http=http, job_id="job-1").list_items()

        assert isinstance(page, ListPage)
        assert isinstance(page, list)  # existing callers keep len()/iteration/indexing
        assert len(page) == 2
        assert page.items == [{"a": 1, "runId": "job-1"}, {"a": 2, "runId": "job-1"}]
        assert page.total == 2
        assert page.offset == 0
        assert page.limit is None

    def test_limit_truncates_but_total_is_the_servers(self) -> None:
        http = MagicMock()
        http.get.return_value = _page([{"a": 1}, {"a": 2}, {"a": 3}], offset=0, total=3)

        page = DatasetClient(http=http, job_id="job-1").list_items(limit=2)

        assert len(page) == 2
        assert page.limit == 2
        assert page.total == 3

    def test_pages_until_total(self) -> None:
        http = MagicMock()
        http.get.side_effect = [
            _page([{"a": 1}], offset=0, total=2, limit=1),
            _page([{"a": 2}], offset=1, total=2, limit=1),
        ]

        page = DatasetClient(http=http, job_id="job-1").list_items()

        assert len(page) == 2
        assert http.get.call_count == 2

    def test_empty_dataset(self) -> None:
        http = MagicMock()
        http.get.return_value = _page([], offset=0, total=0)

        page = DatasetClient(http=http, job_id="job-1").list_items()

        assert page == []
        assert page.total == 0

    def test_iterate_items_unchanged(self) -> None:
        http = MagicMock()
        http.get.side_effect = [
            _page([{"a": 1}, {"a": 2}], offset=0, total=3, limit=2),
            _page([{"a": 3}], offset=2, total=3, limit=2),
        ]

        items = list(DatasetClient(http=http, job_id="job-1").iterate_items(limit=3))

        assert [i["a"] for i in items] == [1, 2, 3]
        assert all(i["runId"] == "job-1" for i in items)

    @hidden_rows
    def test_hidden_rows_neither_repeat_nor_end_the_walk(self, hidden: set[int]) -> None:
        http = MagicMock()
        http.get.side_effect = _serve(300, hidden)
        dataset = DatasetClient(http=http, job_id="job-1")
        visible = [i for i in range(300) if i not in hidden]

        assert [row["a"] for row in dataset.iterate_items()] == visible
        assert [c.kwargs["params"]["offset"] for c in http.get.call_args_list] == [0, 100, 200]
        assert [row["a"] for row in dataset.list_items()] == visible


class TestAsyncListItems:

    @pytest.mark.asyncio
    async def test_returns_page(self) -> None:
        http = MagicMock()
        http.get = AsyncMock(return_value=_page([{"a": 1}, {"a": 2}, {"a": 3}], offset=0, total=3))

        page = await AsyncDatasetClient(http=http, job_id="job-1").list_items(limit=2)

        assert isinstance(page, ListPage)
        assert page.items == [{"a": 1, "runId": "job-1"}, {"a": 2, "runId": "job-1"}]
        assert page.total == 3
        assert page.limit == 2

    @hidden_rows
    @pytest.mark.asyncio
    async def test_hidden_rows_neither_repeat_nor_end_the_walk(self, hidden: set[int]) -> None:
        http = MagicMock()
        http.get = AsyncMock(side_effect=_serve(300, hidden))
        dataset = AsyncDatasetClient(http=http, job_id="job-1")
        visible = [i for i in range(300) if i not in hidden]

        assert [row["a"] async for row in dataset.iterate_items()] == visible
        assert [c.kwargs["params"]["offset"] for c in http.get.call_args_list] == [0, 100, 200]
        assert [row["a"] for row in await dataset.list_items()] == visible
