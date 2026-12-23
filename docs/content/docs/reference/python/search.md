---
title: Search
description: "Types for web-search tool configuration."
---
## `WebSearchOptions`

| Field | Type | Default |
| --- | --- | --- |
| `search_context_size` | `Optional[SearchContextSize]` | `None` |
| `user_location` | `Optional[WebSearchUserLocation]` | `None` |
| `search_description` | `Optional[str]` | `None` |
| `extract_description` | `Optional[str]` | `None` |


## `WebSearchUserLocation`

### `WebSearchUserLocation.approximate`

```text
approximate(
    approximate: ApproximateUserLocation,
) -> 'WebSearchUserLocation'
```


## `ApproximateUserLocation`

| Field | Type |
| --- | --- |
| `city` | `str` |
| `country` | `str` |
| `region` | `str` |
| `timezone` | `str` |

---

<small>Generated from [`hanzo-pyo3/hanzo.pyi`](https://github.com/hanzoai/engine/blob/master/hanzo-pyo3/hanzo.pyi).</small>
