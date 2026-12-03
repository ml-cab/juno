# Juno page icons

The Juno quad mark, for the pages this module serves (health check, web chat).

| File | Use |
| --- | --- |
| `juno-icon.svg` | main favicon: `<link rel="icon" type="image/svg+xml" href="/juno-icon.svg">` |
| `favicon.ico` | fallback (16, 32, 48 px), browsers request `/favicon.ico` on their own |
| `juno-icon-32.png` | PNG favicon: `<link rel="icon" type="image/png" sizes="32x32" href="/juno-icon-32.png">` |
| `juno-icon-180.png` | `<link rel="apple-touch-icon" href="/juno-icon-180.png">` |

The files sit on the classpath under `static/`. The HTTP server needs a route that
returns them with the right content type (`image/svg+xml`, `image/x-icon`, `image/png`),
and each HTML page needs the `<link>` lines above in its `<head>`.
