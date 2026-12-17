# UI backups

Earlier versions of `../static/index.html`, kept to compare or roll back.
This folder is not copied into the gateway image (the Dockerfile copies only `static/`), so nothing here is served.

| File | Version |
|---|---|
| `index-1-startup-style.html` | Professional startup redesign: sidebar + chat + live side panel, light/dark, history search |
| `index-2-3d-tilt.html` | Adds 3D tilt cards, pointer glow, aurora background, light/dark toggle, HTTP-safe `uuid()` fix |
| `../static/index.html` (live) | Adds the orbiting logo, live pill, two-tone greeting, six-check pipeline strip, color-coded cards |
| `../static/classic.html` | Dias's original page |

Note: `index-1-startup-style.html` predates the `crypto.randomUUID` fix, so chat fails in a browser over plain HTTP (the AWS ALB). Restore `index-2` or later, or re-apply the `uuid()` helper.

To roll back: copy a file over `../static/index.html`, then redeploy the gateway (`cdk deploy` from `cdk/`).
