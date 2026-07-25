import assert from "node:assert/strict"
import test from "node:test"

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url)
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`)
  const { default: worker } = await import(workerUrl.href)

  return worker.fetch(
    new Request("http://localhost/", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  )
}

test("server-renders the FidelityTTT application shell", async () => {
  const response = await render()
  assert.equal(response.status, 200)
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i)

  const html = await response.text()
  assert.match(
    html,
    /<title>FidelityTTT Lab \| Multi-Fidelity Scientific Discovery<\/title>/i,
  )
  assert.match(html, /FidelityTTT/)
  assert.match(html, /Spend evidence where it changes the discovery/)
  assert.match(html, /Fidelity ladder/)
  assert.match(html, /Current decision/)
  assert.match(html, /Baseline comparison/)
  assert.doesNotMatch(html, /codex-preview|react-loading-skeleton/i)
})

